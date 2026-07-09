# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import argparse
import glob
import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from PIL import Image

from dinov3.data.transforms import make_classification_eval_transform
from dinov3.hub.backbones import Weights, dinov3_convnext_large


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract DINOv3 ConvNeXt-Large embeddings for one or more images."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Image files, directories, or glob patterns to evaluate.",
    )
    parser.add_argument(
        "--weights",
        default=Weights.LVD1689M.name,
        help=(
            "Weights enum name, local checkpoint path, or checkpoint URL. "
            "Defaults to the official LVD1689M ConvNeXt-Large weights."
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device to run on (for example: cuda, cuda:0, mps, cpu). Defaults to the best available device.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size used for embedding extraction.",
    )
    parser.add_argument(
        "--resize-size",
        type=int,
        default=256,
        help="Resize size passed to the ImageNet evaluation transform.",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=224,
        help="Center crop size passed to the ImageNet evaluation transform.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional .pt output path for saving embeddings and image paths.",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        help="Optional .json output path for saving image norms and pairwise cosine similarities.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Print only a compact summary to the terminal.",
    )
    parser.add_argument(
        "--max-console-similarity-images",
        type=int,
        default=20,
        help="Maximum image count for printing the cosine similarity matrix to console.",
    )
    return parser.parse_args(argv)


def choose_device(device_arg: Optional[str]) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_weights(weights_arg: str) -> Union[Weights, str]:
    if isinstance(weights_arg, str):
        normalized = weights_arg.strip().upper()
        if normalized in Weights.__members__:
            return Weights[normalized]
    return weights_arg


def resolve_image_paths(inputs: Sequence[str]) -> List[Path]:
    resolved: List[Path] = []
    seen: set[Path] = set()
    for item in inputs:
        candidate = Path(item).expanduser()
        matches: Iterable[Path]
        if any(char in item for char in "*?[]"):
            matches = sorted(Path(match) for match in glob.glob(str(candidate), recursive=True))
        elif candidate.is_dir():
            matches = sorted(path for path in candidate.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
        elif candidate.is_file():
            matches = [candidate]
        else:
            raise FileNotFoundError(
                f"Input not found: {item}. "
                "Use real image paths, directories, or globs (for example: ./images/cat.jpg, ./images/, './images/*.jpg'). "
                "If you copied the README command, replace placeholder values like path/to/image1.jpg."
            )

        for match in matches:
            path = match.resolve()
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if path not in seen:
                seen.add(path)
                resolved.append(path)

    if not resolved:
        raise ValueError("No supported image files were found in the provided inputs.")
    return resolved


def load_image_batch(image_paths: Sequence[Path], transform) -> torch.Tensor:
    images = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            images.append(transform(image.convert("RGB")))
    return torch.stack(images, dim=0)


def batched(items: Sequence[Path], batch_size: int) -> Iterable[Sequence[Path]]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def format_similarity_matrix(image_paths: Sequence[Path], normalized_embeddings: torch.Tensor) -> str:
    similarity = normalized_embeddings @ normalized_embeddings.T
    labels = [path.name for path in image_paths]
    width = max(max(len(label) for label in labels), 12)
    lines = ["Pairwise cosine similarity:"]
    header = " " * (width + 2) + " ".join(f"{label:>{width}}" for label in labels)
    lines.append(header)
    for label, row in zip(labels, similarity.tolist()):
        values = " ".join(f"{value:>{width}.4f}" for value in row)
        lines.append(f"{label:>{width}}  {values}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    image_paths = resolve_image_paths(args.inputs)
    device = choose_device(args.device)
    weights = parse_weights(args.weights)

    transform = make_classification_eval_transform(
        resize_size=args.resize_size,
        crop_size=args.crop_size,
    )
    model = dinov3_convnext_large(weights=weights).to(device)
    model.eval()

    embedding_batches = []
    with torch.inference_mode():
        for image_batch_paths in batched(image_paths, args.batch_size):
            image_batch = load_image_batch(image_batch_paths, transform).to(device)
            embedding_batches.append(model(image_batch).cpu())

    embeddings = torch.cat(embedding_batches, dim=0)
    normalized_embeddings = F.normalize(embeddings, dim=1)
    embedding_norms = [embedding.norm().item() for embedding in embeddings]
    similarity_matrix = None

    print(f"Loaded {len(image_paths)} image(s) on {device} with embedding shape {tuple(embeddings.shape)}")
    if not args.quiet:
        for image_path, embedding_norm in zip(image_paths, embedding_norms):
            print(f"{image_path}\tembedding_norm={embedding_norm:.4f}")

        if len(image_paths) > 1 and len(image_paths) <= args.max_console_similarity_images:
            print()
            print(format_similarity_matrix(image_paths, normalized_embeddings))
        elif len(image_paths) > args.max_console_similarity_images:
            print()
            print(
                "Skipped printing the pairwise cosine similarity matrix to console because "
                f"{len(image_paths)} images exceeds --max-console-similarity-images={args.max_console_similarity_images}. "
                "Use --json-output to save all values."
            )

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "image_paths": [str(path) for path in image_paths],
                "embeddings": embeddings,
                "normalized_embeddings": normalized_embeddings,
            },
            output_path,
        )
        print()
        print(f"Saved embeddings to {output_path}")

    if args.json_output:
        if len(image_paths) > 1:
            similarity_matrix = (normalized_embeddings @ normalized_embeddings.T).tolist()
        else:
            similarity_matrix = [[1.0]]

        json_output_path = Path(args.json_output).expanduser().resolve()
        json_output_path.parent.mkdir(parents=True, exist_ok=True)
        with json_output_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "image_count": len(image_paths),
                    "device": str(device),
                    "embedding_shape": list(embeddings.shape),
                    "image_paths": [str(path) for path in image_paths],
                    "embedding_norms": embedding_norms,
                    "pairwise_cosine_similarity": similarity_matrix,
                },
                f,
                indent=2,
            )
        print(f"Saved JSON report to {json_output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

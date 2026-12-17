#!/usr/bin/env python3
"""Load a random CUB image through BirdPartDataset and save labeled metadata view.

Run from the repository root:
    .venv/bin/python scripts/inspect_cub_sample.py
    .venv/bin/python scripts/inspect_cub_sample.py --image-id 1
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Normalize

from data.BirdPartDataset import BirdPartDataset
from data.data_helpers import (
    load_class_names,
    load_image_labels,
    load_image_paths,
    load_train_test_split,
)
from data.part_schema import load_part_schema


def denormalize(image_tensor: torch.Tensor) -> np.ndarray:
    inverse = Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
    )
    image = inverse(image_tensor).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/CUB_200_2011"))
    parser.add_argument("--image-id", help="inspect a specific CUB image ID; random if omitted")
    parser.add_argument("--seed", type=int, help="seed used to select a random image")
    parser.add_argument("--output", type=Path, default=Path("artifacts/cub_sample.png"))
    args = parser.parse_args()

    root = args.dataset_root.expanduser().resolve()
    schema = load_part_schema(root, name="CUB-200-2011")
    train_ids, test_ids = load_train_test_split(root, yolo_subset=False)
    all_ids = train_ids + test_ids
    image_id = args.image_id or random.Random(args.seed).choice(all_ids)
    if image_id not in all_ids:
        parser.error(f"Image ID {image_id!r} was not found in CUB's official split file")

    # Use the production Dataset path to load, crop, transform, and return labels.
    dataset = BirdPartDataset(
        images=[image_id],
        dataset_path=str(root),
        image_folder="images/",
        transform=True,
        take_random_sample=False,
        yolo_prep=False,
        schema=schema,
    )
    image_tensor, coords_tensor, visibility_tensor = dataset[0]
    coords = coords_tensor.reshape(schema.num_parts, 2).numpy()
    visibility = visibility_tensor.numpy().astype(bool)

    image_paths = load_image_paths(str(root), str(root / "images"))
    original = Image.open(image_paths[image_id]).convert("RGB")
    bbox = dataset.bboxes[image_id]
    x, y, width, height = bbox
    crop = original.crop((x, y, x + width, y + height)).resize((dataset.img_size, dataset.img_size))
    image_labels = load_image_labels(root)
    class_names = load_class_names(root)
    class_id = image_labels[image_id]

    metadata = {
        "dataset": schema.name,
        "image_id": image_id,
        "image_path": str(Path("images") / Path(image_paths[image_id]).relative_to(root / "images")),
        "species": class_names[class_id],
        "class_id": class_id,
        "split": "train" if image_id in train_ids else "test",
        "original_size_width_height": [original.width, original.height],
        "bounding_box_xywh": bbox,
        "model_input_size": [dataset.img_size, dataset.img_size],
        "visible_part_count": int(visibility.sum()),
        "parts": [
            {
                "index": index,
                "annotation_id": index + 1,
                "name": name,
                "visible": bool(visibility[index]),
                "crop_xy_224": [float(v) for v in coords[index]],
                "source_image_xy": [
                    float(x + coords[index, 0] * width / dataset.img_size),
                    float(y + coords[index, 1] * height / dataset.img_size),
                ] if visibility[index] else None,
            }
            for index, name in enumerate(schema.part_names)
        ],
    }

    figure, axis = plt.subplots(figsize=(9, 9))
    axis.imshow(denormalize(image_tensor))
    for index, (name, point) in enumerate(zip(schema.part_names, coords)):
        if not visibility[index]:
            continue
        axis.scatter(point[0], point[1], s=40, edgecolors="black", linewidths=0.7)
        axis.annotate(f"{index + 1}: {name}", point, xytext=(5, 4), textcoords="offset points",
                      fontsize=8, color="white",
                      bbox={"facecolor": "black", "alpha": 0.65, "pad": 1})
    axis.set_title(f"{metadata['species']} — CUB image {image_id}")
    axis.set_xlim(0, dataset.img_size)
    axis.set_ylim(dataset.img_size, 0)
    axis.axis("off")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160, bbox_inches="tight")
    plt.close(figure)

    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Loaded source image: {image_paths[image_id]}")
    print(f"Loaded model input: {tuple(image_tensor.shape)}; labels: {tuple(coords_tensor.shape)} coordinates, "
          f"{tuple(visibility_tensor.shape)} visibility")
    print(f"Visible parts: {metadata['visible_part_count']}/{schema.num_parts}")
    print(f"Annotated visualization: {args.output.resolve()}")
    print(f"Full metadata JSON: {metadata_path.resolve()}")
    print(f"Original crop: {crop.size}; source dimensions: {original.size}")


if __name__ == "__main__":
    main()

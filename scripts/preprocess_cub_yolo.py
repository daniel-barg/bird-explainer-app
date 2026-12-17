#!/usr/bin/env python3
"""Create a cached YOLO-segmented CUB image tree for repeatable experiments.

Example:
  python -m scripts.preprocess_cub_yolo --device cuda --effect blur

Writes `images_yolo_<effect>/` beside the original CUB `images/` tree. Metadata
and part annotations stay unchanged, and all generated files are Git-ignored.
"""

from __future__ import annotations

import argparse
import json
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from data.data_helpers import load_image_paths


def alter_background(rgb: np.ndarray, effect: str, intensity: int) -> np.ndarray:
    if effect == "blur":
        radius = max(1, intensity)
        ksize = radius * 2 + 1
        return cv2.GaussianBlur(rgb, (ksize, ksize), 0)
    if effect == "grayscale":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if effect == "invert":
        return cv2.bitwise_not(rgb)
    if effect == "darken":
        return np.clip(rgb.astype(np.float32) * intensity / 100.0, 0, 255).astype(np.uint8)
    if effect == "color_shift":
        result = rgb.copy()
        result[:, :, 0] = (result[:, :, 0].astype(np.int16) + intensity).clip(0, 255).astype(np.uint8)
        result[:, :, 1] = (result[:, :, 1].astype(np.int16) - intensity).clip(0, 255).astype(np.uint8)
        return result
    raise ValueError(f"Unknown background effect: {effect}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/CUB_200_2011"))
    parser.add_argument("--weights", type=Path, default=Path("yolo11n-seg.pt"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--effect", choices=("blur", "grayscale", "invert", "darken", "color_shift"), default="blur")
    parser.add_argument("--intensity", type=int, default=20,
                        help="blur radius in pixels or effect strength; darken uses percentage")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int,
                        help="process only the first N images as a quick smoke check")
    args = parser.parse_args()

    root = args.dataset_root.expanduser().resolve()
    weights = args.weights.expanduser().resolve()
    if not weights.exists():
        parser.error(f"YOLO weights not found: {weights}")
    output_folder_name = f"images_yolo_{args.effect}"
    output_root = root / output_folder_name
    image_paths = load_image_paths(str(root), str(root / "images"))
    if args.limit is not None:
        image_paths = dict(list(image_paths.items())[:args.limit])
    model = YOLO(str(weights))
    device = args.device
    manifest = {
        "dataset": "CUB-200-2011",
        "weights": str(weights),
        "effect": args.effect,
        "intensity": args.intensity,
        "device": device,
        "bird_class_id": 14,
        "mask_selection": "highest-confidence COCO bird mask; largest-area mask fallback",
        "input_images": len(image_paths),
        "processed_images": 0,
        "images_with_bird_mask": 0,
        "images_without_mask_fallback_to_original": 0,
        "mapping_file": f"{output_folder_name}_mapping.csv",
        "mapping_key": "CUB image ID plus unchanged relative image path from images.txt",
    }

    mapping_path = root / f"{output_folder_name}_mapping.csv"
    image_items = list(image_paths.items())
    with mapping_path.open("w", newline="") as mapping_file:
        writer = csv.DictWriter(mapping_file, fieldnames=["image_id", "relative_path", "source_path", "preprocessed_path", "status"])
        writer.writeheader()
        for position, (image_id, source_path) in enumerate(image_items, start=1):
            if position == 1 or position % 100 == 0 or position == len(image_items):
                print(f"YOLO {args.effect}: {position}/{len(image_items)}", flush=True)
            relative_path = Path(source_path).relative_to(root / "images")
            output_path = output_root / relative_path
            if output_path.exists() and not args.overwrite:
                status = "cached_existing"
            else:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                rgb = np.asarray(Image.open(source_path).convert("RGB"))
                result = model.predict(rgb, device=device, verbose=False)[0]
                if result.masks is None or result.masks.data.shape[0] == 0:
                    output = rgb
                    manifest["images_without_mask_fallback_to_original"] += 1
                    status = "no_mask_original_kept"
                else:
                    masks = result.masks.data.cpu().numpy()
                    chosen = None
                    bird_indices = []
                    if result.boxes is not None and len(result.boxes) == len(masks):
                        bird_indices = [i for i, cls in enumerate(result.boxes.cls.cpu().numpy()) if int(cls) == 14]
                        if bird_indices:
                            chosen = max(bird_indices, key=lambda i: float(result.boxes.conf[i]))
                    if chosen is None:
                        chosen = int(np.argmax(masks.reshape(len(masks), -1).sum(axis=1)))
                    mask = cv2.resize(masks[chosen], (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
                    background = alter_background(rgb, args.effect, args.intensity)
                    output = np.where(mask[:, :, None], rgb, background)
                    manifest["images_with_bird_mask"] += 1
                    status = "bird_mask" if bird_indices else "largest_mask_fallback"
                Image.fromarray(output).save(output_path, quality=95)
            manifest["processed_images"] += 1
            writer.writerow({
                "image_id": image_id,
                "relative_path": relative_path.as_posix(),
                "source_path": Path("images", relative_path).as_posix(),
                "preprocessed_path": Path(output_folder_name, relative_path).as_posix(),
                "status": status,
            })

    manifest_path = root / f"{output_folder_name}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output_images": str(output_root), "manifest": str(manifest_path), **manifest}, indent=2))


if __name__ == "__main__":
    main()

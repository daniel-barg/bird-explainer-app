#!/usr/bin/env python3
"""Train, validate, and test the CUB or NABirds part localizer.

Example CPU smoke run:
  python -m scripts.train_bird_localizer --dataset cub --device cpu --epochs 1 \
      --validation-strategy random --train-size 8 --val-size 4 --test-size 4 \
      --batch-size 2 --no-pretrained

Full NABirds run:
  python -m scripts.train_bird_localizer --dataset nabirds --device cuda --epochs 30
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from data import BirdPartDatasetCollection, load_train_test_split, load_part_schema, load_image_labels
from inputs import Inputs
from losses import mse_for_visible_points, weighted_bce_loss
from metrics import average_point_distance, rmse_pointwise_loss, visibility_metrics
from model import BirdPartLocalizationModel
from tester import evaluate_batch, evaluate_model
from trainer import train_and_validate_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cub", "nabirds"),
                        help="dataset selection; inferred from --dataset-root when omitted")
    parser.add_argument("--dataset-root", type=Path,
                        help="optional dataset path override; otherwise selected by --dataset")
    parser.add_argument("--image-folder", default="images/",
                        help="image subfolder in dataset root; e.g. images_yolo_blur/")
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-size", type=int, help="optional cap, mainly for smoke checks")
    parser.add_argument("--val-size", type=float, default=0.15,
                        help="fraction of official train IDs to reserve for validation")
    parser.add_argument("--validation-strategy", choices=("stratified", "random"), default="stratified",
                        help="validation split strategy; stratified preserves image-category proportions")
    parser.add_argument("--test-size", type=int, help="optional cap; default uses full official test split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="initialize ResNet18 randomly (useful for offline smoke checks)")
    args = parser.parse_args()

    if args.dataset is None:
        root_hint = args.dataset_root.name.lower() if args.dataset_root else "cub_200_2011"
        if "nabird" in root_hint:
            args.dataset = "nabirds"
        elif "cub" in root_hint:
            args.dataset = "cub"
        else:
            parser.error("could not infer --dataset from --dataset-root; pass --dataset cub or nabirds")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    dataset_info = {
        "cub": {"label": "CUB-200-2011", "default_root": "datasets/CUB_200_2011"},
        "nabirds": {"label": "NABirds", "default_root": "datasets/NABirds"},
    }[args.dataset]
    dataset_label = dataset_info["label"]
    dataset_root = (args.dataset_root or Path(dataset_info["default_root"])).expanduser().resolve()
    schema = load_part_schema(dataset_root, name=dataset_label)
    official_train_ids, official_test_ids = load_train_test_split(dataset_root, yolo_subset=False)
    image_labels = load_image_labels(dataset_root)
    stratify_labels = image_labels if args.validation_strategy == "stratified" else None
    validation_strategy = (
        "stratified_by_image_category" if args.validation_strategy == "stratified" else "random"
    )
    datasets = BirdPartDatasetCollection(
        official_train_ids,
        official_test_ids,
        str(dataset_root),
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        yolo_prep=False,
        image_folder=args.image_folder,
        stratify_labels=stratify_labels,
    )

    run_prefix = f"{args.dataset}-localizer"
    run_name = datetime.now(timezone.utc).strftime(f"{run_prefix}-%Y%m%dT%H%M%SZ")
    run_dir = args.output_root.expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    split_ids = {
        "train": datasets.train_ids,
        "validation": datasets.val_ids,
        "test": datasets.test_ids,
    }
    category_counts = {
        split_name: dict(sorted(Counter(image_labels[image_id] for image_id in image_ids).items(),
                                key=lambda item: int(item[0])))
        for split_name, image_ids in split_ids.items()
    }
    config = {
        "dataset": dataset_label,
        "dataset_key": args.dataset,
        "run_name": run_name,
        "run_prefix": run_prefix,
        "dataset_root": str(dataset_root),
        "image_folder": args.image_folder,
        "yolo_prep": False,
        "uses_yolo_preprocessed_images": args.image_folder.startswith("images_yolo_"),
        "preprocessing": (
            "YOLO-preprocessed images" if args.image_folder.startswith("images_yolo_")
            else "original images; YOLO disabled"
        ),
        "seed": args.seed,
        "device": str(device),
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "train_size": len(datasets.train_dataset),
        "validation_size": len(datasets.val_dataset),
        "validation_strategy": validation_strategy,
        "validation_size_requested": args.val_size,
        "validation_category_count": len(category_counts["validation"]),
        "train_category_count": len(category_counts["train"]),
        "test_category_count": len(category_counts["test"]),
        "labeled_category_count": len(set(image_labels.values())),
        "test_size": len(datasets.test_dataset),
        "official_train_ids": len(official_train_ids),
        "official_test_ids": len(official_test_ids),
        "part_schema": list(schema.part_names),
        "pretrained_resnet18": not args.no_pretrained,
        "learning_rate": args.learning_rate,
        "losses": [mse_for_visible_points.__name__, weighted_bce_loss.__name__],
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (run_dir / "splits.json").write_text(json.dumps({
        "train_ids": datasets.train_ids,
        "validation_ids": datasets.val_ids,
        "test_ids": datasets.test_ids,
    }, indent=2) + "\n")
    (run_dir / "category_counts_by_split.json").write_text(json.dumps({
        "category_id_semantics": "image_class_labels.txt leaf category IDs",
        "validation_strategy": validation_strategy,
        "counts": category_counts,
    }, indent=2) + "\n")

    model = BirdPartLocalizationModel(schema=schema, pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    inputs = Inputs(
        dataset_collection=datasets,
        loss_fns=[mse_for_visible_points, weighted_bce_loss],
        normalize_or_not=False,
    )

    model, train_losses, val_losses = train_and_validate_model(
        model,
        inputs,
        device,
        num_epochs=args.epochs,
        patience=args.patience,
        optimizer=optimizer,
        save=True,
        save_prefix=str(run_dir),
        save_name="best_model.pth",
    )
    test_loss, test_loss_components = evaluate_model(inputs, model, "test", device)
    test_metrics = evaluate_batch(
        model,
        datasets.test_loader,
        [average_point_distance, rmse_pointwise_loss, visibility_metrics],
    )
    result = {
        "test_loss": test_loss,
        "test_loss_components": test_loss_components,
        "test_metrics": test_metrics,
        "train_loss_by_epoch": train_losses,
        "validation_loss_by_epoch": val_losses,
    }
    (run_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"run_dir": str(run_dir), **result}, indent=2))


if __name__ == "__main__":
    main()

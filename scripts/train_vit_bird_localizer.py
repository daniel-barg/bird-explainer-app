#!/usr/bin/env python3
"""Fine-tune an ImageNet-pretrained ViT-B/16 on CUB landmark annotations.

Example full run:
  python -m scripts.train_vit_bird_localizer --device cuda

The model consumes the same CUB bounding-box crop as the ResNet localizer:
224x224 RGB pixels normalized with ImageNet mean/std. It predicts 15 (x, y)
landmark coordinates in crop-pixel units and 15 visibility probabilities.
Coordinates are trained with visible-point MSE; visibility uses weighted BCE.
The official CUB training split is divided into train/validation, while the
official test split is evaluated only after early stopping selects a checkpoint.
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

from data import (
    BirdPartDatasetCollection,
    load_image_labels,
    load_part_schema,
    load_train_test_split,
)
from inputs import Inputs
from losses import mse_for_visible_points, weighted_bce_loss
from metrics import average_point_distance, rmse_pointwise_loss, visibility_metrics
from model import ViTBirdPartLocalizationModel
from tester import evaluate_batch, evaluate_model
from trainer import train_and_validate_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/CUB_200_2011"))
    parser.add_argument("--image-folder", default="images/",
                        help="image subfolder; e.g. images_yolo_blur/")
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--resume-from", type=Path,
                        help="completed ViT run directory or best_model.pth checkpoint to continue from")
    parser.add_argument("--model-id", default="google/vit-base-patch16-224-in21k",
                        help="Hugging Face ViT checkpoint (downloads on first use)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-size", type=int, help="optional cap for small experiments")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=int, help="optional cap; default is the full test set")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable to this Python environment")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    resume_checkpoint = None
    resume_metadata = {}
    resume_history = []
    resume_best_val_loss = float("inf")
    start_epoch = 0
    if args.resume_from:
        resume_path = args.resume_from.expanduser().resolve()
        if resume_path.is_dir():
            config_path = resume_path / "config.json"
            checkpoint_path = resume_path / "best_model.pth"
        else:
            config_path = resume_path.parent / "config.json"
            checkpoint_path = resume_path
        if not checkpoint_path.is_file():
            parser.error(f"resume checkpoint not found: {checkpoint_path}")
        if config_path.is_file():
            resume_metadata = json.loads(config_path.read_text())
            if resume_metadata.get("model_type") != "vit_b_16":
                parser.error("--resume-from must point to a ViT-B/16 localizer run")
            args.model_id = resume_metadata.get("pretrained_model_id", args.model_id)
            args.dataset_root = Path(resume_metadata.get("dataset_root", args.dataset_root))
            args.image_folder = resume_metadata.get("image_folder", args.image_folder)
            args.seed = int(resume_metadata.get("seed", args.seed))
            args.val_size = float(resume_metadata.get("validation_fraction", args.val_size))
            args.batch_size = int(resume_metadata.get("batch_size", args.batch_size))
        resume_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        resume_history = resume_checkpoint.get("history", [])
        resume_best_val_loss = float(resume_checkpoint.get("best_validation_loss", float("inf")))
        start_epoch = max((int(row.get("epoch", 0)) for row in resume_history), default=0)

    dataset_root = args.dataset_root.expanduser().resolve()
    schema = load_part_schema(dataset_root, name="CUB-200-2011")
    official_train_ids, official_test_ids = load_train_test_split(dataset_root, yolo_subset=False)
    image_labels = load_image_labels(dataset_root)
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
        stratify_labels=image_labels,
    )

    run_name = datetime.now(timezone.utc).strftime("cub-vitb16-localizer-%Y%m%dT%H%M%SZ")
    run_dir = args.output_root.expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    split_ids = {
        "train": datasets.train_ids,
        "validation": datasets.val_ids,
        "test": datasets.test_ids,
    }
    category_counts = {
        split: dict(sorted(Counter(image_labels[image_id] for image_id in ids).items(),
                           key=lambda item: int(item[0])))
        for split, ids in split_ids.items()
    }
    config = {
        "model_type": "vit_b_16",
        "model": "ViT-B/16 landmark localizer",
        "run_name": run_name,
        "run_prefix": "cub-vitb16-localizer",
        "pretrained_model_id": args.model_id,
        "resumed_from": str(args.resume_from.expanduser().resolve()) if args.resume_from else None,
        "backbone_fine_tuned": True,
        "dataset": "CUB-200-2011",
        "dataset_root": str(dataset_root),
        "image_folder": args.image_folder,
        "yolo_prep": False,
        "preprocessing": "CUB bbox crop, 224x224, ImageNet normalization",
        "input_shape": [3, 224, 224],
        "output": {
            "coordinates": [schema.num_parts, 2],
            "coordinate_units": "pixels in 224x224 bbox crop",
            "visibility": [schema.num_parts],
            "visibility_activation": "sigmoid probability",
            "part_order": list(schema.part_names),
        },
        "seed": args.seed,
        "device": str(device),
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "train_size": len(datasets.train_dataset),
        "validation_size": len(datasets.val_dataset),
        "test_size": len(datasets.test_dataset),
        "validation_strategy": "stratified_by_image_category",
        "validation_fraction": args.val_size,
        "official_train_ids": len(official_train_ids),
        "official_test_ids": len(official_test_ids),
        "part_schema": list(schema.part_names),
        "backbone_learning_rate": args.backbone_lr,
        "head_learning_rate": args.head_lr,
        "weight_decay": args.weight_decay,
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
        "counts": category_counts,
    }, indent=2) + "\n")

    model = ViTBirdPartLocalizationModel(
        schema=schema,
        pretrained_model_name=args.model_id,
        pretrained=resume_checkpoint is None,
    ).to(device)
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        print(
            f"Resuming from best checkpoint at prior epoch {start_epoch}; "
            f"best validation loss={resume_best_val_loss:.4f}. Optimizer state starts fresh."
        )
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.backbone_lr},
        {"params": model.coordinate_head.parameters(), "lr": args.head_lr},
        {"params": model.visibility_head.parameters(), "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    resume_optimizer_state = None
    if resume_checkpoint is not None:
        resume_optimizer_state = resume_checkpoint.get("optimizer_state_dict")
        if resume_optimizer_state is None:
            print("Source checkpoint has no AdamW state; this continuation starts with fresh optimizer state.")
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
        initial_best_val_loss=resume_best_val_loss,
        initial_history=resume_history,
        start_epoch=start_epoch,
        initial_optimizer_state=resume_optimizer_state,
    )
    test_loss, test_loss_components = evaluate_model(inputs, model, "test", device)
    test_metrics = evaluate_batch(
        model,
        datasets.test_loader,
        [average_point_distance, rmse_pointwise_loss, visibility_metrics],
    )
    results = {
        "test_loss": test_loss,
        "test_loss_components": test_loss_components,
        "test_metrics": test_metrics,
        "train_loss_by_epoch": train_losses,
        "validation_loss_by_epoch": val_losses,
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"run_dir": str(run_dir), **results}, indent=2))


if __name__ == "__main__":
    main()

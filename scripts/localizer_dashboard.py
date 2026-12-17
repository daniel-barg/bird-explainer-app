#!/usr/bin/env python3
"""Interactive browser dashboard for completed bird localizer runs.

Launch from the repository root with:
    streamlit run scripts/localizer_dashboard.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image

from data import BirdPartDataset, load_train_test_split, load_part_schema
from data.data_helpers import load_class_names, load_image_labels
from model import BirdPartLocalizationModel, ViTBirdPartLocalizationModel


ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = ROOT / "artifacts" / "runs"


@st.cache_data
def discover_runs():
    found = []
    if RUNS_ROOT.exists():
        for folder in RUNS_ROOT.iterdir():
            config_path = folder / "config.json"
            results_path = folder / "results.json"
            checkpoint_path = folder / "best_model.pth"
            history_path = folder / "best_model.json"
            if not (config_path.exists() and results_path.exists() and checkpoint_path.exists()):
                continue
            config = json.loads(config_path.read_text())
            results = json.loads(results_path.read_text())
            history = json.loads(history_path.read_text()) if history_path.exists() else {}
            image_folder = config.get("image_folder", "images/")
            yolo_run = bool(config.get("yolo_prep", False) or config.get(
                "uses_yolo_preprocessed_images", image_folder.startswith("images_yolo_")
            ))
            run_prefix = config.get("run_prefix")
            if run_prefix and folder.name.startswith(run_prefix + "-"):
                timestamp = folder.name[len(run_prefix) + 1:]
            else:
                timestamp = folder.name
                for known_prefix in ("cub-localizer-", "nabirds-localizer-"):
                    if timestamp.startswith(known_prefix):
                        timestamp = timestamp[len(known_prefix):]
                        break
            try:
                run_time = datetime.strptime(timestamp, "%Y%m%dT%H%M%SZ").replace(
                    tzinfo=timezone.utc
                ).astimezone(ZoneInfo("America/New_York")).strftime("%b %d, %Y %I:%M %p %Z")
            except ValueError:
                run_time = timestamp
            found.append({
                "name": folder.name,
                "dataset": config.get("dataset", "Unknown dataset"),
                "path": folder,
                "config": config,
                "results": results,
                "history": history.get("history", []),
                "run_time": run_time,
                "yolo_run": yolo_run,
                "preprocessing_label": config.get(
                    "preprocessing", "YOLO-preprocessed" if yolo_run else "Original images · YOLO off"
                ),
            })
    return sorted(found, key=lambda run: run["name"], reverse=True)


@st.cache_resource
def load_run_model(checkpoint_path: str, schema_names: tuple[str, ...], schema_name: str,
                   use_cuda: bool, model_type: str = "resnet18",
                   model_id: str = "google/vit-base-patch16-224-in21k"):
    device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
    from data.part_schema import PartSchema
    schema = PartSchema(name=schema_name, part_names=schema_names)
    if model_type == "vit_b_16":
        model = ViTBirdPartLocalizationModel(
            schema=schema, pretrained_model_name=model_id, pretrained=False
        ).to(device)
    else:
        model = BirdPartLocalizationModel(schema=schema, pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model, device


def main():
    st.set_page_config(page_title="Bird Part Localizer Runs", layout="wide")
    st.title("Bird Part Localizer Dashboard")
    runs = discover_runs()
    if not runs:
        st.warning(f"No completed runs found under {RUNS_ROOT}")
        return

    labels = [f"{r['dataset']} · {r['run_time']} · {r['preprocessing_label']} · {r['name']}" for r in runs]
    selected_index = st.sidebar.selectbox("Completed run (timestamp)", range(len(runs)),
                                         format_func=lambda i: labels[i])
    run = runs[selected_index]
    config, results = run["config"], run["results"]
    history = run["history"]

    st.caption(f"Run: `{run['name']}` · checkpoint: `{run['path'] / 'best_model.pth'}`")
    metrics = results.get("test_metrics", {})
    a, b, c, d = st.columns(4)
    a.metric("Best validation loss", f"{run['history'].get('best_validation_loss', float('nan')):.2f}"
             if isinstance(run['history'], dict) else "n/a")
    b.metric("Test loss", f"{results.get('test_loss', float('nan')):.2f}")
    rmse = metrics.get("rmse_pointwise_loss", [float("nan")])
    d.metric("Test visible-part RMSE", f"{rmse[0]:.2f} px" if rmse else "n/a")
    visibility = metrics.get("visibility_metrics", [None, None, None])
    c.metric("Visibility F1", f"{visibility[2]:.3f}" if len(visibility) > 2 else "n/a")

    with st.expander("Run configuration and held-out split", expanded=False):
        st.json(config)
        split_path = run["path"] / "splits.json"
        if split_path.exists():
            split_data = json.loads(split_path.read_text())
            st.write({key: len(value) for key, value in split_data.items()})
        category_counts_path = run["path"] / "category_counts_by_split.json"
        if category_counts_path.exists():
            category_counts = json.loads(category_counts_path.read_text())
            st.caption(f"Validation split: {category_counts.get('validation_strategy', 'unspecified')}")
            st.write("Image-category counts by split")
            st.json(category_counts.get("counts", {}))

    st.subheader("Training and validation")
    if history:
        frame = {"epoch": [row["epoch"] for row in history],
                 "Training": [row["train_loss"] for row in history],
                 "Validation": [row["val_loss"] for row in history]}
        st.line_chart(frame, x="epoch", y=["Training", "Validation"])
        component_rows = []
        for entry in history:
            component_rows += [
                {"epoch": entry["epoch"], "split": "train", **entry.get("train_components", {})},
                {"epoch": entry["epoch"], "split": "validation", **entry.get("val_components", {})},
            ]
        st.dataframe(component_rows, use_container_width=True)
    else:
        st.info("This run has no epoch history file.")

    st.subheader("Test results")
    st.json({"test_loss": results.get("test_loss"),
             "loss_components": results.get("test_loss_components"),
             "metrics": metrics})

    st.subheader("Ground truth and model predictions")
    dataset_root = Path(config["dataset_root"])
    if not dataset_root.exists():
        st.error(f"Dataset not found at {dataset_root}")
        return
    split_file = run["path"] / "splits.json"
    split_data = json.loads(split_file.read_text())
    test_ids = split_data["test_ids"]
    schema_names = tuple(config["part_schema"])
    schema = load_part_schema(dataset_root, name=config.get("dataset", "custom"))
    if tuple(schema.part_names) != schema_names:
        st.error("Saved run part schema does not match current dataset schema")
        return
    labels_by_id = load_image_labels(dataset_root)
    class_names = load_class_names(dataset_root)
    image_dataset = BirdPartDataset(
        images=test_ids,
        dataset_path=str(dataset_root),
        image_folder=config.get("image_folder", "images/"),
        take_random_sample=False,
        yolo_prep=False,
        schema=schema,
    )

    sort_mode = st.selectbox("Test images", ["Worst localization error", "Best localization error", "Random sample", "Official test order"])
    count = st.slider("Images to rank/show", min_value=8, max_value=128, value=32, step=8)
    candidate_indices = list(range(len(image_dataset)))
    if sort_mode == "Random sample":
        rng = np.random.default_rng(42)
        candidate_indices = sorted(rng.choice(candidate_indices, size=min(count, len(candidate_indices)), replace=False).tolist())
    elif sort_mode == "Official test order":
        candidate_indices = candidate_indices[:count]

    use_cuda = st.sidebar.checkbox("Run inference on CUDA", value=torch.cuda.is_available())
    model, device = load_run_model(
        str(run["path"] / "best_model.pth"), schema_names, schema.name, use_cuda,
        config.get("model_type", "resnet18"), config.get("pretrained_model_id", "google/vit-base-patch16-224-in21k"),
    )

    predictions = []
    batch_indices = candidate_indices
    # Rank full test split for error-based browsing. Otherwise only infer selected examples.
    # Error-ranked browsing evaluates the full test split in batches; random and
    # sequential browsing only infer a bounded sample for a responsive dashboard.
    for idx in range(0, len(batch_indices), 32):
        chunk = batch_indices[idx:idx + 32]
        samples = [image_dataset[j] for j in chunk]
        image_batch = torch.stack([item[0] for item in samples]).to(device)
        coords_batch = torch.stack([item[1] for item in samples]).to(device).reshape(-1, schema.num_parts, 2)
        vis_batch = torch.stack([item[2] for item in samples]).to(device).bool()
        with torch.no_grad():
            pred_coords, pred_vis = model(image_batch)
        pred_coords = pred_coords.reshape(-1, schema.num_parts, 2)
        point_err = torch.linalg.vector_norm(pred_coords - coords_batch, dim=2)
        visible_count = vis_batch.sum(dim=1).clamp_min(1)
        per_image_error = (point_err * vis_batch).sum(dim=1) / visible_count
        for offset, image_idx in enumerate(chunk):
            predictions.append({
                "dataset_index": image_idx,
                "image_id": image_dataset.image_files[image_idx],
                "image_tensor": samples[offset][0],
                "true_coords": coords_batch[offset].cpu().numpy(),
                "true_visible": vis_batch[offset].cpu().numpy(),
                "pred_coords": pred_coords[offset].cpu().numpy(),
                "pred_visible": pred_vis[offset].cpu().numpy(),
                "part_errors": point_err[offset].cpu().numpy(),
                "mean_error": float(per_image_error[offset].cpu()),
            })
    if sort_mode == "Worst localization error":
        predictions.sort(key=lambda item: item["mean_error"], reverse=True)
    elif sort_mode == "Best localization error":
        predictions.sort(key=lambda item: item["mean_error"])
    elif sort_mode == "Official test order":
        predictions.sort(key=lambda item: item["dataset_index"])
    predictions = predictions[:count]

    selection = st.selectbox(
        "Image / localization error",
        range(len(predictions)),
        format_func=lambda i: f"Image {predictions[i]['image_id']} · mean error {predictions[i]['mean_error']:.1f}px",
    )
    item = predictions[selection]
    image_id = item["image_id"]
    class_id = labels_by_id[image_id]
    st.caption(f"{config.get('dataset', 'Bird')} image {image_id} · "
               f"ground-truth category: {class_names[class_id]} · "
               f"mean visible-part error: {item['mean_error']:.2f}px")
    tensor = item["image_tensor"].cpu()
    image = tensor.mul(torch.tensor([0.229, 0.224, 0.225])[:, None, None]).add(
        torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    ).clamp(0, 1).permute(1, 2, 0).numpy()
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(image)
    for part_index, part_name in enumerate(schema.part_names):
        if not item["true_visible"][part_index]:
            continue
        tx, ty = item["true_coords"][part_index]
        px, py = item["pred_coords"][part_index]
        ax.plot([tx, px], [ty, py], color="yellow", linewidth=1.2, alpha=0.8)
        ax.scatter(tx, ty, c="lime", s=46, edgecolors="black", linewidths=0.6, label="Ground truth" if part_index == next((k for k,v in enumerate(item['true_visible']) if v), -1) else None)
        ax.scatter(px, py, c="red", marker="x", s=48, linewidths=1.5, label="Prediction" if part_index == next((k for k,v in enumerate(item['true_visible']) if v), -1) else None)
        ax.annotate(f"{part_index + 1}: {part_name} ({item['part_errors'][part_index]:.1f}px)",
                    (tx, ty), xytext=(5, 3), textcoords="offset points", fontsize=7,
                    color="white", bbox={"facecolor": "black", "alpha": 0.6, "pad": 1})
    ax.set_xlim(0, 224); ax.set_ylim(224, 0); ax.axis("off"); ax.legend(loc="lower right")
    st.pyplot(fig)
    plt.close(fig)

    detail = [
        {"Part": name, "Ground truth visible": bool(item["true_visible"][i]),
         "Predicted visibility": float(item["pred_visible"][i]),
         "Ground truth x": float(item["true_coords"][i, 0]),
         "Ground truth y": float(item["true_coords"][i, 1]),
         "Predicted x": float(item["pred_coords"][i, 0]),
         "Predicted y": float(item["pred_coords"][i, 1]),
         "Point error (px)": float(item["part_errors"][i])}
        for i, name in enumerate(schema.part_names)
    ]
    st.dataframe(detail, use_container_width=True)


if __name__ == "__main__":
    main()

# Bird Part Localization and Explanation

This repository contains a computer vision pipeline for locating semantic parts of a bird in an image and estimating whether each part is visible. Given a cropped bird image, the model predicts an `(x, y)` coordinate and a visibility score for each annotated part. The resulting landmarks provide a compact, human-interpretable description of the bird's pose and visible anatomy.

The project began with NABirds, a fine-grained dataset of 48,562 images across 555 species. The checked-in metadata in `data/` is NABirds-style (48,562 image IDs and 555 classes). The pipeline can also be adapted to CUB-200-2011, whose bounding-box and part annotations make it a good fit for landmark experiments; an example CUB image is included below. The bird image collections and complete part-annotation directories are not bundled here.

## What the pipeline does

1. Reads dataset metadata and selects train, validation, and test image IDs.
2. Crops each source image to its annotated bird bounding box and maps visible part coordinates into the crop's coordinate system.
3. Resizes and normalizes images for a pretrained ResNet-18.
4. Predicts coordinates and visibility for all parts in one forward pass.
5. Trains with configurable weighted combinations of coordinate and visibility losses, and evaluates with localization, visibility, and optional geometric metrics.
6. Offers plotting helpers to inspect predictions on images and view training curves.

An optional preprocessing path uses the included Ultralytics YOLO11n segmentation weights to segment the bird and apply an effect to the background (blur, grayscale, invert, darken, or color shift). This path is disabled by default and performs segmentation during dataset access.

## Example: annotated bird parts

The image below shows a CUB-200-2011 Black-footed Albatross with visible annotated parts overlaid. Markers and labels are rendered from the dataset's `parts/part_locs.txt` and `parts/parts.txt` entries for image ID 1, after applying that image's bounding-box crop. This illustrates the target representation used by the localization pipeline.

![CUB Black-footed Albatross with annotated part locations](assets/cub-black-footed-albatross-parts.jpg)

**Image and annotation credit:** CUB-200-2011, image 1 (`Black_Footed_Albatross_0046_18.jpg`), by Catherine Wah, Steve Branson, Peter Welinder, Pietro Perona, and Serge Belongie. Retrieved from [CaltechDATA](https://data.caltech.edu/records/65de6-vp158) via the [pawlo2013/CUB mirror](https://huggingface.co/datasets/pawlo2013/CUB). The mirror lists an MIT license, while the original bird-image rights remain subject to CUB's non-commercial research and educational use terms. The overlay was generated for this repository from the released annotations; labels show ground-truth annotations, not model predictions. See the [CUB-200-2011 paper](https://authors.library.caltech.edu/records/cvm3y-5hh21) and [official dataset page](https://data.caltech.edu/records/65de6-vp158) for source details.

## Model and algorithms

### Network

`BirdPartLocalizationModel` replaces the final fully connected layer of a pretrained torchvision ResNet-18 with a linear layer that emits `3 × number_of_parts` values. The output is split into:

- `2 × number_of_parts` unconstrained coordinate values, interpreted as `(x, y)` pairs in the bounding-box crop's resized 224 × 224 coordinate frame.
- `number_of_parts` visibility logits passed through sigmoid to produce scores between 0 and 1.

The model constructor defaults to 10 parts, while the dataset annotation parser initializes 11 part slots. Set `num_parts` to match the annotations used for a run.

### Training objectives

The `combined_loss` function applies optional per-loss weights and normalization constants. Available losses include:

- **Visible-point MSE:** coordinate squared error, masked to annotated-visible parts.
- **Weighted binary cross entropy:** visibility classification, with configurable positive/negative weighting (`alpha`).
- **Huber / smooth L1:** robust pointwise coordinate error for visible parts.
- **Sinkhorn distance:** an entropically regularized optimal-transport approximation between predicted and target visible point sets, using POT (`ot`).

The training loop uses Adam, validation loss tracking, and early stopping. Loss functions can be composed through the `Inputs` configuration dictionary. The included normalization means are fixed values in `losses/loss_functions.py`; treat them as experiment configuration, not universal constants.

### Evaluation and interpretation

The repository includes visible-point distance and RMSE calculations, visibility precision/recall/F1, and an optional Voronoi-cell polygon IoU comparison implemented with SciPy and Shapely. Matplotlib and ipywidgets helpers overlay predicted and annotated points, rank a sample of test images by loss, and plot train/validation losses.

## Repository map

| Path | Responsibility |
| --- | --- |
| `model/` | ResNet-18 landmark and visibility prediction model |
| `data/` | Dataset, split/DataLoader construction, and metadata readers |
| `data/*.txt` | NABirds-style image/class/split/box metadata; images and part annotations are expected separately |
| `inputs/` | TypedDict schema for model, dataset, loss, and metric inputs |
| `losses/` | Composite loss assembly and coordinate, visibility, and Sinkhorn objectives |
| `metrics/` | Localization, visibility, and Voronoi-based evaluation |
| `trainer/` | Adam training loop, validation, early stopping, and checkpoint saving |
| `tester/` | Validation/test loss evaluation and batch metric evaluation |
| `visualizations/` | Prediction overlays, interactive image gallery, and loss curves |
| `helpers/` | Eastern time-zone helper used in checkpoint filenames |
| `assets/` | CUB source photograph and annotated README example |
| `yolo11n-seg.pt` | YOLO11n segmentation checkpoint for optional background effects |

## Data requirements

The code expects a dataset root with image files and CUB/NABirds-style metadata. At minimum, the dataset reader uses:

```text
<dataset-root>/
├── images/                         # source bird photographs
├── parts/
│   ├── part_locs.txt               # image ID, part ID, x, y, visibility
│   └── parts.txt                   # part ID and part name
├── images.txt
├── bounding_boxes.txt
├── train_test_split.txt
└── images_without_yolo_id.txt       # used by optional yolo_subset filtering
```

Additional class metadata files (`image_class_labels.txt`, `classes.txt`, `hierarchy.txt`, `sizes.txt`, and `photographers.txt`) are included in `data/`. The committed metadata corresponds to 48,562 images and 555 classes. The original images and `parts/` annotations are not included, so obtain the corresponding dataset separately. The included CUB demo image is only an illustrative sample and is not a training dataset.

## Setup

Use Python 3.9+ and install the packages used by the modules you need. The repository does not provide a pinned requirements file. A typical environment needs:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision numpy Pillow matplotlib opencv-python ultralytics POT scipy shapely scikit-learn ipywidgets
```

Some optional features require additional packages: POT is imported by the loss module, SciPy/Shapely/scikit-learn by metrics, and ipywidgets by visualizations. Choose a compatible PyTorch/torchvision build for the machine's CPU or CUDA setup. The model requests pretrained ResNet-18 weights from torchvision, so first initialization may require access to the weights cache or network.

## Example: construct datasets and a model

The modules expose building blocks rather than a single runnable script. From the repository root, a training setup can be assembled as follows:

```python
import torch

from data.data_helpers import load_train_test_split
from data import BirdPartDatasetCollection
from inputs import Inputs
from losses import mse_for_visible_points, weighted_bce_loss
from model import BirdPartLocalizationModel
from trainer import train_and_validate_model

dataset_root = "/path/to/dataset-root"
train_ids, test_ids = load_train_test_split(dataset_root)
datasets = BirdPartDatasetCollection(
    train_ids,
    test_ids,
    dataset_root,
    train_size=1000,
    val_size=200,
    test_size=1000,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BirdPartLocalizationModel(num_parts=11).to(device)
inputs = Inputs(
    dataset_collection=datasets,
    loss_fns=[mse_for_visible_points, weighted_bce_loss],
)
model, train_losses, validation_losses = train_and_validate_model(
    model, inputs, device, num_epochs=10, save=False
)
```

`train_size` and `val_size` control portions taken from the supplied training IDs. Checkpoint saving is enabled by default and its default output directory is a Google Drive path; pass a writable `save_prefix` for local runs. The current data loader uses random shuffling/sampling, so set and record random seeds in your experiment code when reproducibility matters.

## Current implementation notes

- The dataset's default sample path calls `np.random.choice` with replacement. For deterministic coverage of specified IDs, pass `take_random_sample=False` with an explicit list.
- The model's visibility head returns sigmoid probabilities, while `weighted_bce_loss` calls `binary_cross_entropy_with_logits`, which expects logits. Align these before interpreting visibility training results.
- `sinkhorn_distance` converts tensors to NumPy for POT. Gradients do not flow through this loss in its current implementation; use it as an evaluation term unless changed to a differentiable tensor-based solver.
- The trainer accepts an `optimizer` argument but currently replaces it with a new Adam optimizer internally.
- The part annotation parser and dataset assume a fixed part layout, and data-loading paths assume referenced IDs have annotations and image files. Confirm annotation completeness and set `num_parts` consistently for a new dataset.
- The repository has no test suite, CLI, or committed environment lockfile.

## Main API

- `data.data_helpers.load_train_test_split(dataset_root)` returns train and test image IDs.
- `data.BirdPartDatasetCollection(...)` creates PyTorch datasets and train/validation/test DataLoaders.
- `model.BirdPartLocalizationModel(num_parts=...)` predicts coordinates and visibility.
- `trainer.train_and_validate_model(...)` trains and validates a model.
- `tester.evaluate_model(inputs, model, "test", device)` computes configured test losses.
- `visualizations.show_sample_image_with_preds(...)` displays predictions for one test sample.

# Explainable bird species identification

The goal is to identify a bird from a photograph and explain which visible features distinguish it from similar species. This repository implements the first step, **locating bird anatomy**. Given a cropped bird, the model predicts the position and visibility of 15 named parts on CUB-200-2011, including the beak, eyes, wings and tail.

**ViT-B/16 achieved the best localization results** on the 5,794 held-out CUB images. Its coordinate RMSE was **10.96 pixels**, 20% lower than the strongest ResNet-18 run. The next step is to train a species classifier and measure how much each part contributes to its decision. See the [experiment roadmap](ROADMAP.md).

## CUB test results

Both architectures started with ImageNet weights. We fine-tuned a torchvision ResNet-18 and a Hugging Face ViT-B/16 pretrained on ImageNet-21k. Each model learned to predict coordinates for visible landmarks and classify visibility for every part.

| Model | Input | Best epoch | Test loss ↓ | Coordinate RMSE ↓ | Visibility F1 ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| ResNet-18 | Original crop | 17 | 223.39 | 14.02 px | 0.951 |
| ResNet-18 | YOLO background blur | 27 | 218.00 | 13.69 px | 0.949 |
| ViT-B/16 | Original crop | 30 | 158.00 | 11.93 px | 0.955 |
| **ViT-B/16, continued** | **Original crop** | **53** | **133.21** | **10.96 px** | **0.958** |

All runs used the same official test IDs and annotated bounding boxes. Each used 5,095 training and 899 validation images, with 766 different training IDs between architectures. The optimization schedules also differed. These results compare completed runs and do not isolate the effect of architecture alone.

Coordinates are measured in the 224 × 224 crop. The evaluator averages batch coordinate RMSE and visibility F1 weighted by batch size. Test loss combines visible-coordinate MSE and weighted binary cross-entropy. Continued training reached its lowest validation loss at epoch 53 and stopped at epoch 58.

## How closely did the transformer locate each part?

Cyan circles mark CUB annotations and orange crosses mark epoch 53 predictions. Each numbered row reports the Euclidean distance between the two points in crop pixels. The mean in each figure covers all ground-truth visible parts, a different measure from the table’s coordinate RMSE.

These are selected successes. From a random sample of 120 test images (seed 42), we chose the three lowest mean errors with distinct species. Species names come from CUB annotations.

![Black-and-white Warbler, CUB 9309, mean error 4.34 pixels](assets/cub-9309.png)

![Ring-billed Gull, CUB 3714, mean error 4.87 pixels](assets/cub-3714.png)

![Black-throated Sparrow, CUB 6648, mean error 4.95 pixels](assets/cub-6648.png)

Photographs and annotations from [CUB-200-2011, Wah et al.](https://data.caltech.edu/records/65de6-vp158), image IDs 9309, 3714 and 6648. Photograph rights remain with the original photographers. Prediction overlays were generated with this project's ViT checkpoint.

## What the pipeline does

1. Reads dataset metadata and selects train, validation, and test image IDs.
2. Crops each source image to its annotated bird bounding box and maps visible part coordinates into the crop's coordinate system.
3. Resizes and normalizes images for ResNet-18 or ViT-B/16.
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

The model output count is configurable. `data/part_schema.py` can load an ordered schema from a dataset's `parts/parts.txt` and maps that dataset's part IDs to zero-based model output slots. This supports CUB's 1-based part IDs and NABirds' 0-based IDs. Pass the same schema to the dataset and model so output coordinate pairs retain the dataset's named part ordering.

### Training objectives

The `combined_loss` function applies optional per-loss weights and normalization constants. Available losses include:

- **Visible-point MSE:** coordinate squared error, masked to annotated-visible parts.
- **Weighted binary cross entropy:** visibility classification, with configurable positive/negative weighting (`alpha`).
- **Huber / smooth L1:** robust pointwise coordinate error for visible parts.
- **Sinkhorn distance:** an entropically regularized optimal-transport approximation between predicted and target visible point sets, using POT (`ot`).

The training loop uses Adam for ResNet and AdamW for ViT, validation loss tracking, and early stopping. Loss functions can be composed through the `Inputs` configuration dictionary. The included normalization means are fixed values in `losses/loss_functions.py`; treat them as experiment configuration, not universal constants.

### Evaluation and interpretation

The repository includes visible-point distance and RMSE calculations, visibility precision/recall/F1, and an optional Voronoi-cell polygon IoU comparison implemented with SciPy and Shapely. Matplotlib and ipywidgets helpers overlay predicted and annotated points, rank a sample of test images by loss, and plot train/validation losses.

## Repository map

| Path | Responsibility |
| --- | --- |
| `model/` | ResNet-18 and ViT-B/16 landmark and visibility prediction models |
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

### Download CUB-200-2011

The full CUB-200-2011 archive is about 1.2 GB. The helper below downloads the official CaltechDATA archive (following its temporary signed download redirect), verifies its published MD5 checksum, and extracts it under `datasets/CUB_200_2011/`. It requires `requests` (`python -m pip install requests`). Both the archive and extracted dataset are listed in `.gitignore`.

```bash
python scripts/download_cub.py
```

To store it elsewhere, pass a destination directory:

```bash
python scripts/download_cub.py --dest /path/to/datasets
```

Source: [CaltechDATA CUB-200-2011](https://data.caltech.edu/records/65de6-vp158). The dataset includes images, bounding boxes, part locations, and attributes. Review the dataset's image-use terms before redistribution or commercial use.

## Setup

Use Python 3.10+ and install the packages used by the modules you need. The repository does not provide a pinned requirements file. A typical environment needs:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision numpy Pillow matplotlib opencv-python ultralytics POT scipy shapely scikit-learn ipywidgets
```

Some optional features require additional packages: POT is imported by the loss module, SciPy/Shapely/scikit-learn by metrics, and ipywidgets by visualizations. Choose a compatible PyTorch/torchvision build for the machine's CPU or CUDA setup. The model requests pretrained ResNet-18 weights from torchvision, so first initialization may require access to the weights cache or network.

## Example: construct datasets and a model

For runnable commands, see [training](#train-validate-and-test). From the repository root, a training setup can be assembled as follows:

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
    val_size=0.15,
    test_size=1000,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BirdPartLocalizationModel(schema=datasets.train_dataset.schema).to(device)
inputs = Inputs(
    dataset_collection=datasets,
    loss_fns=[mse_for_visible_points, weighted_bce_loss],
)
model, train_losses, validation_losses = train_and_validate_model(
    model, inputs, device, num_epochs=10, save=False
)
```

`train_size` and `val_size` control portions taken from the supplied training IDs. The command-line pipeline described below saves checkpoints and run metadata under `artifacts/runs/`.

## Current implementation notes

- The dataset's default sample path calls `np.random.choice` with replacement. For deterministic coverage of specified IDs, pass `take_random_sample=False` with an explicit list.
- `sinkhorn_distance` converts tensors to NumPy for POT. Gradients do not flow through this loss in its current implementation; use it as an evaluation term unless changed to a differentiable tensor-based solver.
- Data loading expects complete metadata and image files for the selected IDs. The part schema sets the output size and ordering dynamically.
- The repository has no committed environment lockfile.

## Main API

- `data.data_helpers.load_train_test_split(dataset_root)` returns train and test image IDs.
- `data.BirdPartDatasetCollection(...)` creates PyTorch datasets and train/validation/test DataLoaders.
- `model.BirdPartLocalizationModel(num_parts=...)` predicts coordinates and visibility.
- `trainer.train_and_validate_model(...)` trains and validates a model.
- `tester.evaluate_model(inputs, model, "test", device)` computes configured test losses.
- `visualizations.show_sample_image_with_preds(...)` displays predictions for one test sample.

## Training-run dashboard

Install Streamlit in the project environment and launch the local dashboard from the repository root:

```bash
.venv/bin/python -m pip install streamlit
.venv/bin/python -m streamlit run scripts/localizer_dashboard.py
```

The sidebar discovers completed CUB and NABirds runs under `artifacts/runs/` and labels each by dataset, timestamp, and preprocessing. It displays training/validation loss curves, test metrics, and browsable test images with ground-truth and predicted part locations and per-part errors. Error-ranked browsing evaluates the selected run across the full test split; random and official-order modes inspect a smaller selection.

## Train, validate, and test

The generic training entry point supports both datasets. NABirds validation images are stratified by their leaf image-category labels by default; the official test split remains untouched until final evaluation. Run metadata records the dataset, schema, split strategy, category counts, preprocessing mode, and exact image IDs. Each epoch logs separate training, validation, and total elapsed time. Run folder names use `cub-localizer-...` or `nabirds-localizer-...`.

Full NABirds run:

```bash
.venv/bin/python -m scripts.train_bird_localizer --dataset nabirds --device cuda --epochs 30 --patience 4 --batch-size 8 --seed 42 --val-size 0.15
```

Full CUB run:

```bash
.venv/bin/python -m scripts.train_bird_localizer --dataset cub --device cuda --epochs 30 --patience 4 --batch-size 8 --seed 42 --val-size 0.15
```

By default, validation is stratified by image category for either dataset. Pass `--validation-strategy random` to use an unstratified seeded split. Override a default dataset path with `--dataset-root`. If `--dataset` is omitted, the trainer infers CUB or NABirds from a standard dataset-root name; pass `--dataset` explicitly for a custom path so run metadata is unambiguous.

### ViT-B/16 landmark-localization baseline

The separate `scripts/train_vit_bird_localizer.py` experiment replaces the ResNet-18 backbone with an ImageNet-pretrained Vision Transformer (ViT-B/16). It fine-tunes the transformer and two task heads on CUB landmarks; it does not predict bird species or generate captions.

**Input:** the same CUB bird bounding-box crop used by the ResNet pipeline, converted to RGB, resized to `224 × 224`, and normalized with ImageNet channel means and standard deviations. The pretrained ViT splits this image into `16 × 16` patches (196 patches at this input size), projects each patch to a feature vector, adds positional embeddings, and processes the sequence with transformer encoder blocks.

**Output:** for each of the 15 CUB parts in `parts/parts.txt` order, the coordinate head predicts an `(x, y)` point in the resized crop's pixel coordinate frame (nominally `0`–`224`; the linear outputs are not clamped to the crop). The visibility head predicts a sigmoid probability that the part is annotated visible. Training applies MSE only to visible landmark coordinates and weighted binary cross-entropy to visibility. The official CUB training split is divided into seeded, category-stratified train and validation sets; the official test split is held for final evaluation. Runs save the pretrained model ID, split IDs, configuration, best checkpoint, and test metrics under `artifacts/runs/cub-vitb16-localizer-<UTC timestamp>/`. The dashboard can load these checkpoints for image-by-image review.

Install Hugging Face Transformers if it is not already in the environment. The first run downloads the pretrained ViT checkpoint (roughly a few hundred MB) and needs internet access; later runs can use the local Hugging Face cache.

```bash
.venv/bin/python -m pip install transformers
.venv/bin/python -m scripts.train_vit_bird_localizer --device cuda --epochs 30 --patience 5 --batch-size 8 --seed 42
```

Use `--device cpu` if CUDA is unavailable to that Python environment. If the GPU runs out of memory, reduce `--batch-size` to `4` or `2`. `--model-id` selects another compatible Hugging Face ViT checkpoint, `--backbone-lr` and `--head-lr` set separate learning rates, and `--image-folder images_yolo_blur/` runs the same experiment on the cached YOLO-background images.

### YOLO preprocessing comparison

To preprocess each original CUB photograph once and cache the results, run:

```bash
.venv/bin/python -m scripts.preprocess_cub_yolo --device cuda --effect blur
```

The script uses the COCO `bird` class (class ID 14), selects its highest-confidence segmentation mask, and falls back to the largest mask if no bird-class mask is predicted. When no mask is returned it keeps the original image. It transforms the background while retaining foreground pixels, writes a parallel `images_yolo_blur/` image tree, and saves a manifest plus CSV mapping each CUB image ID and original relative path to its cached path and mask status. The official CUB metadata files (`images.txt`, labels, boxes, splits, and part annotations) are not rewritten: IDs and relative paths are preserved, so the cached image for a row is found by replacing the leading `images/` directory with `images_yolo_blur/`. The original metadata and part coordinates remain unchanged. Supported effects are `blur`, `grayscale`, `invert`, `darken`, and `color_shift`.

Then train with the same split seed and settings as the original run, pointing the loader at the cached image folder:

```bash
.venv/bin/python -m scripts.train_bird_localizer --dataset cub --device cuda --epochs 30 --patience 4 --batch-size 8 --seed 42 --image-folder images_yolo_blur/
```

The baseline run used images from `images/`, while this run uses `images_yolo_blur/`; the selected source folder is recorded in `config.json` for each result. YOLO processing runs on raw, full-frame images so the transformed cache can then be cropped and resized by the same annotated-box pipeline as the baseline. The cache is Git-ignored.

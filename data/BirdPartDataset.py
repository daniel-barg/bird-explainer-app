import torch
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

import torchvision.transforms as transforms
from torch.utils.data import Dataset

from .data_helpers import load_image_paths, load_part_annotations, load_part_names, load_train_test_split, load_bounding_box_annotations
from .part_schema import PartSchema, load_part_schema

import cv2

import os

_YOLO_SEGMENTER = None


def _get_yolo_segmenter(weights_path="yolo11n-seg.pt"):
    global _YOLO_SEGMENTER
    if _YOLO_SEGMENTER is None:
        from ultralytics import YOLO
        _YOLO_SEGMENTER = YOLO(weights_path)
    return _YOLO_SEGMENTER

# Custom Dataset Class
class BirdPartDataset(Dataset):
    def __init__(self, images, dataset_path, image_folder = 'images/', transform=True, take_random_sample = True, \
    sample_size = 1000, sample_weighted_by_class = False, img_size = 224, \
    yolo_prep = False, yolo_effect = "color_shift", intensity = 20, schema = None,
    ignore_unmapped_part_ids = False):
        self.image_folder = image_folder
        self.transform = transform
        self.img_size = img_size
        self.yolo_prep = yolo_prep
        self.effect = yolo_effect
        self.intensity = intensity
        # # Load part locations
        # with open(annotation_file, "r") as f:
        #     self.annotations = json.load(f)


        sample_image_ids = None
        if not take_random_sample:
            sample_image_ids = images
        else:

            if not sample_weighted_by_class:
                sample_image_ids = np.random.choice(images, sample_size)

        self.image_paths = load_image_paths(dataset_path, path_prefix=os.path.join(dataset_path, image_folder))
        #print(self.image_paths)

        self.schema = schema or load_part_schema(dataset_path)
        image_parts = load_part_annotations(
            dataset_path, schema=self.schema,
            ignore_unmapped_part_ids=ignore_unmapped_part_ids,
        )

        #print(image_parts)

        # Load in the part data
        self.part_names = list(self.schema.part_names)

        self.bboxes = load_bounding_box_annotations(dataset_path)

        self.annotations = {}

        #print(os.getcwd())
        for image_id in sample_image_ids:
            #print(image_id)
            image_parts_dict = {}
            # print(image_paths[image_id])
            # print(image_parts[image_id])
            parts = image_parts[image_id]
            for part_index, part_loc in enumerate(parts):
                x,y,v = part_loc
                if v == 0: image_parts_dict[self.part_names[part_index]] = {"coords": [0, 0], "visible": False}
                else:

                  bbox_x, bbox_y, bbox_width, bbox_height = self.bboxes[image_id]
                  # print(f"bbox_x {bbox_x}, bbox_y {bbox_y}")
                  # print(f"bbox_width {bbox_width}, bbox_height {bbox_height}")
                  # print(f"x {x},y {y}")

                  image_parts_dict[self.part_names[part_index]] = {"coords": [(x - bbox_x) * self.img_size / bbox_width,\
                                                                      (y- bbox_y) * self.img_size / bbox_height], \
                                                          "visible": True}
                  # print(image_parts_dict[part_names[part_id]])


            self.annotations[image_id] = image_parts_dict

        self.image_files = list(self.annotations.keys())  # List of image filenames
        self.part_names = list(self.schema.part_names)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = self.image_paths[img_name]
        #img_path = os.path.join(self.image_folder, img_name)
        image = Image.open(img_path).convert("RGB")


        #cropping
        bbox_x, bbox_y, bbox_width, bbox_height = self.bboxes[img_name]
        image = image.crop((bbox_x, bbox_y, bbox_x+bbox_width, bbox_y+bbox_height))
        #display(image)

        if self.yolo_prep:
          model_yolo = _get_yolo_segmenter()
          # applying yolo segmentation
          # --- Convert PIL to numpy for YOLO + OpenCV ---
          image_rgb = np.array(image)

          # --- YOLO segmentation + background effect ---
          results = model_yolo(image_rgb)[0]
          if results.masks is not None:
            masks = results.masks.data.cpu().numpy()
            boxes = results.boxes
            selected = None
            if boxes is not None and len(boxes) == len(masks):
              # COCO class 14 is bird. Select the highest-confidence bird mask.
              bird_indices = [i for i, class_id in enumerate(boxes.cls.cpu().numpy()) if int(class_id) == 14]
              if bird_indices:
                selected = max(bird_indices, key=lambda i: float(boxes.conf[i]))
            if selected is None and masks.shape[0] > 0:
              # Generic fallback for cases where the detector does not label a bird.
              selected = int(np.argmax(masks.reshape(masks.shape[0], -1).sum(axis=1)))

            if selected is not None:
              mask = cv2.resize(masks[selected], (image_rgb.shape[1], image_rgb.shape[0]))
              binary_mask = (mask > 0.5).astype(np.uint8)

              background = image_rgb.copy()
              if self.effect == 'blur':
                background = cv2.GaussianBlur(background, (self.intensity * 2 + 1, self.intensity * 2 + 1), 0)

              elif self.effect == 'grayscale':
                  background = cv2.cvtColor(background, cv2.COLOR_RGB2GRAY)
                  background = cv2.cvtColor(background, cv2.COLOR_GRAY2RGB)

              elif self.effect == 'invert':
                  background = cv2.bitwise_not(background)

              elif self.effect == 'darken':
                  background = np.clip(background * 0.3, 0, 255).astype(np.uint8)

              elif self.effect == 'color_shift':
                  background[:, :, 0] = (background[:, :, 0] + self.intensity) % 255  # Shift blue channel
                  background[:, :, 1] = (background[:, :, 1] - self.intensity) % 255  # Shift green channel

              bird = cv2.bitwise_and(image_rgb, image_rgb, mask=binary_mask)
              background = cv2.bitwise_and(background, background, mask=1 - binary_mask)
              combined = cv2.add(bird, background)

              # Convert back to PIL for transforms
              image = Image.fromarray(combined)
                
          else:
            print(img_path)
          


        # Extract part coordinates and visibility
        part_coords = []
        visibility_mask = []

        for part in self.part_names:
            part_info = self.annotations[img_name].get(part, {"coords": [0, 0], "visible": False})
            part_coords.append(part_info["coords"])  # Append (x, y) coordinates
            visibility_mask.append(1.0 if part_info["visible"] else 0.0)  # 1 if visible, 0 if not

        part_coords = torch.tensor(part_coords, dtype=torch.float32).flatten()  # Convert to tensor
        visibility_mask = torch.tensor(visibility_mask, dtype=torch.float32)  # Visibility as tensor

        if self.transform:
            image = transform(image)

        return image, part_coords, visibility_mask
        
# Transformations for images
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((224, 224)),
])


def compute_foreground_background_contrast(foreground, background):

    # Compute average color for each region
    fg_mean = foreground.mean(axis=0)
    bg_mean = background.mean(axis=0)

    # Euclidean distance between foreground and background colors
    contrast = np.linalg.norm(fg_mean - bg_mean)
    return contrast




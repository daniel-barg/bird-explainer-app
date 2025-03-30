import torch
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

import torchvision.transforms as transforms
from torch.utils.data import Dataset

from .data_helpers import load_image_paths, load_part_annotations, load_part_names, load_train_test_split, load_bounding_box_annotations

import os

# Custom Dataset Class
class BirdPartDataset(Dataset):
    def __init__(self, images,image_folder = 'images/', dataset_path = 'bird_explainer_app/data/', transform=True, take_random_sample = True, sample_size = 1000, sample_weighted_by_class = False, img_size = 224):
        self.image_folder = image_folder
        self.transform = transform
        self.img_size = img_size
        # # Load part locations
        # with open(annotation_file, "r") as f:
        #     self.annotations = json.load(f)


        sample_image_ids = None
        if not take_random_sample:
            sample_image_ids = images
        else:

            if not sample_weighted_by_class:
                sample_image_ids = np.random.choice(images, sample_size)

        self.image_paths = load_image_paths(dataset_path, path_prefix= dataset_path + image_folder)
        #print(self.image_paths)

        image_parts = load_part_annotations(dataset_path)

        #print(image_parts)

        # Load in the part data
        part_names = load_part_names(dataset_path)
        part_ids = part_names.keys()
        part_ids = list(sorted(part_ids))

        self.bboxes = load_bounding_box_annotations(dataset_path)

        self.annotations = {}

        #print(os.getcwd())
        for image_id in sample_image_ids:
            #print(image_id)
            image_parts_dict = {}
            # print(image_paths[image_id])
            # print(image_parts[image_id])
            parts = image_parts[image_id]
            for part_id, part_loc in enumerate(parts):
                x,y,v = part_loc
                if v == 0: image_parts_dict[part_names[part_id]] = {"coords": [0, 0], "visible": False}
                else:

                  bbox_x, bbox_y, bbox_width, bbox_height = self.bboxes[image_id]
                  # print(f"bbox_x {bbox_x}, bbox_y {bbox_y}")
                  # print(f"bbox_width {bbox_width}, bbox_height {bbox_height}")
                  # print(f"x {x},y {y}")

                  image_parts_dict[part_names[part_id]] = {"coords": [(x - bbox_x) * self.img_size / bbox_width,\
                                                                      (y- bbox_y) * self.img_size / bbox_height], \
                                                          "visible": True}
                  # print(image_parts_dict[part_names[part_id]])


            self.annotations[image_id] = image_parts_dict

        self.image_files = list(self.annotations.keys())  # List of image filenames
        self.part_names = list(self.annotations[self.image_files[0]].keys())  # List of bird parts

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




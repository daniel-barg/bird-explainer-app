import torch
from torch.utils.data import DataLoader
from .BirdPartDataset import BirdPartDataset
from .data_helpers import split_train_validation
from .part_schema import load_part_schema

class BirdPartDatasetCollection:
    def __init__(self, train_images, test_images, dataset_path,\
    train_size = None, val_size = 0.15, test_size = None, \
    batch_size = 8, num_workers = 4, yolo_prep = False, yolo_effect = "color_shift", seed = 42,
    image_folder = 'images/', stratify_labels = None):
        train_ids, val_ids = split_train_validation(
            train_images, val_size, seed, stratify_labels=stratify_labels
        )
        if train_size is not None:
            train_ids = train_ids[:train_size]
        test_ids = list(test_images)
        if test_size is not None:
            test_ids = test_ids[:test_size]

        schema = load_part_schema(dataset_path)
        common = dict(dataset_path=dataset_path, take_random_sample=False,
                      yolo_prep=yolo_prep, yolo_effect=yolo_effect, schema=schema,
                      image_folder=image_folder)
        self.train_dataset = BirdPartDataset(images=train_ids, **common)
        self.val_dataset = BirdPartDataset(images=val_ids, **common)
        self.test_dataset = BirdPartDataset(images=test_ids, **common)

        self.batch_size = batch_size

        self.train_ids = list(train_ids)
        self.val_ids = list(val_ids)
        self.test_ids = list(test_ids)
        self.train_size = len(self.train_dataset)
        self.val_size = len(self.val_dataset)
        self.test_size = len(self.test_dataset)

        # Create DataLoaders for each dataset
        generator = torch.Generator().manual_seed(seed)
        self.train_loader = DataLoader(self.train_dataset, batch_size = batch_size, num_workers = num_workers, shuffle=True, generator=generator)
        self.val_loader = DataLoader(self.val_dataset, batch_size=batch_size, num_workers = num_workers, shuffle=False)
        self.test_loader = DataLoader(self.test_dataset, batch_size=batch_size, num_workers = num_workers, shuffle=False)

    # def split_dataset(self):
    #     # Split the dataset into train, validation, and test sets
    #     total_size = len(self.dataset)
    #     train_size = int((1 - self.validation_split - self.test_split) * total_size)
    #     val_size = int(self.validation_split * total_size)
    #     test_size = total_size - train_size - val_size

    #     train_dataset, remaining_dataset = torch.utils.data.random_split(self.dataset, [train_size, val_size + test_size])
    #     val_dataset, test_dataset = torch.utils.data.random_split(remaining_dataset, [val_size, test_size])

    #     return train_dataset, val_dataset, test_dataset

    def get_loaders(self):
        return {
            'train': self.train_loader,
            'val': self.val_loader,
            'test': self.test_loader
        }

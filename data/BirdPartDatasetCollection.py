import random
import torch

from torch.utils.data import DataLoader
from .BirdPartDataset import BirdPartDataset

class BirdPartDatasetCollection:
    def __init__(self, train_images, test_images, dataset_path,\
    train_size = 1000, val_size = 200, test_size = 1000, \
    batch_size = 8, num_workers = 4, yolo_prep = False, yolo_effect = "color_shift"):
        #train_images = [dataset_path + image_path for image_path in train_images]
        #test_images = [dataset_path + image_path for image_path in test_images]
        
        
        random.shuffle(train_images)
        random.shuffle(test_images)
        self.train_dataset = BirdPartDataset(images = train_images[0:train_size], take_random_sample = False, dataset_path = dataset_path, yolo_prep = yolo_prep, yolo_effect = yolo_effect)
        self.val_dataset = BirdPartDataset(images = train_images[train_size:], sample_size = val_size, dataset_path = dataset_path, yolo_prep = yolo_prep, yolo_effect = yolo_effect) 
        self.test_dataset = BirdPartDataset(images = test_images, sample_size = test_size, dataset_path = dataset_path, yolo_prep = yolo_prep, yolo_effect = yolo_effect)

        self.batch_size = batch_size

        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size

        # Create DataLoaders for each dataset
        self.train_loader = DataLoader(self.train_dataset, batch_size = batch_size, num_workers = num_workers, shuffle=True)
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
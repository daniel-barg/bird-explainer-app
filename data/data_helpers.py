import os
import sys
import math
import random
from .part_schema import PartSchema, load_part_schema

def load_bounding_box_annotations(dataset_path=''):
  
  bboxes = {}
  
  with open(os.path.join(dataset_path, 'bounding_boxes.txt')) as f:
    for line in f:
      pieces = line.strip().split()
      image_id = pieces[0]
      bbox = [float(edge) for edge in pieces[1:]]
      bboxes[image_id] = bbox
  
  return bboxes

def load_part_annotations(dataset_path='', schema: PartSchema | None = None,
                          ignore_unmapped_part_ids=False):
  
  parts = {}
  schema = schema or load_part_schema(dataset_path)
  
  with open(os.path.join(dataset_path, 'parts/part_locs.txt')) as f:
    for line in f:
      pieces = line.strip().split()
      image_id = pieces[0]
      parts.setdefault(image_id, [[0, 0, 0] for _ in range(schema.num_parts)])
      part_id = int(pieces[1])
      try:
        part_index = schema.id_to_index(part_id)
      except ValueError:
        if ignore_unmapped_part_ids:
          continue
        raise
      parts[image_id][part_index] = [float(part_coord) for part_coord in pieces[2:]]

  return parts  
  
def load_part_names(dataset_path=''):
  
  names = {}

  with open(os.path.join(dataset_path, 'parts/parts.txt')) as f:
    for line in f:
      pieces = line.strip().split()
      part_id = int(pieces[0])
      names[part_id] = ' '.join(pieces[1:])
  
  return names  
    
def load_class_names(dataset_path=''):
  
  names = {}
  
  with open(os.path.join(dataset_path, 'classes.txt')) as f:
    for line in f:
      pieces = line.strip().split()
      class_id = pieces[0]
      names[class_id] = ' '.join(pieces[1:])
  
  return names

def load_image_labels(dataset_path=''):
  labels = {}
  
  with open(os.path.join(dataset_path, 'image_class_labels.txt')) as f:
    for line in f:
      pieces = line.strip().split()
      image_id = pieces[0]
      class_id = pieces[1]
      labels[image_id] = class_id
  
  return labels
        
def load_image_paths(dataset_path='', path_prefix=''):
  
  paths = {}
  
  with open(os.path.join(dataset_path, 'images.txt')) as f:
    for line in f:
      pieces = line.strip().split()
      image_id = pieces[0]
      path = os.path.join(path_prefix, pieces[1])
      paths[image_id] = path
  
  return paths

def load_image_sizes(dataset_path=''):
  
  sizes = {}
  
  with open(os.path.join(dataset_path, 'sizes.txt')) as f:
    for line in f:
      pieces = line.strip().split()
      image_id = pieces[0]
      width, height = [int(x) for x in pieces[1:]]
      sizes[image_id] = [width, height]
  
  return sizes

def load_hierarchy(dataset_path=''):
  
  parents = {}
  
  with open(os.path.join(dataset_path, 'hierarchy.txt')) as f:
    for line in f:
      pieces = line.strip().split()
      child_id, parent_id = pieces
      parents[child_id] = parent_id
  
  return parents

def load_photographers(dataset_path=''):
  
  photographers = {}
  with open(os.path.join(dataset_path, 'photographers.txt')) as f:
    for line in f:
      pieces = line.strip().split()
      image_id = pieces[0]
      photographers[image_id] = ' '.join(pieces[1:])
  
  return photographers

def load_train_test_split(dataset_path='', yolo_subset = False):
  train_images = []
  test_images = []
  no_yolo_id = load_no_yolo_ids(dataset_path) if yolo_subset else set()

  with open(os.path.join(dataset_path, 'train_test_split.txt')) as f:

    
    for line in f:
      pieces = line.strip().split()
      image_id = pieces[0]
      is_train = int(pieces[1])
      if is_train:
        if (not yolo_subset) or (yolo_subset and image_id not in no_yolo_id):
          train_images.append(image_id)
      else:
        if (not yolo_subset) or (yolo_subset and image_id not in no_yolo_id):
          test_images.append(image_id)
        
  return train_images, test_images 

def split_train_validation(train_image_ids, validation_size=0.15, seed=42, stratify_labels=None):
  """Deterministically split supplied training IDs; never draws from test IDs.

  `validation_size` may be a fraction in (0, 1) or an integer image count.
  When `stratify_labels` maps image IDs to category labels, allocate
  validation examples proportionally within categories using largest
  remainders, while keeping at least one example per eligible category in
  both splits. The returned lists are disjoint and reproducible.
  """
  ids = list(train_image_ids)
  if len(ids) != len(set(ids)):
    raise ValueError("Training image IDs must be unique")
  if isinstance(validation_size, float):
    if not 0 < validation_size < 1:
      raise ValueError("Fractional validation_size must be between 0 and 1")
    val_count = round(len(ids) * validation_size)
  else:
    val_count = int(validation_size)
    if not 0 < val_count < len(ids):
      raise ValueError("Integer validation_size must be between 1 and len(train_ids)-1")
  if not 0 < val_count < len(ids):
    raise ValueError("Validation split must leave at least one training example")
  rng = random.Random(seed)
  if stratify_labels is None:
    rng.shuffle(ids)
    return ids[val_count:], ids[:val_count]

  missing_labels = [image_id for image_id in ids if image_id not in stratify_labels]
  if missing_labels:
    raise ValueError(f"Missing stratification labels for {len(missing_labels)} training IDs")
  groups = {}
  for image_id in ids:
    groups.setdefault(stratify_labels[image_id], []).append(image_id)
  eligible = [label for label, members in groups.items() if len(members) >= 2]
  if val_count < len(eligible):
    raise ValueError(
      f"Validation size {val_count} is too small to include all {len(eligible)} categories "
      "with at least two training examples"
    )

  quotas = {label: len(members) * val_count / len(ids) for label, members in groups.items()}
  allocation = {}
  lower_bounds = {}
  upper_bounds = {}
  for label, members in groups.items():
    lower = 1 if len(members) >= 2 else 0
    upper = len(members) - 1 if len(members) >= 2 else 0
    lower_bounds[label] = lower
    upper_bounds[label] = upper
    allocation[label] = min(upper, max(lower, math.floor(quotas[label])))

  while sum(allocation.values()) < val_count:
    candidates = [label for label in groups if allocation[label] < upper_bounds[label]]
    if not candidates:
      raise ValueError("Unable to allocate the requested validation size while preserving train examples")
    label = max(candidates, key=lambda key: (quotas[key] - allocation[key], key))
    allocation[label] += 1
  while sum(allocation.values()) > val_count:
    candidates = [label for label in groups if allocation[label] > lower_bounds[label]]
    if not candidates:
      raise ValueError("Unable to reduce validation allocation to the requested size")
    label = min(candidates, key=lambda key: (quotas[key] - allocation[key], key))
    allocation[label] -= 1

  train_ids, validation_ids = [], []
  for label in sorted(groups):
    members = groups[label]
    rng.shuffle(members)
    n_validation = allocation[label]
    validation_ids.extend(members[:n_validation])
    train_ids.extend(members[n_validation:])
  rng.shuffle(train_ids)
  rng.shuffle(validation_ids)
  return train_ids, validation_ids

def load_no_yolo_ids(dataset_path = ''):
  no_yolo_ids_arr = []
  with open(os.path.join(dataset_path, 'images_without_yolo_id.txt')) as f:
    for line in f:
      no_yolo_ids_arr.append(line.strip())

  return no_yolo_ids_arr

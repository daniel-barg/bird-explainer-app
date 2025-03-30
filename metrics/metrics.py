import torch
import numpy as np
import torch.nn.functional as F
from ..inputs import Inputs

from scipy.spatial import Voronoi
from shapely.geometry import Polygon

from sklearn.metrics import precision_score, recall_score, f1_score

# def iou_voronoi(pred_voronoi, true_voronoi):
#     intersection = (pred_voronoi & true_voronoi).sum(dim=(0, 1))  # Element-wise AND
#     union = (pred_voronoi | true_voronoi).sum(dim=(0, 1))  # Element-wise OR
#     return (intersection / (union + 1e-6)).mean()  # Avoid division by zero

def evaluate_batch(inputs: Inputs):
    val_metrics = {}
    for i, metric_fn in enumerate(inputs['metrics']):
        metric_result = metric_fn(inputs)
        val_metrics[metric_fn.__name__] = metric_result

    return val_metrics

def average_point_distance(inputs: Inputs):
    num_parts = inputs['true_visibility'].shape[1]
    batch_size = inputs['pred_coords'].shape[0]
    mask = inputs['true_visibility'].bool().repeat_interleave(2, dim = 1).reshape(num_parts * batch_size,2)
    visible_true = inputs['true_coords'].reshape(num_parts * batch_size, 2)[mask]
    visible_pred = inputs['pred_coords'].reshape(num_parts * batch_size, 2)[mask]
    return torch.norm(visible_true - visible_pred).mean().item()

def visibility_metrics(inputs: Inputs):
    y_true = inputs['true_visibility'].squeeze(0).cpu().numpy()
    y_pred = (torch.sigmoid(inputs['pred_visibility']) > 0.5).squeeze(0).int().cpu().numpy()  # Apply sigmoid for probabilities
    print(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    return precision, recall, f1

def rmse_pointwise_loss(inputs: Inputs):
    mask = inputs['true_visibility'].repeat_interleave(2, dim=1)
    coord_loss_tensor = (inputs['pred_coords'] - inputs['true_coords']) ** 2 * mask
    coord_loss = coord_loss_tensor.sum() / mask.sum()
    return torch.sqrt(coord_loss).item()


def compute_voronoi_polygons(coords_np, bounding_box_size = 224):
    """
    Compute Voronoi diagram for the provided coordinates.
    
    Args:
    - coords: A tensor of shape (num_parts, 2) containing (x, y) coordinates.
    
    Returns:
    - voronoi: The Voronoi diagram as a 2D mask (image-like) representation.
    """

    # Compute the Voronoi diagram
    vor = Voronoi(coords_np)
    bounding_rectangle = Polygon(((0.,0.), (0., 224.), (224., 224.), (224., 0.), (0.,0.)))
    # Return the Voronoi diagram as a mask (or image-like array)
    # You may want to return the diagram as an image, but this is a basic approach
    # Example: Creating a Voronoi diagram on a grid
    # Create an empty grid
    polygons = []
    for region_index in vor.regions:
      if not region_index or -1 in region_index:
        continue
      region_vertices = [vor.vertices[i] for i in region_index]
      polygons.append(Polygon(region_vertices).intersection(bounding_rectangle))
    return polygons, vor

def calculate_iou(polygon1, polygon2):
    """Calculates the Intersection over Union (IoU) of two polygons.

    Args:
        polygon1: The first polygon (Shapely Polygon object).
        polygon2: The second polygon (Shapely Polygon object).

    Returns:
        The IoU value (float) between 0 and 1.
    """
    intersection_area = polygon1.intersection(polygon2).area
    union_area = polygon1.union(polygon2).area
    
    if union_area == 0:
        return 0.0  # Handle cases where polygons are empty or disjoint
    
    return intersection_area / union_area

def compare_voronoi_iou(inputs: Inputs):
    """
    Calculates the average IoU between Voronoi diagrams generated 
    from two sets of points.

    Args:
        points1: A list of 2D points for the first Voronoi diagram.
        points2: A list of 2D points for the second Voronoi diagram.

    Returns:
        The average IoU value (float).
    """

    num_parts = inputs['true_visibility'].shape[1]
    batch_size = inputs['pred_coords'].shape[0]
    mask = inputs['true_visibility'].bool().repeat_interleave(2, dim = 1).reshape(num_parts * batch_size,2)

    visible_true = inputs['true_coords'].reshape(num_parts * batch_size, 2)[mask]
    visible_pred = inputs['pred_coords'].reshape(num_parts * batch_size, 2)[mask]
    
    num_vis_points = int(len(visible_true)/2)

    # Convert tensor to numpy array (if needed)
    points1 = visible_true.reshape(num_vis_points, 2).cpu().numpy()
    #print(points1)
    points2 = visible_pred.reshape(num_vis_points, 2).cpu().numpy()
    #print(points2)
    polygons1, vor1 = compute_voronoi_polygons(points1)
    polygons2, vor2 = compute_voronoi_polygons(points2)
    #return polygons1, polygons2
    #print(polygons1[0],"\n", polygons2[0])


    #assert len(polygons1) == len(polygons2)
    # Ensure both sets of polygons have the same number of elements
    #min_len = min(len(polygons1), len(polygons2))
    iou_by_region = [calculate_iou(polygons1[i], polygons2[i]) for i in range(len(polygons1))]
    avg_iou = np.sum(iou_by_region) / len(polygons1)
    print(iou_by_region)
    return avg_iou, iou_by_region, vor1, vor2, polygons1, polygons2 # if min_len > 0 else 0.0




import torch
from data import BirdPartDatasetCollection
from model import BirdPartLocalizationModel
from typing import TypedDict, Callable, List, Optional

# loss_fns is a list of these callable functions
LossFunction = Callable[[TypedDict], torch.Tensor]
MetricFunction = Callable[[TypedDict], torch.Tensor]

class Inputs(TypedDict, total=False):
    model: Optional[BirdPartLocalizationModel]
    dataset_collection: Optional[BirdPartDatasetCollection]
    pred_coords: torch.Tensor
    true_coords: torch.Tensor
    pred_visibility: torch.Tensor
    true_visibility: torch.Tensor
    loss_fns: List[LossFunction]  # List of loss functions
    loss_lambdas: Optional[List[float]]  # Corresponding weights
    loss_normalizers: Optional[List[float]]
    metrics: Optional[List[MetricFunction]]
    normalize_or_not: Optional[bool]
    epsilon: Optional[float]   # Optional for Sinkhorn
    n_iters: Optional[int]     # Optional for Sinkhorn
    scaling_factor: Optional[int]  # Optional for Sinkhorn
    delta: Optional[float]     # Optional for Huber Loss
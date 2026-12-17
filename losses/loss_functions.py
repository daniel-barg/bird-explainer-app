import torch
import torch.nn.functional as F
import ot  # Python Optimal Transport (pip install POT)

from inputs import Inputs

# Each loss function takes Inputs and returns a torch.Tensor (the loss value)

loss_means = {'mse_for_visible_points': 1055.671223876953,
 'weighted_bce_loss': 0.2404888104200363,
 'huber_pointwise_loss': 22.54360947418213,
 'batch_sinkhorn_distance': 0.20504145967960358,
 'sinkhorn_distance': 0.20504145967960358}

def combined_loss(inputs: Inputs):
    """
    Generalized combined loss function.
    Accepts a list of loss functions and their corresponding lambdas (weights).
    """
    if 'loss_normalizers' not in inputs:
      if inputs.get('normalize_or_not', True):
        inputs['loss_normalizers'] = [1./loss_means[loss_fn.__name__] for loss_fn in inputs['loss_fns']]
      else:
        inputs['loss_normalizers'] = [1.0] * len(inputs['loss_fns'])
    if 'loss_lambdas' not in inputs:
      inputs['loss_lambdas'] = [1.0] * len(inputs['loss_fns'])
    # Accumulate the total loss
    losses = {}
    total_loss = 0.0
    for i, loss_fn in enumerate(inputs['loss_fns']):
        weight = inputs['loss_lambdas'][i] * inputs['loss_normalizers'][i]
        component_loss = loss_fn(inputs)
        #losses.append(component_loss)
        #print(f'{loss_fn.__name__}: {component_loss}')
        total_loss += weight * component_loss
        losses[loss_fn.__name__] = (weight * component_loss).item()

    return total_loss, losses


def mse_for_visible_points(inputs: Inputs):
    mask = inputs['true_visibility'].repeat_interleave(2, dim=1)
    coord_loss_tensor = (inputs['pred_coords'] - inputs['true_coords']) ** 2 * mask
    coord_loss = coord_loss_tensor.sum() / mask.sum()
    return coord_loss

def weighted_bce_loss(inputs: Inputs):
    alpha = inputs.get('alpha', 0.7)
    weight = inputs['true_visibility'] * alpha + (1 - inputs['true_visibility']) * (1 - alpha)
    return F.binary_cross_entropy(inputs['pred_visibility'], inputs['true_visibility'], weight=weight)

def huber_pointwise_loss(inputs: Inputs):
    """
    Huber loss for pointwise comparison, allowing minor deviations but punishing large ones.
    Uses delta if present, otherwise defaults to 1.0.
    """

    num_parts = inputs['true_visibility'].shape[1]
    batch_size = inputs['pred_coords'].shape[0]
    visible_indices = inputs['true_visibility'].bool()
    mask = inputs['true_visibility'].bool().repeat_interleave(2, dim = 1).reshape(num_parts * batch_size,2)
    visible_true = inputs['true_coords'].reshape(num_parts * batch_size, 2)[mask]
    visible_pred = inputs['pred_coords'].reshape(num_parts * batch_size, 2)[mask]

    # Use delta if present, else default to 1.0
    delta = inputs.get('delta', 1.0)
    return F.smooth_l1_loss(visible_pred, visible_true, beta=delta)  # Huber Loss

def combined_mse_visibility_loss(pred_coords, true_coords, pred_visibility, true_visibility):
    """
    Loss function to penalize incorrect part locations & visibility.

    Args:
      pred_coords: (batch, num_parts * 2) - predicted (x, y) locations
      true_coords: (batch, num_parts * 2) - ground truth (x, y) locations
      pred_visibility: (batch, num_parts) - predicted visibility scores (0-1)
      true_visibility: (batch, num_parts) - true visibility mask (1 if visible, 0 if missing)

    Returns:
      Combined loss: MSE for visible parts + BCE for visibility prediction
    """
    # MSE Loss for (x, y), applied only to visible parts
    coord_loss = mse_for_visible_points(pred_coords, true_coords, true_visibility)
    #print(f"pred_coords {pred_coords}, true_coords {true_coords}")
    #print(f"coord_loss {coord_loss}")

    # Binary Cross-Entropy (BCE) Loss for visibility classification
    visibility_loss = weighted_bce_loss(pred_visibility, true_visibility)
    #print(f"pred_visibility {pred_visibility}, true_visibility {true_visibility}")
    #print(f"visibility_loss {visibility_loss}")

    return coord_loss * (1+visibility_loss)  # Combine both losses

s_epsilon_default = 0.1
s_num_iters_default = 50
s_scaling_factor_default = 224

def batch_sinkhorn_distance(inputs: Inputs):
    """
    Computes the Sinkhorn Distance for a batch of images, comparing predicted and true coordinates using visibility masks.
    All operations are performed on the GPU.
    """
    epsilon = inputs.get('delta', 1.0)

    batch_size = inputs['pred_coords'].shape[0]  # Get the batch size (number of images)
    sinkhorn_distances = []

    # Process the entire batch at once
    for i in range(batch_size):
        # Extract the coordinates and visibility for the current image
        pred_coords = inputs['pred_coords'][i].unsqueeze(0)  # Shape (1, 2 * num_points)
        true_coords = inputs['true_coords'][i].unsqueeze(0)  # Shape (1, 2 * num_points)
        true_visibility = inputs['true_visibility'][i].unsqueeze(0)   # Shape (1, num_points)

        sinkhorn_input = Inputs({
          'pred_coords': pred_coords,
          'true_coords': true_coords,
          'true_visibility': true_visibility,
          'epsilon': inputs.get('epsilon', s_epsilon_default),
          'num_iters': inputs.get('num_iters', s_num_iters_default),
          'scaling_factor': inputs.get('scaling_factor', s_scaling_factor_default)
        })

        # Call the original sinkhorn_distance function for the current image (already on GPU)
        distance = sinkhorn_distance(sinkhorn_input)
        sinkhorn_distances.append(distance)

    # Stack the results for the entire batch
    return torch.stack(sinkhorn_distances).mean()

def sinkhorn_distance(inputs: Inputs):
    """
    Computes Sinkhorn Distance (an approximation of EMD) between two point sets.
    This is useful for comparing the overall Voronoi structure.
    """
    epsilon= inputs.get('epsilon', s_epsilon_default)
    num_iters= inputs.get('num_iters', s_num_iters_default)
    scaling_factor= inputs.get('scaling_factor', s_scaling_factor_default)

    # Normalize the coordinates to the range [0, 1]
    pred_coords = inputs['pred_coords'] / scaling_factor
    true_coords = inputs['true_coords'] / scaling_factor
    device = true_coords.device

    #print(pred_coords)
    
    # Initialize lists for the visible coordinates
    pred_vis_coords = []
    true_vis_coords = []


    # Loop over the true_visibility tensor to collect visible points
    for i, v in enumerate(inputs['true_visibility'].squeeze()):  # Remove extra dimensions if necessary
        if v == 1:
            pred_vis_coords.append([pred_coords[0, 2*i], pred_coords[0, 2*i+1]])  # Accessing pred_coords on the 0th dimension (batch size)
            true_vis_coords.append([true_coords[0, 2*i], true_coords[0, 2*i+1]])  # Accessing true_coords similarly

    # Convert the lists to tensors on the same device
    pred_vis_coords = torch.tensor(pred_vis_coords, device=device)
    true_vis_coords = torch.tensor(true_vis_coords, device=device)

    # Compute the cost matrix (Euclidean distance between each pair of points)
    cost_matrix = torch.cdist(true_vis_coords, pred_vis_coords, p=2)  # Euclidean cost matrix

    # Weights for each set (uniform distribution)
    num_vis_coords = len(pred_vis_coords)
    gt_weights = torch.ones(num_vis_coords, device=device) / num_vis_coords
    pred_weights = torch.ones(num_vis_coords, device=device) / num_vis_coords

    # Convert tensors to NumPy arrays for ot.sinkhorn2
    cost_matrix_np = cost_matrix.cpu().numpy()
    gt_weights_np = gt_weights.cpu().numpy()
    pred_weights_np = pred_weights.cpu().numpy()

    # Compute Sinkhorn distance (this returns a scalar, we need to convert it back to a tensor)
    transport_distance = ot.sinkhorn2(gt_weights_np, pred_weights_np, cost_matrix_np, reg=epsilon, num_iters = num_iters)

    # Return the result as a tensor on the same device
    return torch.tensor(transport_distance, device=device)

# def voronoi_area_loss(pred_voronoi_areas, gt_voronoi_areas):
#     """
#     Compares the relative areas of each Voronoi cell to ensure shape consistency.
#     """
#     return F.mse_loss(pred_voronoi_areas, gt_voronoi_areas)  # Penalizes stretched regions







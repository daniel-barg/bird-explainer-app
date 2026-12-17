import torch
from inputs import Inputs
from losses import combined_loss

# def model_mse_error(model, dataset_loader, device):
#     model.eval()
#     total_error = 0

#     with torch.no_grad():  # Disable gradient computation
#         for images, targets, visibility_mask in dataset_loader:
#             images, targets, visibility_mask = images.to(device), targets.to(device), visibility_mask.to(device)
#             pred_coords, pred_visibility = model(images)  # Get predictions
#             total_error += mse_for_visible_points(pred_coords, targets, visibility_mask)

#     return total_error / len(dataset_loader)  # Return the average error

def evaluate_model(inputs, model, val_or_test, device):
    total_loss = 0
    losses = {}
    for fn in inputs['loss_fns']: losses[fn.__name__] = 0

    model.eval()

    if val_or_test == 'val':
      data_loader = inputs['dataset_collection'].val_loader
    elif val_or_test == 'test':
      data_loader = inputs['dataset_collection'].test_loader
    else:
      raise ValueError("val_or_test must be either 'val' or 'test'")
    total_examples = 0
    with torch.no_grad():
      for images, targets, visibility_mask in data_loader:
          images, inputs['true_coords'], inputs['true_visibility'] = images.to(device), targets.to(device), visibility_mask.to(device)
          inputs['pred_coords'], inputs['pred_visibility'] = model(images)  # Get predictions
          batch_loss, batch_losses = combined_loss(inputs)
          batch_size = images.shape[0]
          total_examples += batch_size
          for k in losses: losses[k] += batch_losses[k] * batch_size
        
          total_loss += batch_loss.item()

    if total_examples == 0:
        raise ValueError(f"Cannot evaluate an empty {val_or_test} data loader")
    for k in losses: losses[k] /= total_examples
    avg_loss = total_loss / len(data_loader)
    return avg_loss, losses


def evaluate_batch(model, data_loader, metrics):
    """Evaluate metrics over a loader yielding (images, coords, visibility)."""
    model.eval()
    totals = {metric.__name__: None for metric in metrics}
    total_examples = 0

    with torch.no_grad():
        for images, true_coords, true_visibility in data_loader:
            device = next(model.parameters()).device
            images = images.to(device)
            true_coords = true_coords.to(device)
            true_visibility = true_visibility.to(device)
            pred_coords, pred_visibility = model(images)

            metric_inputs = Inputs({
                'pred_coords': pred_coords,
                'pred_visibility': pred_visibility,
                'true_coords': true_coords,
                'true_visibility': true_visibility,
            })
            batch_size = images.shape[0]
            total_examples += batch_size

            for metric in metrics:
                result = metric(metric_inputs)
                values = result if isinstance(result, tuple) else (result,)
                values = torch.as_tensor(values, dtype=torch.float64)
                if totals[metric.__name__] is None:
                    totals[metric.__name__] = torch.zeros_like(values)
                if totals[metric.__name__].shape != values.shape:
                    raise ValueError(f"Metric {metric.__name__} returned inconsistent result shapes")
                totals[metric.__name__] += values * batch_size

    if total_examples == 0:
        raise ValueError("Cannot evaluate metrics on an empty data loader")

    averages = {}
    for metric in metrics:
        average = totals[metric.__name__] / total_examples
        averages[metric.__name__] = tuple(average.tolist()) if average.ndim else average.item()
    return averages

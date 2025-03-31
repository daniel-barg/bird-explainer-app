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
      dataset_length = len(inputs['dataset_collection'].val_dataset)
    else: 
      data_loader = inputs['dataset_collection'].test_loader
      dataset_length = len(inputs['dataset_collection'].test_dataset)
    with torch.no_grad():
      for images, targets, visibility_mask in data_loader:
          images, inputs['true_coords'], inputs['true_visibility'] = images.to(device), targets.to(device), visibility_mask.to(device)
          inputs['pred_coords'], inputs['pred_visibility'] = model(images)  # Get predictions
          batch_loss, batch_losses = combined_loss(inputs)
          for k in losses: losses[k] += batch_losses[k]
        
          total_loss += batch_loss.item()

    for k in losses: losses[k] /= dataset_length
    avg_loss = total_loss / dataset_length
    return avg_loss, losses


def evaluate_batch(model, data_loader, metrics):
    model.eval()  # Set model to eval mode

    metric_scores = {}
    for metric in metrics:
      metric_scores[metric.__name__] = []

    with torch.no_grad():  # Disable gradient calculation for evaluation
        for batch in data_loader:
            # Extract data from batch (assuming data loader provides batches of 8 files)
            pred_coords = model(batch['input_images'])  # Model predictions for coords (batch_size, num_points * 2)
            true_coords = batch['true_coords']  # Ground truth coordinates
            pred_visibility = model(batch['visibility_logits'])  # Model predictions for visibility (batch_size, num_parts)
            true_visibility = batch['true_visibility']  # Ground truth visibility

            metric_inputs = Inputs({
              'pred_coords': pred_coords,
              'pred_visibility': pred_visibility,
              'true_coords': true_coords,
              'true_visibility': true_visibility
            })
            for metric in metrics:
              metric_scores[metric.__name].append(metric(metric_inputs))
            

    metric_averages = {}
    for metric in metrics:
      metric_averages[metric.__name] = torch.tensor(metric_scores[metric.__name]).mean().item()

    return metric_averages

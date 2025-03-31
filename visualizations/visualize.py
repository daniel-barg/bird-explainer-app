import torch
import matplotlib.pyplot as plt 
import torchvision.transforms as transforms
# from helpers import get_loss_for_one_image
from ipywidgets import interact, interactive, IntSlider
import ipywidgets as widgets
import numpy as np
from losses import combined_loss
from losses.loss_functions import loss_means

# loss_fns_disp_names = {'mse_for_visible_points':'mse', 'sinkhorn_distance':'em'}

# Function to display a single image with predictions
def show_sample_image_with_preds(i, inputs, model, device, print_losses=False, loss_fns=[]):
    """
    Display an image with ground truth and predicted coordinates, using the updated inputs dictionary.
    """
    model.eval()

    # Get a sample from the dataset
    sample_image, true_coords, true_visibility = [
        obj.unsqueeze(0).to(device) for obj in inputs['dataset_collection'].test_dataset[i]
    ]

    plt.figure(figsize=(8, 8))

    # Display losses if enabled
    if print_losses:
        for j, loss_fn in enumerate(inputs['loss_fns']):
            # Get loss using the updated inputs structure
            inputs['true_coords'] = true_coords
            inputs['true_visibility'] = true_visibility
            inputs['pred_coords'], inputs['pred_visibility'] = model(sample_image)

            # Calculate loss
            loss = loss_fn(inputs)/loss_means[loss_fn.__name__]
            loss_fn_disp_name = ''.join([s[0] for s in loss_fn.__name__.split('_')])
            plt.text(150, 10 + j * 15, f'{loss_fn_disp_name}: {loss:.2f}', 
                     bbox=dict(facecolor='red', alpha=0.5))

    # Detach and convert to numpy
    true_coords = true_coords.cpu().detach().numpy().reshape(-1, 2)
    pred_coords = inputs['pred_coords'].cpu().detach().numpy().reshape(-1, 2)
    true_visibility = true_visibility.cpu().detach().numpy().reshape(-1)

    # --- Un-normalize and convert to RGB ---
    inv_normalize = transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
    )

    # Apply inverse normalization
    sample_image = inv_normalize(sample_image.squeeze(0).cpu())
    sample_image = sample_image.permute(1, 2, 0).numpy()

    # Plot image with predictions
    plt.imshow(sample_image)

    num_points = min(len(true_coords), len(true_visibility))
    for k in range(num_points):
        x, y = true_coords[k]
        if true_visibility[k]:
            plt.scatter(x, y, c="green", s=50)
            plt.text(x, y, f'{k}', color='white')

    # Plot predicted coordinates in red
    num_preds = min(len(pred_coords), len(true_visibility))
    for k in range(num_preds):
        x, y = pred_coords[k]
        if true_visibility[k]:
            plt.scatter(x, y, c="red", s=50)
            plt.text(x, y, f'{k}', color='yellow')

# Function to generate an interactive panel with navigation through images
def interactive_image_gallery(inputs, model, device, print_losses, chosen_size=20):
    """
    Create an interactive gallery of images to navigate with a slider.
    Uses the new inputs dictionary structure.
    """
    model.eval()

    # Randomly select images
    dataset = inputs['dataset_collection'].test_dataset
    selected_indices = np.random.choice(len(dataset), chosen_size)

    # Compute loss for each selected image
    losses_with_indices = []
    for idx in selected_indices:
        sample_image, true_coords, true_visibility = [obj.unsqueeze(0).to(device) for obj in dataset[idx]]

        inputs['true_coords'] = true_coords
        inputs['true_visibility'] = true_visibility
        inputs['pred_coords'], inputs['pred_visibility'] = model(sample_image)

        # Get loss using the updated inputs structure
        loss = combined_loss(inputs)[0].item()
        losses_with_indices.append((idx, loss))

    # Sort by loss
    sorted_losses = sorted(losses_with_indices, key=lambda x: x[1])
    sorted_indices = [x[0] for x in sorted_losses]

    # Create interactive slider
    slider = IntSlider(value=0, min=0, max=chosen_size - 1, step=1, description='Image Index:')

    def update_image(i):
        show_sample_image_with_preds(sorted_indices[i], inputs, model, device, print_losses)

    # Interactive widget
    interactive_plot = interactive(update_image, i=slider)
    display(interactive_plot)



def graph_training_and_validation_losses(training_losses, validation_losses):
    plt.plot(training_losses, label="Training Loss")
    plt.plot(validation_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()


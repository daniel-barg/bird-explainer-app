import torch
import matplotlib.pyplot as plt 
import torchvision.transforms as transforms
# from helpers import get_loss_for_one_image
# from ipywidgets import interact, interactive, IntSlider
# import ipywidgets as widgets
# import numpy as np

# loss_fns_disp_names = {'mse_for_visible_points':'mse', 'sinkhorn_distance':'em'}

# def show_sample_image_with_preds(i, visualizing_dataset, model, device, print_losses = False, loss_fns = []):
    
#     # Get a test image
#     #plt.text(0, 224, f'index:{i}', bbox=dict(facecolor='red', alpha=0.5)),\
#                 #horizontalalignment='center',verticalalignment='center')
#     sample_image, true_coords, true_visibility = [obj.unsqueeze(0).to(device) for obj in visualizing_dataset[i]]
#     if print_losses:
#         for i, loss_fn in enumerate(loss_fns):
#             loss = get_loss_for_one_image(model = model, loss_fn = loss_fn,\
#                                            image = sample_image, true_coords = true_coords, true_visibility = true_visibility)
#             plt.text(150, 10 + i * 15, f'{loss_fns_disp_names[loss_fn.__name__]}: {loss:.2f}', bbox=dict(facecolor='red', alpha=0.5))#,\
#                 #horizontalalignment='center',verticalalignment='center')

#     true_coords = true_coords.cpu().detach().numpy().reshape(-1, 2)
#     predicted_coords = model(sample_image)[0].cpu().detach().numpy().reshape(-1, 2)
#     true_visibility = true_visibility.cpu().detach().numpy().reshape(-1)




#     # --- Un-normalize and convert to RGB ---
#     # Define the inverse normalization transform
#     inv_normalize = transforms.Normalize(
#         mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
#         std=[1/0.229, 1/0.224, 1/0.225]
#     )

#     # Apply inverse normalization
#     sample_image = inv_normalize(sample_image.squeeze(0).cpu())

#     # Convert to numpy and transpose to (H, W, C) for plotting
#     sample_image = sample_image.permute(1,  2, 0).numpy()
#     # --- End of un-normalization ---

#     # Plot image with predictions
#     plt.imshow(sample_image)  # Now plotting the un-normalized image
#     for i, (x, y) in enumerate(true_coords):
#         if true_visibility[i]:
#             plt.scatter(x, y, c="green", s=50)
#             plt.text(x,y, f'{i}')
#     for i, (x, y) in enumerate(predicted_coords):
#         if true_visibility[i]:  # Only plot visible parts
#             plt.scatter(x, y, c="red", s=50)
#             plt.text(x,y, f'{i}')

#     plt.show()

# # Function to generate an interactive panel with navigation through images
# def interactive_image_gallery(visualizing_dataset, model, device, sorting_loss_fn, print_losses, loss_fns, chosen_size=10):
#     """
#     Create an interactive gallery of images to navigate with a slider.
#     """
#     # Choose a random subset of `chosen_size` images from the dataset
#     selected_indices = np.random.choice(len(visualizing_dataset), chosen_size)

#     # Compute loss for each selected image and pair with indices
#     losses_with_indices = []
#     for idx in selected_indices:
#         loss = get_loss_for_one_image(model = model, loss_fn = sorting_loss_fn, dataset_element = visualizing_dataset[idx], device = device)  # Assuming this function takes model, image, and loss functions
#         losses_with_indices.append((idx, loss))

#     # Sort the indices by the computed loss values (in increasing order)
#     sorted_losses = sorted(losses_with_indices, key=lambda x: x[1])  # Sort by the second item (loss value)
#     sorted_indices = [x[0] for x in sorted_losses]  # Extract sorted indices
    
#     # Create an interactive slider for navigating through sorted indices
#     slider = IntSlider(value=0, min=0, max=chosen_size-1, step=1, description='Image Index:')
    
#     def update_image(i):
#         show_sample_image_with_preds(sorted_indices[i], visualizing_dataset, model, device, print_losses, loss_fns)
    
#     # Use `interactive` to link the slider and the image display
#     interactive_plot = interactive(update_image, i=slider)
    
#     # Display the interactive widget
#     display(interactive_plot)


def graph_training_and_validation_losses(training_losses, validation_losses):
    plt.plot(training_losses, label="Training Loss")
    plt.plot(validation_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()


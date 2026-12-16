# bird-explainer-app


This repository is a machine learning project designed for Bird Part Localization. Its goal is to train a computer vision model to look at an image of a bird and predict the exact (x, y) coordinates of specific body parts (like the beak, eye, wing tip) as well as whether those parts are visible or hidden.

Here is a summary of what the project does and how it works:

1. The Core Goal
The system attempts to solve a multi-instance landmark detection problem. It takes a bird image as input and outputs:

Coordinates: A set of (x, y) points corresponding to specific anatomical landmarks (e.g., beak, left wing, tail).
Visibility: A score (0 to 1) indicating if that specific part is visible in the photo or obscured.
2. How It Works (The Pipeline)
A. Data Preparation (data/)
Custom Dataset (BirdPartDataset): The code loads images and their corresponding annotations (stored in text files) into a PyTorch Dataset.
Preprocessing: It crops the image to the bird's bounding box and resizes it to 224x224 pixels.
Augmentation (yolo_prep): An optional feature uses a pre-trained YOLO model to segment the bird from the background. It can then apply effects (like blurring or inverting the background) to the background to help the model focus purely on the bird's features.
B. The Model (model/)
Architecture: It uses a ResNet18 backbone (a standard image classification network) that has been pre-trained on ImageNet.
Custom Head: The final layer of the ResNet is replaced with a custom linear layer that outputs num_parts * 3 values. This means for every bird part, it predicts three numbers: x_coordinate, y_coordinate, and visibility_score.
C. Training (trainer/ & losses/)
The training process is unique because it uses a Combined Loss Function that mixes several different mathematical approaches to ensure accuracy:

MSE Loss: Penalizes the model if the predicted coordinates are far from the actual coordinates.
BCE Loss: Ensures the model correctly identifies if a part is visible or hidden.
Huber Loss: A robust way to measure coordinate error that is less sensitive to outliers than standard MSE.
Sinkhorn Distance (Optimal Transport): This is the most advanced feature. It treats the set of predicted landmarks as a "distribution" and compares it to the ground truth distribution. This helps the model understand the spatial relationship between parts (e.g., "the eye should be above the beak") rather than just treating every part as an independent prediction.
D. Evaluation (tester/ & metrics/)
Point Distance: Calculates the average distance between predicted and actual points.
Visibility Metrics: Calculates Precision, Recall, and F1-score for the visibility classification.
Voronoi IoU: Generates a Voronoi diagram (a map of territory) for both the predicted and actual landmarks to see how well the model captured the overall "shape" of the bird's geometry.
E. Visualization (visualizations/)
Provides interactive Jupyter notebook widgets (interactive_image_gallery) to view the test results.
It plots the Green dots (Ground Truth) and Red dots (Model Predictions) over the bird images so you can visually inspect where the model is succeeding or failing.
Summary of Workflow
Load Data: Images and text-based annotations are loaded.
Forward Pass: The ResNet18 model processes the image.
Loss Calculation: The model's output is compared to the ground truth using the combined loss (MSE + BCE + Sinkhorn).
Backward Pass: Gradients are calculated, and the model weights are updated via the Adam optimizer.
Repeat: This happens for many epochs until the validation loss stops improving (Early Stopping).

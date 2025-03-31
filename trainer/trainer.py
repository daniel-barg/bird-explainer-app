import torch
import torch.optim as optim
from losses import combined_loss
from metrics import validate_batch
from helpers.helpers import EST5EDT
import datetime
import os

class EarlyStopper:
    def __init__(self, patience=2, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def train_and_validate_model(model, inputs, device,\
    num_epochs=10, patience = 3, optimizer = None,\
    save=True, save_prefix = "/content/drive/MyDrive/bird_explainer_data/models/", save_name = None):
    
    data = inputs['dataset_collection']
    early_stopper = EarlyStopper(patience=patience, min_delta=10)
    training_losses = []
    
    val_losses = []
    #for metric_fn 


    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(num_epochs):
        print(f"Epoch {epoch +1} started")
        
        # training
        model.train()
        total_train_loss = 0
        epoch_training_losses = {}
        #counter = 0
        for images, targets, visibility_mask in data.train_loader:
            images, inputs['true_coords'], inputs['true_visibility'] = images.to(device), targets.to(device), visibility_mask.to(device)
            optimizer.zero_grad()
            inputs['pred_coords'], inputs['pred_visibility'] = model(images)  # Get predictions
            # if counter == 0:
            #   print(f"train_true_visibility'{inputs['true_visibility']}")
            #   print(f"train_pred_visibility'{inputs['pred_visibility']}")
            total_loss, epoch_training_losses = combined_loss(inputs)
            #loss = loss_fn(pred_coords, targets, pred_visibility, visibility_mask)  # Compute loss
            total_loss.backward()
            optimizer.step()
            total_train_loss += total_loss.item()

            training_losses.append(epoch_training_losses)
            #for k in training_losses: training_losses[k].append(epoch_training_losses[k])
            #counter += 1
        # avg_train_loss = total_train_loss / len(train_dataloader)
        # training_losses.append(avg_train_loss)

        # validation

        epoch_val_losses = {}
        model.eval()

        total_val_loss = 0
        with torch.no_grad():
          for images, targets, visibility_mask in data.val_loader:
            images, inputs['true_coords'], inputs['true_visibility'] = images.to(device), targets.to(device), visibility_mask.to(device)
            inputs['pred_coords'], inputs['pred_visibility'] = model(images) 
            val_loss, epoch_val_losses = combined_loss(inputs)
            total_val_loss += val_loss.item()

            val_losses.append(epoch_val_losses)

            #print(f"val_true_visibility, {inputs['true_visibility'] }")
            #print(f"val_pred_visibility, {inputs['pred_visibility'] }")
            #epoch_val_metrics = validate_batch(inputs)
            #for k in val_metrics: val_metrics[k].append(epoch_val_metrics[k])

            # for images, targets, visibility_mask in inputs['val_dataloader']:
            #     images, targets, visibility_mask = images.to(device), targets.to(device), visibility_mask.to(device)
            #     pred_coords, pred_visibility = model(images)  # Get predictions
            #     loss = loss_fn(pred_coords, targets, pred_visibility, visibility_mask)  # Compute loss
            #     total_val_loss += loss.item()

        # avg_val_loss = total_val_loss / len(val_dataloader)
        # validation_losses.append(avg_val_loss)
        print(f"Epoch [{epoch + 1}/{num_epochs}]")
        print(f"Total Training Loss: {total_train_loss}")
        print(f"Training Losses: {epoch_training_losses}")#{avg_train_loss:.4f}")
        print(f"Total Validation Loss: {total_val_loss}")
        print(f"Validation Metrics: {epoch_val_losses}")#{avg_val_loss:.4f}")

        # if early_stopper.early_stop(avg_val_loss):
        #     print("Early stopping")
        #     break

    # Save trained model
    if save:
      if not save_name:
        save_name = "bpm"
        save_name += datetime.datetime.now(tz=EST5EDT()).strftime("_%m_%d_%H_%M")
        save_name += f"_tr_{data.train_size}_v_{data.val_size}_te_{data.test_size}"
        save_name += f"_epochs_{num_epochs}"
        for loss_fn in inputs['loss_fns']:
          abbrv = ''.join([s[0] for s in loss_fn.__name__.split("_")])
          save_name += "_"+abbrv
        save_name += ".pth"
      
      torch.save(model.state_dict(), os.path.join(save_prefix, save_name))

    return model, training_losses, val_losses


    # epoch_val_metrics = {}
    #     model.eval()
    #     with torch.no_grad():
    #       for images, targets, visibility_mask in data.val_loader:
    #         images, inputs['true_coords'], inputs['true_visibility'] = images.to(device), targets.to(device), visibility_mask.to(device)
    #         inputs['pred_coords'], inputs['pred_visibility'] = model(images) 
    #         #print(f"val_true_visibility, {inputs['true_visibility'] }")
    #         #print(f"val_pred_visibility, {inputs['pred_visibility'] }")
    #         epoch_val_metrics = validate_batch(inputs)
    #         #for k in val_metrics: val_metrics[k].append(epoch_val_metrics[k])

    #         # for images, targets, visibility_mask in inputs['val_dataloader']:
    #         #     images, targets, visibility_mask = images.to(device), targets.to(device), visibility_mask.to(device)
    #         #     pred_coords, pred_visibility = model(images)  # Get predictions
    #         #     loss = loss_fn(pred_coords, targets, pred_visibility, visibility_mask)  # Compute loss
    #         #     total_val_loss += loss.item()

 




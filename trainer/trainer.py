import torch
import torch.optim as optim
from losses import combined_loss
from metrics import validate_batch

class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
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
    save=True, save_name="bird_part_model.pth"):
    
    data = inputs['dataset_collection']
    early_stopper = EarlyStopper(patience=patience, min_delta=10)
    training_losses = []
    
    val_metrics = {}
    #for metric_fn 


    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(num_epochs):
        print(f"Epoch {epoch +1} started")
        
        # training
        model.train()
        total_train_loss = 0
        epoch_training_losses = {}
        for images, targets, visibility_mask in data.train_loader:
            images, inputs['true_coords'], inputs['true_visibility'] = images.to(device), targets.to(device), visibility_mask.to(device)
            optimizer.zero_grad()
            inputs['pred_coords'], inputs['pred_visibility'] = model(images)  # Get predictions
            total_loss, epoch_training_losses = combined_loss(inputs)
            #loss = loss_fn(pred_coords, targets, pred_visibility, visibility_mask)  # Compute loss
            total_loss.backward()
            optimizer.step()
            total_train_loss += total_loss.item()
            for k in training_losses: training_losses[k].append(epoch_training_losses[k])

        # avg_train_loss = total_train_loss / len(train_dataloader)
        # training_losses.append(avg_train_loss)

        # validation

        epoch_val_metrics = {}
        model.eval()
        with torch.no_grad():
          for images, targets, visibility_mask in data.val_loader:
            images, inputs['true_coords'], inputs['true_visibility'] = images.to(device), targets.to(device), visibility_mask.to(device)
            inputs['pred_coords'], inputs['pred_visibility'] = model(images) 
            epoch_val_metrics = validate_batch(inputs)
            for k in val_metrics: val_metrics[k].append(epoch_val_metrics[k])

            # for images, targets, visibility_mask in inputs['val_dataloader']:
            #     images, targets, visibility_mask = images.to(device), targets.to(device), visibility_mask.to(device)
            #     pred_coords, pred_visibility = model(images)  # Get predictions
            #     loss = loss_fn(pred_coords, targets, pred_visibility, visibility_mask)  # Compute loss
            #     total_val_loss += loss.item()

        # avg_val_loss = total_val_loss / len(val_dataloader)
        # validation_losses.append(avg_val_loss)
        print(f"Epoch [{epoch + 1}/{num_epochs}]")
        print(f"Training Loss: {epoch_training_losses}")#{avg_train_loss:.4f}")
        print(f"Validation Metrics: {epoch_val_metrics}")#{avg_val_loss:.4f}")

        # if early_stopper.early_stop(avg_val_loss):
        #     print("Early stopping")
        #     break


    # Save trained model
    if save:
        torch.save(model.state_dict(), save_name)

    return model, training_losses, val_metrics

 




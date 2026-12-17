import torch
import torch.optim as optim
from losses import combined_loss
from metrics import validate_batch
from helpers.helpers import EST5EDT
import datetime
import os
import json
import copy
import time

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
    num_epochs=10, patience = 2, optimizer = None,\
    save=True, save_prefix = "artifacts/models", save_name = None,\
    initial_best_val_loss=float('inf'), initial_history=None, start_epoch=0,
    initial_optimizer_state=None):
    
    data = inputs['dataset_collection']
    early_stopper = EarlyStopper(patience=patience, min_delta=0.05)
    history = list(initial_history or [])
    train_avg_losses = [row['train_loss'] for row in history]
    val_avg_losses = [row['val_loss'] for row in history]
    #for metric_fn 
    stop_epoch = None


    optimizer = optimizer or optim.Adam(model.parameters(), lr=0.001)
    if initial_optimizer_state is not None:
        optimizer.load_state_dict(initial_optimizer_state)
    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = initial_best_val_loss
    best_optimizer_state = (
        copy.deepcopy(optimizer.state_dict()) if initial_optimizer_state is not None else None
    )

    for epoch in range(start_epoch, start_epoch + num_epochs):
        epoch_started = time.perf_counter()
        print(f"Epoch {epoch +1} started")
        
        # training
        train_started = time.perf_counter()
        model.train()
        total_train_loss = 0
        epoch_train_losses = {}
        for lfn in inputs['loss_fns']: epoch_train_losses[lfn.__name__] = 0
        #counter = 0

        train_batch_size = 0
        for images, targets, visibility_mask in data.train_loader:
            images, inputs['true_coords'], inputs['true_visibility'] = images.to(device), targets.to(device), visibility_mask.to(device)
            optimizer.zero_grad()
            inputs['pred_coords'], inputs['pred_visibility'] = model(images)  # Get predictions
            total_loss, losses = combined_loss(inputs)
            for k in epoch_train_losses: epoch_train_losses[k] += losses[k]
            
            #loss = loss_fn(pred_coords, targets, pred_visibility, visibility_mask)  # Compute loss
            total_loss.backward()
            optimizer.step()
            total_train_loss += total_loss.item()
            

            
            #for k in training_losses: training_losses[k].append(epoch_training_losses[k])
            #counter += 1
        
        for k in epoch_train_losses: epoch_train_losses[k] /= max(1, len(data.train_loader))

        avg_train_loss = total_train_loss / max(1, len(data.train_loader))
        train_duration = time.perf_counter() - train_started
        train_avg_losses.append(avg_train_loss)

        validation_started = time.perf_counter()
        total_val_loss = 0
        epoch_val_losses = {}
        for lfn in inputs['loss_fns']: epoch_val_losses[lfn.__name__] = 0

        model.eval()

        with torch.no_grad():
          for images, targets, visibility_mask in data.val_loader:
              images, inputs['true_coords'], inputs['true_visibility'] = images.to(device), targets.to(device), visibility_mask.to(device)
              inputs['pred_coords'], inputs['pred_visibility'] = model(images)  # Get predictions
              total_loss, losses = combined_loss(inputs)
              for k in epoch_val_losses: epoch_val_losses[k] += losses[k]
            
              total_val_loss += total_loss.item()

        for k in epoch_val_losses: epoch_val_losses[k] /= max(1, len(data.val_loader))

        avg_val_loss = total_val_loss / max(1, len(data.val_loader))
        validation_duration = time.perf_counter() - validation_started
        epoch_duration = time.perf_counter() - epoch_started
        val_avg_losses.append(avg_val_loss)

        print(
            f"Epoch [{epoch + 1}/{start_epoch + num_epochs}] duration: "
            f"train {train_duration:.1f}s · validation {validation_duration:.1f}s "
            f"· total {epoch_duration:.1f}s"
        )
        print(f"Train Loss: {avg_train_loss}")
        print(f"Training Losses: {epoch_train_losses}")#{avg_train_loss:.4f}")
        print(f"Validation Loss: {avg_val_loss}")
        print(f"Validation Metrics: {epoch_val_losses}")#{avg_val_loss:.4f}")

        history.append({
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'train_components': epoch_train_losses,
            'val_components': epoch_val_losses,
        })
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_optimizer_state = copy.deepcopy(optimizer.state_dict())
            early_stopper.early_stop(avg_val_loss)
        elif early_stopper.early_stop(avg_val_loss):
            print(f"Early stopping at epoch {epoch + 1}")
            stop_epoch = f"{epoch + 1}_stopped"
            break

    model.load_state_dict(best_state)

    # Save trained model
    if save:
      if not save_name:
        save_name = "bpm"
        save_name += datetime.datetime.now(tz=EST5EDT()).strftime("_%m_%d_%H_%M")
        save_name += f"_tr_{data.train_size}_v_{data.val_size}_te_{data.test_size}"
        save_name += f"_epochs_{stop_epoch if stop_epoch is not None else num_epochs}"
        for loss_fn in inputs['loss_fns']:
          abbrv = ''.join([s[0] for s in loss_fn.__name__.split("_")])
          save_name += "_"+abbrv
        save_name += ".pth"
      
      os.makedirs(save_prefix, exist_ok=True)
      checkpoint_path = os.path.join(save_prefix, save_name)
      checkpoint = {
          'model_state_dict': model.state_dict(),
          'num_parts': getattr(model, 'num_parts', None),
          'schema_name': getattr(getattr(model, 'schema', None), 'name', None),
          'best_validation_loss': best_val_loss,
          'history': history,
      }
      if best_optimizer_state is not None:
          checkpoint['optimizer_state_dict'] = best_optimizer_state
      torch.save(checkpoint, checkpoint_path)
      with open(os.path.join(save_prefix, save_name.removesuffix('.pth') + '.json'), 'w') as f:
          json.dump({'best_validation_loss': best_val_loss, 'history': history}, f, indent=2)

    return model, train_avg_losses, val_avg_losses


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

 




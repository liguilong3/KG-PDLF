import torch
import torch.nn as nn
import numpy as np
import csv
import os

def train(model, train_dataloader, city_config):
    model.train()
    loss_fn = nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=city_config['learning_rate'], weight_decay=city_config['weight_decay'])
    train_loss = []
    for batch_idx, train_batch in enumerate(train_dataloader):
        q, k, v, train_label = [i.cuda() for i in train_batch]
        output = model(src=[q, k, v], src_mask=None).squeeze(1)
        loss = loss_fn(output, train_label)
        opt.zero_grad()
        loss.backward()
        opt.step()
        train_loss.append(loss.item())

def test(model, test_dataloader, epoch, city_config, miss_det_index, end_time_slot, start_time_slot, det_idx_dict_re=None):
    """
    Test the model
    
    Args:
        model: Model to test
        test_dataloader: Test data loader
        epoch: Current epoch
        city_config: City configuration dictionary
        miss_det_index: Missing detector indices
        end_time_slot: End time slot
        start_time_slot: Start time slot
        det_idx_dict_re: Optional dictionary mapping detector index to ID (for recording metadata)
    """
    model.eval()
    loss_fn = nn.MSELoss()
    test_loss = []
    test_bias_mean_list = []
    mse_with_symbol_total = np.array([], dtype=float)

    # Ensure output directory exists
    output_dir = city_config['test_results']
    os.makedirs(output_dir, exist_ok=True)
    
    # Lists to store detailed predictions (time_step, miss_det_id, estimated_vector)
    all_time_steps = []
    all_miss_det_ids = []
    all_estimated_vectors = []
    
    for batch_idx, test_batch in enumerate(test_dataloader):
        # Check if batch contains metadata (length > 4)
        has_metadata = len(test_batch) > 4
        
        if has_metadata:
            q, k, v, test_label, time_indices, target_indices = test_batch
            q, k, v, test_label = q.cuda(), k.cuda(), v.cuda(), test_label.cuda()
            # Convert tensor indices to numpy arrays
            if isinstance(time_indices, torch.Tensor):
                time_indices = time_indices.cpu().numpy()
            else:
                time_indices = np.array(time_indices)
            if isinstance(target_indices, torch.Tensor):
                target_indices = target_indices.cpu().numpy()
            else:
                target_indices = np.array(target_indices)
        else:
            q, k, v, test_label = [i.cuda() for i in test_batch]
            time_indices = None
            target_indices = None
        
        test_output = model(src=[q, k, v], src_mask=None).squeeze(1)
        loss = loss_fn(test_output, test_label)
        test_loss.append(loss.item())
        # Per-sample mean squared error over output dims (same reduction family as MSELoss on (B,D)).
        # Do NOT use mean(pred - label): signed errors cancel and do not match train/test MSELoss.
        per_sample_mse = ((test_output - test_label) ** 2).mean(dim=1).detach().cpu().numpy()
        mse_with_symbol_total = np.concatenate((mse_with_symbol_total, per_sample_mse))
        bias_mean = torch.sqrt(((test_output - test_label) ** 2).mean(dim=1)).mean().detach().item()
        test_bias_mean_list.append(bias_mean)
        
        # Record detailed predictions if metadata is available
        if has_metadata and det_idx_dict_re is not None:
            batch_size = test_output.shape[0]
            estimated_vectors = test_output.detach().cpu().numpy()  # Shape: (batch_size, num_time_slots)
            
            for i in range(batch_size):
                time_step = int(time_indices[i])
                target_idx = int(target_indices[i])
                miss_det_id = det_idx_dict_re[target_idx]
                estimated_vector = estimated_vectors[i]  # Shape: (num_time_slots,)
                
                all_time_steps.append(time_step)
                all_miss_det_ids.append(miss_det_id)
                all_estimated_vectors.append(estimated_vector)
    
    # Align with miss_det_flow_values in main: shape (1, num_filtered_timesteps, n_miss).
    # Do not reshape by slot_width — that splits time into (day, hour_slot) and breaks
    # alignment when num_timesteps != k * slot_width for every k (e.g. London 5min).
    n_miss = len(miss_det_index)
    total = mse_with_symbol_total.size
    if total == 0:
        pass
    elif total % n_miss != 0:
        raise ValueError(
            f"Cannot reshape test MSE: total={total} not divisible by n_miss={n_miss}"
        )
    else:
        t_filtered = total // n_miss
        mse_with_symbol_total = mse_with_symbol_total.reshape(1, t_filtered, n_miss)
    np.save(f"{output_dir}/epoch_{epoch}.npz", mse_with_symbol_total)
    
    # Return detailed predictions if available (will be saved after all epochs)
    if len(all_time_steps) > 0:
        all_time_steps = np.array(all_time_steps, dtype=np.int32)
        # object dtype supports string detector IDs (e.g. London) and int IDs (Paris/Torino)
        all_miss_det_ids = np.asarray(all_miss_det_ids, dtype=object)
        all_estimated_vectors = np.array(all_estimated_vectors)  # Shape: (num_samples, num_time_slots)
        
        # Add epoch information to each sample
        epochs_array = np.full(len(all_time_steps), epoch, dtype=np.int32)
        
        return {
            'epochs': epochs_array,
            'time_steps': all_time_steps,
            'miss_det_ids': all_miss_det_ids,
            'estimated_vectors': all_estimated_vectors
        }
    else:
        return None

def log_loss(model, train_dataloader, test_dataloader, epoch, log_file):
    model.eval()
    loss_fn = nn.MSELoss()
    train_loss = []
    test_loss = []

    # Calculate training loss
    with torch.no_grad():
        for batch_idx, train_batch in enumerate(train_dataloader):
            q, k, v, train_label = [i.cuda() for i in train_batch]
            train_output = model(src=[q, k, v], src_mask=None).squeeze(1)
            loss = loss_fn(train_output, train_label)
            train_loss.append(loss.item())
    train_loss_avg = np.asarray(train_loss).mean()

    # Calculate test loss
    with torch.no_grad():
        for batch_idx, test_batch in enumerate(test_dataloader):
            # Handle batches with or without metadata (metadata adds 2 extra elements)
            if len(test_batch) > 4:
                q, k, v, test_label = [i.cuda() for i in test_batch[:4]]
            else:
                q, k, v, test_label = [i.cuda() for i in test_batch]
            test_output = model(src=[q, k, v], src_mask=None).squeeze(1)
            loss = loss_fn(test_output, test_label)
            test_loss.append(loss.item())
    test_loss_avg = np.asarray(test_loss).mean()

    # Print epoch results
    if epoch == 0:
        print(f"Epoch {epoch} (before training) - Train Loss: {train_loss_avg:.6f}, Test Loss: {test_loss_avg:.6f}")
    else:
        print(f"Epoch {epoch} - Train Loss: {train_loss_avg:.6f}, Test Loss: {test_loss_avg:.6f}")

    # Save to log file
    with open(log_file, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([f'{epoch}', train_loss_avg, test_loss_avg]) 
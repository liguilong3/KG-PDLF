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

def test(model, test_dataloader, epoch, city_config, miss_det_index, end_time_slot, start_time_slot):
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
    """
    model.eval()
    loss_fn = nn.MSELoss()
    test_loss = []
    test_bias_mean_list = []
    mse_with_symbol_total = np.array([], dtype=float)

    # Ensure output directory exists
    output_dir = city_config['test_results']
    os.makedirs(output_dir, exist_ok=True)
    
    for batch_idx, test_batch in enumerate(test_dataloader):
        q, k, v, test_label = [i.cuda() for i in test_batch]
        test_output = model(src=[q, k, v], src_mask=None).squeeze(1)
        loss = loss_fn(test_output, test_label)
        test_loss.append(loss.item())
        mse_with_symbol = torch.mean(test_output.squeeze(1) - test_label, dim=1).detach().cpu().numpy()
        mse_with_symbol_total = np.concatenate((mse_with_symbol_total, mse_with_symbol))
        bias_mean = abs(torch.mean(test_output.squeeze(1) - test_label, dim=1)).mean().detach().item()
        test_bias_mean_list.append(bias_mean)
    
    # Save mse_with_symbol_total
    mse_with_symbol_total = mse_with_symbol_total.reshape(-1, (end_time_slot - start_time_slot) + 1, len(miss_det_index))   
    np.save(f"{output_dir}/epoch_{epoch}.npz", mse_with_symbol_total)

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
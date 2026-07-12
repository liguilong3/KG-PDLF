import numpy as np

def calculate_mape(city_config, num_epochs):
    """
    Calculate Mean Absolute Percentage Error (MAPE) for training epochs
    
    Args:
        city_config: City configuration dictionary
        num_epochs: Number of epochs
    """
    miss_det_flow_values = np.load(city_config['miss_det_flow_values'] + '.npy')
    
    print("\n=== MAPE Results ===")
    
    # Calculate MAPE for training epochs (1 to num_epochs)
    for i in range(1, num_epochs + 1):
        try:
            miss_det_flow_bias = np.load(f"{city_config['test_results']}/epoch_{i}.npz.npy")    
            
            if miss_det_flow_bias.shape == miss_det_flow_values.shape:
                # miss_det_flow_bias: per-sample MSE in normalized diff-space (see training_utils.test).
                # miss_det_flow_values: normalized scalar flow at missing detectors — not the same quantity
                # as vector label error. Use sqrt(MSE) vs |flow| as a rough scale-free proxy (not strict MAPE).
                err = np.sqrt(np.maximum(miss_det_flow_bias, 0.0))
                denom = np.abs(miss_det_flow_values) + 1e-6
                mean_ratio = np.mean(err / denom)
                print(f'After epoch {i} MAPE (proxy, sqrt(MSE)/|flow|): {mean_ratio:.6f}')
            else:
                print(f'After epoch {i} MAPE: Shape mismatch! Expected {miss_det_flow_values.shape}, got {miss_det_flow_bias.shape}')
        except FileNotFoundError:
            print(f'After epoch {i} MAPE: No data found')

def calculate_rmse(city_config, num_epochs):
    """
    Calculate Root Mean Square Error (RMSE) for training epochs
    
    Args:
        city_config: City configuration dictionary
        num_epochs: Number of epochs
    """
    print("\n=== RMSE Results ===")
    
    # Load reference values for shape checking
    miss_det_flow_values = np.load(city_config['miss_det_flow_values'] + '.npy')
    
    # Calculate RMSE for training epochs (1 to num_epochs)
    for i in range(1, num_epochs + 1):
        try:
            miss_det_flow_bias = np.load(f"{city_config['test_results']}/epoch_{i}.npz.npy")    
            
            if miss_det_flow_bias.shape == miss_det_flow_values.shape:
                # miss_det_flow_bias is MSE in normalized units; global RMSE of vector components:
                # sqrt(mean_s mean_d e_{sd}^2) = sqrt(mean(per_sample_mse)).
                rmse = np.sqrt(np.mean(miss_det_flow_bias)) * city_config['normalization_factor']
                print(f'After epoch {i} RMSE (diff-vector, physical scale): {rmse:.6f}')
            else:
                print(f'After epoch {i} RMSE: Shape mismatch! Expected {miss_det_flow_values.shape}, got {miss_det_flow_bias.shape}')
        except FileNotFoundError:
            print(f'After epoch {i} RMSE: No data found')

def calculate_mae(city_config, num_epochs):
    """
    Calculate Mean Absolute Error (MAE) for training epochs
    
    Args:
        city_config: City configuration dictionary
        num_epochs: Number of epochs
    """
    print("\n=== MAE Results ===")
    
    # Load reference values for shape checking
    miss_det_flow_values = np.load(city_config['miss_det_flow_values'] + '.npy')
    
    # Calculate MAE for training epochs (1 to num_epochs)
    for i in range(1, num_epochs + 1):
        try:
            miss_det_flow_bias = np.load(f"{city_config['test_results']}/epoch_{i}.npz.npy")    
            
            if miss_det_flow_bias.shape == miss_det_flow_values.shape:
                # Jensen: mean(sqrt(MSE)) <= sqrt(mean(MSE)); use RMS of per-sample RM as a readable scalar.
                mae = np.mean(np.sqrt(np.maximum(miss_det_flow_bias, 0.0))) * city_config['normalization_factor']
                print(f'After epoch {i} MAE (mean RMS per sample, physical scale): {mae:.6f}')
            else:
                print(f'After epoch {i} MAE: Shape mismatch! Expected {miss_det_flow_values.shape}, got {miss_det_flow_bias.shape}')
        except FileNotFoundError:
            print(f'After epoch {i} MAE: No data found')
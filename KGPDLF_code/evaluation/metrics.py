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
                abs_miss_det_flow_bias = np.abs(miss_det_flow_bias)
                ratio = abs_miss_det_flow_bias / miss_det_flow_values
                mean_ratio = np.mean(ratio)
                print(f'After epoch {i} MAPE: {mean_ratio:.6f}')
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
                rmse = np.sqrt(np.mean(np.square(city_config['normalization_factor']*miss_det_flow_bias))) 
                print(f'After epoch {i} RMSE: {rmse:.6f}')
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
                mae = np.mean(np.abs(city_config['normalization_factor'] * miss_det_flow_bias)) 
                print(f'After epoch {i} MAE: {mae:.6f}')
            else:
                print(f'After epoch {i} MAE: Shape mismatch! Expected {miss_det_flow_values.shape}, got {miss_det_flow_bias.shape}')
        except FileNotFoundError:
            print(f'After epoch {i} MAE: No data found')
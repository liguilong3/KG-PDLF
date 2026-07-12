def get_city_config(city):
    """
    Get city-specific configuration parameters
    
    Args:
        city (str): City name ('Paris' or 'Torino')
    
    Returns:
        dict: Configuration parameters for the specified city
    """
    configs = {
        'Paris': {
            # data&model path
            'volume_data_path': "./data/Paris/flow_data/paris_flow_0801_0831.pt",
            'det_entity_path': "./data/Paris/detid_entity.csv",
            'vocab_e_path': './ConvE/.data/Paris/vocab_e1',
            'vocab_rel_path': './ConvE/.data/Paris/vocab_rel',
            'convE_config_path': './ConvE/config_paris.ini',
            'model_path': "./ConvE/saved_models/Paris_conve_0.0_0.1_80.pth",
            
            # training parameters
            'miss_rate': 0.1,
            'random_seed': 51,
            'num_epochs': 20,
            'train_batchsize': 128, # 200
            'test_batchsize': 10, 
            'learning_rate': 0.0006, # 0.001
            'weight_decay': 0.0000001,
            'ob_len_ratio': 0.98,  # used in make_samples function
            
            # data processing parameters
            'time_interval_type': 'hourly',
            'time_slots': (7, 20),
            'normalization_factor': 750,
            
            # model architecture parameters
            'multi_head_h': 8,
            'multi_head_v_dim': 32,
            'encoder_dropout': 0.2,
            'multi_dim': 98,
            'qk_dim': 24,
            'multihead_dropout': 0.15,
            'num_encoder_layers': 1,
            
            # log and output parameters
            'has_train_test_log': True,
            'record_dir': './record',
            'test_results': './test_results',
            'loss_log': './record/train_test_log.csv',
            'miss_detector_ids': './record/miss_detector_ids.csv',
            'miss_detector_idx': './record/miss_detector_idx.csv',
            'miss_det_flow_values': './record/miss_det_flow_values.npz',
            'det_rep_matrix_path': './record/det_rep_matrix.pt'
        },
        'Torino': {
            # data&model path
            'volume_data_path': "./data/Torino/flow_data/torino_flow_0926_1016.pt",
            'det_entity_path': "./data/Torino/detid_entity.csv",
            'vocab_e_path': './ConvE/.data/Torino/vocab_e1',
            'vocab_rel_path': './ConvE/.data/Torino/vocab_rel',
            'convE_config_path': './ConvE/config_torino.ini',
            'model_path': "./ConvE/pre_trained_models/Torino_conve_0.2_0.2_80.pth",
            
            # training parameters
            'miss_rate': 0.2,
            'random_seed': 101,
            'num_epochs': 15,
            'train_batchsize': 1200,
            'test_batchsize': 1200,
            'learning_rate': 0.006,
            'weight_decay': 0.0000001,
            'ob_len_ratio': 0.98,  
            
            # data processing parameters
            'time_interval_type': '5min',
            'time_slots': (7, 19),
            'normalization_factor': 600,
            
            # model architecture parameters
            'multi_head_h': 6,
            'multi_head_v_dim': 24,
            'encoder_dropout': 0.02,
            'multi_dim': 98,
            'qk_dim': 24,
            'multihead_dropout': 0.15,
            'num_encoder_layers': 1,
            
            # log and output parameters
            'has_train_test_log': True,
            'record_dir': './record',
            'test_results': './test_results',
            'loss_log': './record/train_test_log.csv',
            'miss_detector_ids': './record/miss_detector_ids.csv',
            'miss_detector_idx': './record/miss_detector_idx.csv',
            'miss_det_flow_values': './record/miss_det_flow_values.npz',
            'det_rep_matrix_path': './record/det_rep_matrix.pt'
        }
    }
    
    return configs.get(city, configs['Paris']) 
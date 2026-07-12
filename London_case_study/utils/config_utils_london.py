def get_london_city_config():
    """
    London-only configuration.

    Model/training hyperparameters are aligned with Torino in config_utils.py;
    data paths and data-processing keys are London-specific.
    """
    return {
        # Fraction of detectors held out as missing/test targets.
        'miss_rate': 0.2,
        # Numpy RNG seed for shuffling detector indices before split.
        'random_seed': 1,

        # Data paths (London).
        'volume_data_path': "./data/London/flow_data/traffic_flow_88det.pt",
        'det_entity_path': "./data/London/flow_data/detectors_london_study_matched.csv",

        # Training parameters.
        'num_epochs': 30,
        'train_batchsize': 1200,
        'test_batchsize': 1200,
        'learning_rate': 0.0008,
        'weight_decay': 0.01,
        'ob_len_ratio': 0.98,

        # Data processing parameters.
        'time_interval_type': '5min',
        'time_slots': (0, 23),
        'normalization_factor': 1000,

        # Model architecture parameters.
        'multi_head_h': 6,
        'multi_head_v_dim': 24,
        'encoder_dropout': 0.02,
        'multi_dim': 96,
        'qk_dim': 24,
        'multihead_dropout': 0.15,
        'num_encoder_layers': 1,

        # Log and output parameters.
        'has_train_test_log': True,
        'record_dir': './record_london',
        'test_results': './test_results_london',
        'loss_log': './record_london/train_test_log.csv',
        'miss_detector_ids': './record_london/miss_detector_ids.csv',
        'miss_detector_idx': './record_london/miss_detector_idx.csv',
        'miss_det_flow_values': './record_london/miss_det_flow_values.npz',
        'det_rep_matrix_path': './record_london/det_rep_matrix.pt',
    }
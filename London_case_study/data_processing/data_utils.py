import torch
import numpy as np
import math

def split_det_train_test(miss_rate=None, det_idx_dict=None, city_config=None):
    """
    Split detectors into training and missing sets based on miss rate
    
    Args:
        miss_rate: Percentage of detectors to be considered as missing
        det_idx_dict: Dictionary mapping detector IDs to indices
        city_config: City configuration dictionary
        
    Returns:
        tuple: (train_det_index, miss_det_index)
    """
    if miss_rate is None:
        miss_rate = city_config['miss_rate']
    total_index = np.arange(len(det_idx_dict))
    np.random.seed(city_config['random_seed'])
    split_index = int(len(total_index) * miss_rate)
    np.random.shuffle(total_index)
    miss_det_index = total_index[:split_index]
    train_det_index = total_index[split_index:]

    # miss_det_index = [12,11,10,40,5,6,9,8,15,16,17,20,18,19,7,14,13,42,59,22,23,24,58,21,53,4,50]
    # train_det_index = np.array([i for i in range(len(det_idx_dict)) if (i not in miss_det_index)]) 
    return train_det_index, miss_det_index

def make_det_rep_matrix(convE_model, kg_emb_dim, det_idx_dict, e_vocab_from_convE):
    """
    Creates a detector representation matrix using the ConvE model's embeddings.

    Args:
        convE_model (ConvE): The ConvE model containing the embeddings.
        kg_emb_dim (int): The dimension of the knowledge graph embeddings.
        det_idx_dict (dict): A dictionary mapping detector IDs to their indices.
        e_vocab_from_convE: Vocabulary mapping from ConvE model

    Returns:
        torch.Tensor: A tensor containing the detector representations.
    """
    detOnroad_emb_matrix = torch.nn.Embedding(len(det_idx_dict), kg_emb_dim)
    # load learned road representation
    weights = detOnroad_emb_matrix.weight
    new_weights = weights.clone()
    KG_embedding_e = convE_model.emb_e.weight.detach()
    for det in list(det_idx_dict.keys()):
        new_row_values = KG_embedding_e[e_vocab_from_convE[str(det)]]
        new_weights[det_idx_dict[det]] = new_row_values
    return new_weights.detach()

def get_det_rep(det_rep_matrix, det_idx):
    """
    Get detector representation from matrix
    
    Args:
        det_rep_matrix: Matrix containing detector representations
        det_idx: Detector index
        
    Returns:
        torch.Tensor: Detector representation
    """
    det_rep = det_rep_matrix[det_idx]
    return det_rep

def make_volume_diff_matrix(data_slice, column_idx): 
    """
    Create volume difference matrix of detectors (pairwise difference)
    
    Args:
        data_slice: Data slice
        column_idx: Column indices (observed detectors)
        
    Returns:
        torch.Tensor: Volume difference matrix
    """
    diff_matrix = data_slice.unsqueeze(1) - data_slice.unsqueeze(0)
    diff_matrix = diff_matrix.index_select(1, torch.LongTensor(column_idx))
    
    return diff_matrix

def produce_idx_by_timeslot(data_rows_num, f_ts, t_ts, city_config): 
    """
    This function requires the first day of volume data to be Monday,00:00, so that the distinction between weekdays and weekends is correct.
    Output indices of data corresponding to the corresponding time slot, and can also return an array of slot numbers, as the time slot marker of the selected volume data
    
    Args:
        data_rows_num: Number of data rows
        f_ts: From time slot
        t_ts: To time slot
        city_config: City configuration dictionary
        
    Returns:
        numpy.ndarray: Selected indices
    """
    sel_idx = []
    for idx in range(data_rows_num):
        if city_config['time_interval_type'] == 'hourly':  # Paris - hourly data
            slot = idx % (24)
            day = idx // (24) # data start from monday 00:00
        else:  # Torino - 5min data
            idx_ = math.ceil(idx/12)
            slot = idx_ % (24)
            day = idx_ // (24) # data start from monday 00:00
            
        week = day % 7
        if week < 5:
            time_feat_idx = slot
        else:
            time_feat_idx = slot + 24 #weekend mode
        if f_ts <= time_feat_idx <= t_ts:
            sel_idx.append(idx)
    return np.array(sel_idx)

def make_samples(in_Dataset, train_idxs, test_idxs, city_config, det_rep_matrix, data_idx_consider_timeslot=None):
    """
    Create training and testing samples
    
    Args:
        in_Dataset: Volume difference Dataset
        train_idxs: Training indices(observed)
        test_idxs: Testing indices(unobserved)
        city_config: City configuration dictionary
        det_rep_matrix: Detector representation matrix(KG embedding)
        data_idx_consider_timeslot: Optional array of original time step indices
        
    Returns:
        tuple: (train_data, test_data)
        test_data includes metadata [q, k, v, label, time_indices, target_indices] if data_idx_consider_timeslot is provided
    """
    ob_len = int(len(train_idxs) * city_config['ob_len_ratio'])
    train_for_q_acc = []
    train_for_k_acc = []
    train_for_v_acc = []
    train_label_acc = []

    test_for_q_acc = []
    test_for_k_acc = []
    test_for_v_acc = []
    test_label_acc = []
    test_time_indices = []
    test_target_indices = []
    
    i=0
    for data_slice in in_Dataset:
        i+=1
        print(f"Data processing: {i}/{len(in_Dataset)}")
        
        # Get original time step index if available
        if data_idx_consider_timeslot is not None:
            original_time_idx = data_idx_consider_timeslot[i-1]  # i-1 because i starts from 1
        else:
            original_time_idx = None
            
        for train_target_idx in train_idxs: # target is the det to be estimated
            ob_dets_idx = np.random.choice(train_idxs[train_idxs != train_target_idx], ob_len, replace=False)
            flow_diff = data_slice[ob_dets_idx]
            flow_diff[:,np.where(train_idxs == train_target_idx)[0][0]]=0 # mask the corresponding column of target_dec with 0
            ob_rep = get_det_rep(det_rep_matrix,ob_dets_idx).cpu()
            target_rep = get_det_rep(det_rep_matrix,train_target_idx).cpu()
            target_rep = target_rep.unsqueeze(0)
            train_target_label = data_slice[train_target_idx]
            
            train_for_q_acc.append(target_rep) # [target_det num, kg_dim]
            train_for_k_acc.append(ob_rep) # [sel_ob_det num, kg_dim]
            train_for_v_acc.append(flow_diff) #[sel_ob_det num, all_ob_det_dim]
            train_label_acc.append(train_target_label) #[all_ob_det_dim]
                
        for test_target_idx in test_idxs:
            ob_dets_idx = np.random.choice(train_idxs, ob_len, replace=False)
            flow_diff = data_slice[ob_dets_idx]
            ob_rep = get_det_rep(det_rep_matrix,ob_dets_idx).cpu()
            test_target_rep = get_det_rep(det_rep_matrix,test_target_idx).cpu()
            test_target_rep = test_target_rep.unsqueeze(0)
            test_target_label = data_slice[test_target_idx]
            
            test_for_q_acc.append(test_target_rep) # [target_det num, kg_dim]
            test_for_k_acc.append(ob_rep) # [sel_ob_det num, kg_dim]
            test_for_v_acc.append(flow_diff) #[sel_ob_det num, all_ob_det_dim]
            test_label_acc.append(test_target_label) #[all_ob_det_dim]
            
            # Save metadata for test samples
            if original_time_idx is not None:
                test_time_indices.append(original_time_idx)
                test_target_indices.append(test_target_idx)
            
    train_data = [train_for_q_acc,train_for_k_acc,train_for_v_acc,train_label_acc]
    
    # Include metadata in test_data if available
    if data_idx_consider_timeslot is not None and len(test_time_indices) > 0:
        test_data = [test_for_q_acc,test_for_k_acc,test_for_v_acc,test_label_acc,test_time_indices,test_target_indices]
    else:
        test_data = [test_for_q_acc,test_for_k_acc,test_for_v_acc,test_label_acc]
    
    return train_data, test_data

def convert_type(value):
    """
    Convert string value to appropriate type
    
    Args:
        value: String value
        
    Returns:
        int, float, or str: Converted value
    """
    if value.isdigit():
        return int(value)
    elif '.' in value:
        return float(value)
    else:
        return value
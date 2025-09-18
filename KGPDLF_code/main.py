import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pickle
import configparser
import pandas as pd
import numpy as np
import argparse
import os
import csv

from models import (
    MultiHeadedAttention, Generator, 
    EncoderLayer, Encoder, Model, ConvE
)
from data_processing import (
    Volume_diff_Dataset, Train_Test_Dataset,
    split_det_train_test, make_det_rep_matrix,
    produce_idx_by_timeslot,
    make_samples, convert_type
)
from evaluation import calculate_mape, calculate_rmse, calculate_mae
from utils import train, test, log_loss, get_city_config

print(f"Current work directory {os.getcwd()}")

def run_model(city='paris'):
    """
    Main function to run the traffic flow prediction model for specified city
    
    Args:
        city (str): City name ('paris' or 'Torino')
    """
    global city_config, det_idx_dict, det_idx_dict_re, e_vocab_from_convE, rel_vocab_from_convE
    global det_rep_matrix, train_det_index, miss_det_index, start_time_slot, end_time_slot, num_epochs
    
    # Get city-specific configuration
    city_config = get_city_config(city)
    print(f"Running model for city: {city.upper()}")
    print(f"Configuration: {city_config}")
    
    # Ensure log and output directories exist
    os.makedirs(city_config['record_dir'], exist_ok=True)
    os.makedirs(city_config['test_results'], exist_ok=True)
    
    # Data loading
    volume_data_no_norm = torch.load(city_config['volume_data_path'])
    volume_data = torch.round(volume_data_no_norm / city_config['normalization_factor'], decimals=3)
    det_entity = pd.read_csv(city_config['det_entity_path'])
    unique_detid_list = det_entity['entity:ID'].to_list()
    unique_detid_list.sort()
    det_idx_dict = {id:idx for idx,id in enumerate(unique_detid_list)} # detector id: detector index
    det_idx_dict_re = {idx:id for idx,id in enumerate(unique_detid_list)} # detector index: detector id
    
    # ConvE model loading
    with open(city_config['vocab_e_path'], 'rb') as vocab_file:
        e_vocab_from_convE = pickle.load(vocab_file)[0]
    with open(city_config['vocab_rel_path'], 'rb') as vocab_file:
        rel_vocab_from_convE = pickle.load(vocab_file)[0]
    
    convE_config = configparser.ConfigParser()
    convE_config.read(city_config['convE_config_path'])
    convE_args = argparse.Namespace()
    for key, value in convE_config['ARGS'].items():
        setattr(convE_args, key, convert_type(value))
    kg_embedding_dim = int(convE_config['ARGS']['embedding_dim'])
    convE_model = ConvE(convE_args,len(e_vocab_from_convE),len(rel_vocab_from_convE))
    convE_model.load_state_dict(torch.load(city_config['model_path'])) # load the pre-trained ConvE model
    
    # Data processing
    det_rep_matrix = make_det_rep_matrix(convE_model, kg_embedding_dim, det_idx_dict, e_vocab_from_convE).cuda()
    torch.save(det_rep_matrix, city_config['det_rep_matrix_path'])
    
    # Miss rate setting
    train_det_index, miss_det_index = split_det_train_test(city_config['miss_rate'], det_idx_dict, city_config) # split the det into train and test
    train_det_index.sort()
    miss_det_index.sort()
    
    # Save miss detector indices to CSV file 
    miss_det_ids = [det_idx_dict_re[i] for i in miss_det_index]
    np.savetxt(city_config['miss_detector_ids'], miss_det_ids, delimiter=',', fmt='%d')
    np.savetxt(city_config['miss_detector_idx'], miss_det_index, delimiter=',', fmt='%d')
    
    # Time interval setting
    start_time_slot, end_time_slot = city_config['time_slots']
    data_idx_consider_timeslot = produce_idx_by_timeslot(volume_data.shape[0], start_time_slot, end_time_slot, city_config)

    # Training data process
    volume_data_consider_timeslot = volume_data[data_idx_consider_timeslot]
    volume_diff_Dataset = Volume_diff_Dataset(volume_data_consider_timeslot, train_det_index) 
    train_data, test_data = make_samples(volume_diff_Dataset, train_det_index, test_idxs=miss_det_index, 
    city_config=city_config, 
    det_rep_matrix=det_rep_matrix)
    train_Dataset = Train_Test_Dataset(train_data)
    test_Dataset = Train_Test_Dataset(test_data) 
    
    # model's parameters
    multi_dim = city_config['multi_dim']
    multi_att = MultiHeadedAttention(
        city_config['multi_head_h'], 
        kg_embedding_dim, 
        city_config['qk_dim'], 
        len(train_det_index), 
        city_config['multi_head_v_dim'], 
        multi_dim, 
        dropout=city_config['multihead_dropout']
    )
    
    model = Model(
        Encoder(
            EncoderLayer(kg_embedding_dim, multi_att, None, dropout=city_config['encoder_dropout']), 
            city_config['num_encoder_layers']
        ),
        Generator(multi_dim, len(train_det_index))
    ).cuda()

    miss_dec_flow_value = volume_data_consider_timeslot[:,miss_det_index].reshape(-1,(end_time_slot-start_time_slot)+1,len(miss_det_index))
    np.save(city_config['miss_det_flow_values'], miss_dec_flow_value.numpy())
    
    # Training parameters
    num_epochs = city_config['num_epochs']
    train_batchsize = city_config['train_batchsize']
    test_batchsize = city_config['test_batchsize']
    train_dataloader = DataLoader(train_Dataset, batch_size=train_batchsize, shuffle=True)
    test_dataloader = DataLoader(test_Dataset, batch_size=test_batchsize, shuffle=False)
    
    # Setup train_test_log file and record the loss before training
    if city_config['has_train_test_log']:
        train_test_log_file = city_config['loss_log']
        with open(train_test_log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Epoch', 'Train_Loss','Test_Loss'])
        log_loss(model, train_dataloader, test_dataloader, 0, train_test_log_file)
    
    # Training loop
    for epoch in range(1,num_epochs+1):
        train(model, train_dataloader, city_config)
        test(model, test_dataloader, epoch, city_config, miss_det_index, end_time_slot, start_time_slot)
        if city_config['has_train_test_log']:
            log_loss(model, train_dataloader, test_dataloader, epoch, train_test_log_file)
    
    # Calculate and display metrics
    print("\n=== EVALUATION METRICS ===")
    calculate_mape(city_config, num_epochs)
    calculate_rmse(city_config, num_epochs)
    calculate_mae(city_config, num_epochs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Determine the city to run the model.')
    parser.add_argument(
        '--city', '--dataset', dest='city', type=str, default='Paris',
        help="City name to run the model for (e.g., 'Paris', 'Torino'). Default is 'Paris'."
    )
    args = parser.parse_args()
    run_model(city=args.city)

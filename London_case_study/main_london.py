import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import os
import csv

from models import (
    MultiHeadedAttention, Generator,
    EncoderLayer, Encoder, Model
)
from data_processing import (
    Volume_diff_Dataset, Train_Test_Dataset,
    split_det_train_test,
    produce_idx_by_timeslot,
    make_samples,
)
from evaluation import calculate_mape, calculate_rmse, calculate_mae
from utils import train, test, log_loss
from utils.config_utils_london import get_london_city_config

print(f"Current work directory {os.getcwd()}")

# ==============================================================================
# USER_TUNABLE — road embedding file (row i = CSV row i = .pt column i; no reorder)
# ==============================================================================
LONDON_ROAD_EMB_PATH = "./data/London/embedding/det_rep_matrix.npy"
# ==============================================================================
# Train/test detector split uses city_config['miss_rate'] and
# city_config['random_seed'] from get_london_city_config() — edit there.
# ==============================================================================


def run_model():
    """
    London-only entry: same pipeline as main.py with London paths and `detid` CSV.
    """
    global city_config, det_idx_dict, det_idx_dict_re
    global det_rep_matrix, train_det_index, miss_det_index, start_time_slot, end_time_slot, num_epochs

    city_config = get_london_city_config()
    print("Running model for city: LONDON")

    road_emb_path = LONDON_ROAD_EMB_PATH

    os.makedirs(city_config['record_dir'], exist_ok=True)
    os.makedirs(city_config['test_results'], exist_ok=True)

    volume_data_no_norm = torch.load(city_config['volume_data_path'])
    volume_data = torch.round(volume_data_no_norm / city_config['normalization_factor'], decimals=3)

    # London: CSV row order = .pt column order = embedding row order (do not sort).
    det_entity = pd.read_csv(city_config['det_entity_path'])
    unique_detid_list = det_entity['detid'].tolist()

    det_idx_dict = {id: idx for idx, id in enumerate(unique_detid_list)}
    det_idx_dict_re = {idx: id for idx, id in enumerate(unique_detid_list)}

    if not os.path.exists(road_emb_path):
        raise FileNotFoundError(f"未找到预训练的 Embedding 文件: {road_emb_path}")

    print(f"[INFO] Directly loading road embeddings from: {road_emb_path}")
    road_rep_matrix_np = np.load(road_emb_path)
    det_rep_matrix = torch.from_numpy(road_rep_matrix_np).float().cuda()

    kg_embedding_dim = det_rep_matrix.shape[1]
    print(f"[INFO] Embedding loaded. Shape: {det_rep_matrix.shape}, Dimension: {kg_embedding_dim}")

    torch.save(det_rep_matrix, city_config['det_rep_matrix_path'])

    train_det_index, miss_det_index = split_det_train_test(city_config['miss_rate'], det_idx_dict, city_config)
    train_det_index.sort()
    miss_det_index.sort()

    miss_det_ids = [det_idx_dict_re[i] for i in miss_det_index]
    np.savetxt(city_config['miss_detector_ids'], miss_det_ids, delimiter=',', fmt='%s')
    np.savetxt(city_config['miss_detector_idx'], miss_det_index, delimiter=',', fmt='%d')

    start_time_slot, end_time_slot = city_config['time_slots']
    data_idx_consider_timeslot = produce_idx_by_timeslot(volume_data.shape[0], start_time_slot, end_time_slot, city_config)

    volume_data_consider_timeslot = volume_data[data_idx_consider_timeslot]
    volume_diff_Dataset = Volume_diff_Dataset(volume_data_consider_timeslot, train_det_index)

    train_data, test_data = make_samples(
        volume_diff_Dataset, train_det_index, test_idxs=miss_det_index,
        city_config=city_config,
        det_rep_matrix=det_rep_matrix,
        data_idx_consider_timeslot=data_idx_consider_timeslot
    )
    train_Dataset = Train_Test_Dataset(train_data)
    test_Dataset = Train_Test_Dataset(test_data)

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

    # (end_time_slot - start_time_slot) + 1 is the hourly slot count, not the number of
    # 5-minute rows kept by produce_idx_by_timeslot; align GT shape with filtered length T.
    T_sel = volume_data_consider_timeslot.shape[0]
    n_miss = len(miss_det_index)
    miss_dec_flow_value = volume_data_consider_timeslot[:, miss_det_index].reshape(1, T_sel, n_miss)
    np.save(city_config['miss_det_flow_values'], miss_dec_flow_value.numpy())

    num_epochs = city_config['num_epochs']
    train_batchsize = city_config['train_batchsize']
    test_batchsize = city_config['test_batchsize']
    train_dataloader = DataLoader(train_Dataset, batch_size=train_batchsize, shuffle=True)
    test_dataloader = DataLoader(test_Dataset, batch_size=test_batchsize, shuffle=False)

    if city_config['has_train_test_log']:
        train_test_log_file = city_config['loss_log']
        with open(train_test_log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Epoch', 'Train_Loss', 'Test_Loss'])
        log_loss(model, train_dataloader, test_dataloader, 0, train_test_log_file)

    all_epochs = []
    all_time_steps = []
    all_miss_det_ids = []
    all_estimated_vectors = []

    for epoch in range(1, num_epochs + 1):
        train(model, train_dataloader, city_config)
        test_result = test(
            model, test_dataloader, epoch, city_config, miss_det_index,
            end_time_slot, start_time_slot, det_idx_dict_re=det_idx_dict_re
        )

        if test_result is not None:
            all_epochs.append(test_result['epochs'])
            all_time_steps.append(test_result['time_steps'])
            all_miss_det_ids.append(test_result['miss_det_ids'])
            all_estimated_vectors.append(test_result['estimated_vectors'])

        if city_config['has_train_test_log']:
            log_loss(model, train_dataloader, test_dataloader, epoch, train_test_log_file)

    if len(all_epochs) > 0:
        all_epochs = np.concatenate(all_epochs)
        all_time_steps = np.concatenate(all_time_steps)
        all_miss_det_ids = np.concatenate(all_miss_det_ids)
        all_estimated_vectors = np.concatenate(all_estimated_vectors)

        record_dir = city_config['record_dir']
        os.makedirs(record_dir, exist_ok=True)

        save_path = os.path.join(record_dir, 'test_predictions_all_epochs.npz')
        np.savez(
            save_path,
            epochs=all_epochs,
            time_steps=all_time_steps,
            miss_det_ids=all_miss_det_ids,
            estimated_vectors=all_estimated_vectors
        )
        print(f"\n[INFO] Saved all test predictions to {save_path}")
        print(
            f"      Total samples: {len(all_epochs)}, Epochs: {len(np.unique(all_epochs))}, "
            f"Time steps: {len(np.unique(all_time_steps))}, Missing detectors: {len(np.unique(all_miss_det_ids))}"
        )

    print("\n=== EVALUATION METRICS ===")
    calculate_mape(city_config, num_epochs)
    calculate_rmse(city_config, num_epochs)
    calculate_mae(city_config, num_epochs)


if __name__ == "__main__":
    run_model()

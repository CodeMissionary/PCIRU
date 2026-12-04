# ============================================================
# train_fixed_option1_binary_ready.py
# 方案一：先修复训练错误，重新训练更干净的 base model
# 修复内容：
# 1) CrossEntropy 直接使用 logits，而不是 softmax 后概率
# 2) grad norm NaN 打印中的 global_step -> batch_id
# 3) checkpoint 名称动态化（class{class_num}_...）
# 4) 本地覆盖 convert_labels，兼容 2/3/5 分类
# 使用建议：
#   先跑二分类：
#     python train_fixed_option1_binary_ready.py --class-num 2 --epochs 10
#   以后若要试五分类：
#     python train_fixed_option1_binary_ready.py --class-num 5 --epochs 10
# ============================================================

import time
import torch
import torch.nn as nn
import sys
from ebranchformer import EBranchformer, EBranchformerwithAdapter
import random
import torchaudio
from torch.nn import functional as F
import copy
from tqdm import tqdm
import math
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, ConcatDataset, Subset
from s3prl.utility.helper import hack_isinstance
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

torch.multiprocessing.set_sharing_strategy('file_system')
torchaudio.set_audio_backend('sox_io')
hack_isinstance()
import torch.optim.lr_scheduler as lr_scheduler
from collections import defaultdict

from data import *
from data.process_data.dataset import collate_fn
from data.process_data.extract_fbank_feature import *
from data.process_data.cached_feature_dataset import (
    CACHE_FILE,
    CachedNPZDataset,
    CachedTrainAllDataset,
    CachedTrainDataset,
)
from utils import *

import os

# =========================
# 实验开关：用于逐步对比 / 消融实验
# 可在 main 中通过命令行参数覆盖
# =========================
EXPERIMENT_SWITCHES = {
    "use_cmvn": True,
    "use_augment": True,
    "use_label_smoothing": True,
    "label_smoothing": 0.05,
    "run_threshold_search": True,
    "threshold_metrics": ["acc", "f1"],
    "noise_std": 0.01,
    "time_mask_ratio": 0.08,
    "freq_mask_ratio": 0.08,
    "temporal_stride": 1,
    "max_frames": 0,
}

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "all_data")

# v2 数据路径：
# - 训练集仍然读“按病人分文件夹”的目录，供 TrainAllDataset 和 episodic loader 使用
# - 验证/测试读平铺的 H5 特征目录
TRAIN_SPLIT_DIR = os.path.join(PROJECT_ROOT, "data", "all_data_fixed", "train_split_by_patient")
VAL_DIR = os.path.join(PROJECT_ROOT, "data", "all_data_fixed", "validation")
TEST_DIR = os.path.join(PROJECT_ROOT, "data", "all_data_fixed", "test")


def dataset_for_dir(root_dir):
    if os.path.exists(os.path.join(root_dir, CACHE_FILE)):
        return CachedNPZDataset(root_dir)
    return PSGDataset(root_dir)


# =========================
# 本地覆盖 convert_labels：
# - 方案一默认用于二分类重训 base model
# - 同时兼容 3/5 分类
# - 五分类时，若原始标签是 1~5，会自动映射为 0~4
# =========================
def convert_labels(labels, class_num):
    labels = [int(x) for x in labels]
    if class_num == 2:
        class_dict = {0: 0, 1: 1, 2: 1, 3: 1, 4: 1}
        return [class_dict[label] for label in labels]
    elif class_num == 3:
        class_dict = {0: 0, 1: 1, 2: 2, 3: 2, 4: 2}
        return [class_dict[label] for label in labels]
    elif class_num == 5:
        if len(labels) > 0 and min(labels) >= 1 and max(labels) <= 5:
            return [x - 1 for x in labels]
        return labels
    else:
        raise ValueError("class_num 只能是 2, 3, 或 5")


def smoothed_ce_loss(logits, labels, label_smoothing=None):
    """
    轻量 Label Smoothing。
    """
    if label_smoothing is None:
        label_smoothing = EXPERIMENT_SWITCHES["label_smoothing"] if EXPERIMENT_SWITCHES["use_label_smoothing"] else 0.0
    return F.cross_entropy(logits, labels, reduction='none', label_smoothing=label_smoothing)


def apply_cmvn(features, features_len, eps=1e-5):
    """
    对每个样本的有效帧做逐维 CMVN。
    训练/验证/测试都使用，减少跨病人均值方差偏移。
    """
    if not EXPERIMENT_SWITCHES["use_cmvn"]:
        return features
    normed = features.clone()
    bsz = normed.size(0)
    for i in range(bsz):
        valid_len = int(features_len[i].item())
        if valid_len <= 1:
            continue
        x = normed[i, :valid_len, :]
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True, unbiased=False)
        normed[i, :valid_len, :] = (x - mean) / (std + eps)
    return normed


def apply_train_time_augmentation(features, features_len, noise_std=None, time_mask_ratio=None, freq_mask_ratio=None):
    """
    训练时特征增强：
    1) 轻微高斯噪声
    2) 时间遮挡（每个样本 1 段）
    3) 频率遮挡（每个样本 1 段）
    只在 train 阶段使用，val/test 不使用。
    """
    if not EXPERIMENT_SWITCHES["use_augment"]:
        return features

    if noise_std is None:
        noise_std = EXPERIMENT_SWITCHES["noise_std"]
    if time_mask_ratio is None:
        time_mask_ratio = EXPERIMENT_SWITCHES["time_mask_ratio"]
    if freq_mask_ratio is None:
        freq_mask_ratio = EXPERIMENT_SWITCHES["freq_mask_ratio"]

    aug = features.clone()

    if noise_std > 0:
        aug = aug + torch.randn_like(aug) * noise_std

    bsz, _, feat_dim = aug.shape
    for i in range(bsz):
        valid_len = int(features_len[i].item())
        if valid_len <= 4:
            continue

        max_tmask = max(1, int(valid_len * time_mask_ratio))
        tmask = np.random.randint(1, max_tmask + 1)
        tstart_max = max(1, valid_len - tmask)
        tstart = np.random.randint(0, tstart_max)
        aug[i, tstart:tstart + tmask, :] = 0.0

        max_fmask = max(1, int(feat_dim * freq_mask_ratio))
        fmask = np.random.randint(1, max_fmask + 1)
        fstart_max = max(1, feat_dim - fmask)
        fstart = np.random.randint(0, fstart_max)
        aug[i, :valid_len, fstart:fstart + fmask] = 0.0

    return aug


def reduce_time_resolution(features, features_len):
    stride = int(EXPERIMENT_SWITCHES.get("temporal_stride", 1))
    max_frames = int(EXPERIMENT_SWITCHES.get("max_frames", 0))

    if stride > 1:
        features = F.avg_pool1d(
            features.transpose(1, 2),
            kernel_size=stride,
            stride=stride,
            ceil_mode=True,
        ).transpose(1, 2)
        features_len = torch.div(features_len + stride - 1, stride, rounding_mode="floor")

    if max_frames > 0 and features.size(1) > max_frames:
        features = features[:, :max_frames, :]
        features_len = torch.clamp(features_len, max=max_frames)

    return features, features_len


@torch.no_grad()
def find_best_threshold_strict(model, dataloader, device, class_num=2, metric="acc"):
    if class_num != 2:
        raise ValueError("阈值搜索当前只用于二分类 (class_num=2)。")

    model.eval()
    all_probs = []
    all_labels = []

    for wavs, labels, _, _ in dataloader:
        wavs = torch.tensor(np.array(wavs)).to(device)
        features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
        features = pad_sequence(wavs, batch_first=True)
        features = apply_cmvn(features, features_len)
        features, features_len = reduce_time_resolution(features, features_len)

        logits = model(features, features_len)
        probs = F.softmax(logits, dim=1)[:, 1]

        labels = convert_labels(labels, class_num)
        labels = np.array(labels, dtype=np.int64)

        all_probs.extend(probs.detach().cpu().numpy())
        all_labels.extend(labels)

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    best_threshold = 0.50
    best_score = -1.0
    best_acc = -1.0
    best_f1 = -1.0

    for thresh in np.arange(0.05, 0.96, 0.01):
        preds = (all_probs >= thresh).astype(np.int64)
        acc = accuracy_score(all_labels, preds)
        f1 = f1_score(all_labels, preds, average="binary", zero_division=0)

        current_score = acc if metric == "acc" else f1
        if current_score > best_score:
            best_score = current_score
            best_threshold = float(thresh)
            best_acc = float(acc)
            best_f1 = float(f1)

    print(f"[Threshold Tuning:{metric}] best_threshold={best_threshold:.2f}")
    print(f"[Threshold Tuning:{metric}] val_acc={best_acc:.4f}, val_f1={best_f1:.4f}")
    return best_threshold


@torch.no_grad()
def evaluate_with_threshold_strict(model, dataloader, device, threshold=0.5, class_num=2):
    if class_num != 2:
        raise ValueError("阈值搜索当前只用于二分类 (class_num=2)。")

    model.eval()
    all_probs = []
    all_labels = []

    for wavs, labels, _, _ in dataloader:
        wavs = torch.tensor(np.array(wavs)).to(device)
        features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
        features = pad_sequence(wavs, batch_first=True)
        features = apply_cmvn(features, features_len)
        features, features_len = reduce_time_resolution(features, features_len)

        logits = model(features, features_len)
        probs = F.softmax(logits, dim=1)[:, 1]

        labels = convert_labels(labels, class_num)
        labels = np.array(labels, dtype=np.int64)

        all_probs.extend(probs.detach().cpu().numpy())
        all_labels.extend(labels)

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    preds = (all_probs >= threshold).astype(np.int64)
    acc = accuracy_score(all_labels, preds)
    f1 = f1_score(all_labels, preds, average="binary", zero_division=0)
    return float(acc), float(f1)


def train_one_epoch(model, dataloader, optimizer, weights, class_num, device, scaler=None):
    model.train()
    losses = []
    backward_steps = 0
    weights = weights.to(device)
    use_amp = scaler is not None and device.type == "cuda"
    for batch_id, (wavs, labels, filenames, idx) in enumerate(dataloader):
        wavs = torch.tensor(np.array(wavs)).to(device)
        features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
        features = pad_sequence(wavs, batch_first=True)
        features = apply_cmvn(features, features_len)
        features, features_len = reduce_time_resolution(features, features_len)
        features = apply_train_time_augmentation(features, features_len)
        labels = convert_labels(labels, class_num)
        labels = torch.LongTensor(labels).to(device)

        with torch.cuda.amp.autocast(enabled=use_amp):
            predicted = model(features, features_len)
            CE_loss = smoothed_ce_loss(predicted, labels, label_smoothing=0.05)
            pt = torch.exp(-CE_loss)
            gamma = 1
            FL_loss = weights[labels] * (1 - pt) ** gamma * CE_loss
            loss = torch.mean(FL_loss)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        if math.isnan(float(grad_norm)):
            print(f'[Runner] - grad norm is NaN at step {batch_id}')
        else:
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
    return np.mean(losses)


def meta_adapter_train(amodel, random_model, sup_forget_dataloader, sup_obtain_dataloader,
                       query_forget_dataloader, query_obtain_dataloader, num_lays, weights, device):
    copymodel = copy.deepcopy(amodel)
    copymodel.train()

    for param in copymodel.parameters():
        param.requires_grad = False

    for layer_idx in range(num_lays):
        adapter_params = copymodel.encoders[layer_idx].adapter.parameters()
        for param in adapter_params:
            param.requires_grad = True
    weights = weights.to(device)
    fast_weights = [param for name, param in copymodel.named_parameters() if param.requires_grad]
    inner_optimizer = torch.optim.Adam(fast_weights, lr=1e-4)
    for step, (wavs, labels, _, _) in enumerate(sup_forget_dataloader):
        wavs = torch.tensor(np.array(wavs)).to(device)
        features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
        features = pad_sequence(wavs, batch_first=True)
        features = apply_cmvn(features, features_len)
        features, features_len = reduce_time_resolution(features, features_len)
        model_output_pred = copymodel(features, features_len)
        with torch.no_grad():
            ranmodel_output_pred = random_model(features, features_len)
        KL_temperature = 1
        loss = torch.nn.functional.kl_div(torch.nn.functional.log_softmax(model_output_pred / KL_temperature, dim=1),
                                          torch.nn.functional.softmax(ranmodel_output_pred / KL_temperature, dim=1),
                                          reduction='batchmean')
        inner_optimizer.zero_grad()
        loss.backward()
        inner_optimizer.step()

    for step, (wavs, labels, _, _) in enumerate(sup_obtain_dataloader):
        wavs = torch.tensor(np.array(wavs)).to(device)
        features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
        features = pad_sequence(wavs, batch_first=True)
        features = apply_cmvn(features, features_len)
        features, features_len = reduce_time_resolution(features, features_len)
        model_output_pred = copymodel(features, features_len)
        predicted_softmax = F.softmax(model_output_pred, dim=1)
        labels = convert_labels(labels, class_num)
        labels = torch.LongTensor(labels).to(device)
        CE_loss = smoothed_ce_loss(model_output_pred, labels, label_smoothing=0.05)
        pt = torch.exp(-CE_loss)
        gamma = 1
        FL_loss = weights[labels] * (1 - pt) ** gamma * CE_loss
        loss = torch.mean(FL_loss)
        inner_optimizer.zero_grad()
        loss.backward()
        inner_optimizer.step()

    for step, (wavs, labels, _, _) in enumerate(query_forget_dataloader):
        wavs = torch.tensor(np.array(wavs)).to(device)
        features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
        features = pad_sequence(wavs, batch_first=True)
        features = apply_cmvn(features, features_len)
        features, features_len = reduce_time_resolution(features, features_len)
        model_output_pred = copymodel(features, features_len)
        with torch.no_grad():
            ranmodel_output_pred = random_model(features, features_len)
        KL_temperature = 1
        loss = torch.nn.functional.kl_div(torch.nn.functional.log_softmax(model_output_pred / KL_temperature, dim=1),
                                          torch.nn.functional.softmax(ranmodel_output_pred / KL_temperature, dim=1),
                                          reduction='batchmean')
        inner_optimizer.zero_grad()
        loss.backward()
        inner_optimizer.step()

    accumulated_grads = {p: torch.zeros_like(p) for p in fast_weights}
    for step, (wavs, labels, _, _) in enumerate(query_forget_dataloader):
        wavs = torch.tensor(np.array(wavs)).to(device)
        features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
        features = pad_sequence(wavs, batch_first=True)
        model_output_pred = copymodel(features, features_len)
        with torch.no_grad():
            ranmodel_output_pred = random_model(features, features_len)
        KL_temperature = 1
        loss = torch.nn.functional.kl_div(torch.nn.functional.log_softmax(model_output_pred / KL_temperature, dim=1),
                                          torch.nn.functional.softmax(ranmodel_output_pred / KL_temperature, dim=1),
                                          reduction='batchmean')
        grads = torch.autograd.grad(loss, fast_weights)
        for p, g in zip(fast_weights, grads):
            accumulated_grads[p] += g

    for step, (wavs, labels, _, _) in enumerate(query_obtain_dataloader):
        wavs = torch.tensor(np.array(wavs)).to(device)
        features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
        features = pad_sequence(wavs, batch_first=True)
        features = apply_cmvn(features, features_len)
        features, features_len = reduce_time_resolution(features, features_len)
        predicted = copymodel(features, features_len)
        predicted_softmax = F.softmax(predicted, dim=1)
        labels = convert_labels(labels, class_num)
        labels = torch.LongTensor(labels).to(device)
        CE_loss = smoothed_ce_loss(predicted, labels, label_smoothing=0.05)
        pt = torch.exp(-CE_loss)
        gamma = 1
        FL_loss = weights[labels] * (1 - pt) ** gamma * CE_loss
        loss = torch.mean(FL_loss)
        grads = torch.autograd.grad(loss, fast_weights)
        for p, g in zip(fast_weights, grads):
            accumulated_grads[p] += g

    return accumulated_grads


def evaluate(model, dataloader, weights, class_num, device):
    model.eval()
    losses = []
    true_labels = []
    predicted_labels = []
    weights = weights.to(device)
    with torch.no_grad():
        for batch_id, (wavs, labels, _, _) in enumerate(dataloader):
            wavs = torch.tensor(np.array(wavs)).to(device)
            features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
            features = pad_sequence(wavs, batch_first=True)
            features = apply_cmvn(features, features_len)
            features, features_len = reduce_time_resolution(features, features_len)
            predicted = model(features, features_len)
            predicted_softmax = F.softmax(predicted, dim=1)
            predicted_conf, predicted_classid = torch.max(predicted_softmax, dim=1)  # TODO: improve the confidence
            labels = convert_labels(labels, class_num)
            labels = torch.LongTensor(labels).to(device)
            CE_loss = smoothed_ce_loss(predicted, labels, label_smoothing=0.05)
            pt = torch.exp(-CE_loss)
            gamma = 1
            FL_loss = weights[labels] * (1 - pt) ** gamma * CE_loss
            loss = torch.mean(FL_loss)
            losses.append(loss.item())
            true_labels.extend(labels.cpu().numpy())
            predicted_labels.extend(predicted_classid.cpu().numpy())
    accuracy = accuracy_score(np.array(true_labels), np.array(predicted_labels))
    macro_f1 = f1_score(np.array(true_labels), np.array(predicted_labels), average='macro')

    return np.mean(losses), accuracy, macro_f1


def pre_train(model, train_dataloader, val_dataloader, epochs, best_premodel, device, eval_dataloaders=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=False)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    loss_list = []
    best_utility = -1.0
    for epoch in tqdm(range(epochs)):
        train_loss = train_one_epoch(model, train_dataloader, optimizer, weights, class_num, device, scaler=scaler)
        val_loss, acc, f1 = evaluate(model, val_dataloader, weights, class_num, device)
        sched.step(val_loss)
        split_metrics = {}
        if eval_dataloaders:
            for split_name, split_loader in eval_dataloaders.items():
                split_loss, split_acc, split_f1 = evaluate(model, split_loader, weights, class_num, device)
                split_metrics[split_name] = (split_loss, split_acc, split_f1)

        if "retain" in split_metrics and "forget" in split_metrics:
            retain_f1 = split_metrics["retain"][2]
            forget_f1 = split_metrics["forget"][2]
            # Do not select by test: val/retain/forget should all be good before unlearning.
            utility_score = min(f1, retain_f1, forget_f1)
        else:
            utility_score = f1

        loss_list.append([train_loss, val_loss, acc, f1, utility_score])
        split_text = ""
        if split_metrics:
            split_text = " | " + " | ".join(
                f"{name}_loss={vals[0]:.4f}, {name}_acc={vals[1]:.4f}, {name}_f1={vals[2]:.4f}"
                for name, vals in split_metrics.items()
            )
        print(
            f"[Pretrain Epoch {epoch + 1}] "
            f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_acc={acc:.4f}, val_f1={f1:.4f}, "
            f"utility_score={utility_score:.4f}{split_text}",
            flush=True,
        )
        if utility_score > best_utility:
            torch.save(model.state_dict(), best_premodel)
            best_utility = utility_score
    loss_array = np.array(loss_list)
    print(f"pretrain loss_array： {loss_array}")


def list_patient_dirs(root_dir):
    return sorted(
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    )


def split_train_patients_for_meta(root_dir, forget_total=60, meta_val_forget=12, seed=42):
    """
    在外层 train 患者内部再做一层患者级元学习划分：
    - forget_total 个患者组成 forget 池
    - 其中 meta_val_forget 个患者作为 forget-meta-val
    - 其余作为 forget-meta-train
    - 剩下的患者作为 retain 池
    """
    all_patients = list_patient_dirs(root_dir)
    if len(all_patients) < 10:
        raise RuntimeError(f"train patients too few: {len(all_patients)}")

    rng = random.Random(seed)
    shuffled = all_patients[:]
    rng.shuffle(shuffled)

    forget_total = min(forget_total, len(shuffled) - 2)
    meta_val_forget = min(meta_val_forget, max(1, forget_total - 1))

    forget_patients = shuffled[:forget_total]
    retain_patients = shuffled[forget_total:]

    meta_val_forget_patients = forget_patients[:meta_val_forget]
    meta_train_forget_patients = forget_patients[meta_val_forget:]

    if len(meta_train_forget_patients) == 0 or len(retain_patients) == 0:
        raise RuntimeError(
            f"bad patient split: meta_train_forget={len(meta_train_forget_patients)}, "
            f"retain={len(retain_patients)}"
        )

    return {
        "all_train": all_patients,
        "forget_total": forget_patients,
        "meta_train_forget": meta_train_forget_patients,
        "meta_val_forget": meta_val_forget_patients,
        "retain": retain_patients,
    }


def print_patient_split_summary(patient_splits):
    print("\n===== Patient-level meta split summary =====")
    print(f"all_train patients      : {len(patient_splits['all_train'])}")
    print(f"forget_total patients   : {len(patient_splits['forget_total'])}")
    print(f"meta_train_forget count : {len(patient_splits['meta_train_forget'])}")
    print(f"meta_val_forget count   : {len(patient_splits['meta_val_forget'])}")
    print(f"retain patients         : {len(patient_splits['retain'])}")

    print("meta_train_forget head  :", patient_splits["meta_train_forget"][:10])
    print("meta_val_forget head    :", patient_splits["meta_val_forget"][:10])
    print("retain head             :", patient_splits["retain"][:10])


def sample_patients(patient_pool, k, exclude=None, rng=None):
    if rng is None:
        rng = random
    exclude = set(exclude or [])
    available = [p for p in patient_pool if p not in exclude]
    if len(available) == 0:
        raise RuntimeError("No available patients to sample from.")

    if len(available) >= k:
        return rng.sample(available, k)

    return [rng.choice(available) for _ in range(k)]


def build_patient_episode_loader(root_dir, patient_ids, batch_size, sample_cap=None, shuffle=True):
    """
    按患者构造一个 episode dataloader。
    patient_ids 可以是 1 个或多个患者。
    sample_cap 表示每个患者本轮最多取多少条样本，防止高频患者主导训练。
    """
    if isinstance(patient_ids, str):
        patient_ids = [patient_ids]

    datasets = []
    for pid in patient_ids:
        patient_path = os.path.join(root_dir, pid)
        ds = dataset_for_dir(patient_path)

        if sample_cap is not None and len(ds) > sample_cap:
            idxs = np.random.choice(len(ds), size=sample_cap, replace=False).tolist()
            ds = Subset(ds, idxs)

        datasets.append(ds)

    if len(datasets) == 1:
        dataset = datasets[0]
    else:
        dataset = ConcatDataset(datasets)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        collate_fn=collate_fn,
    )


def build_split_eval_loader(root_dir, patient_ids, batch_size=16, sample_cap=16):
    if sample_cap is not None and sample_cap <= 0:
        sample_cap = None
    return build_patient_episode_loader(
        root_dir,
        patient_ids,
        batch_size=batch_size,
        sample_cap=sample_cap,
        shuffle=False,
    )


def adapter_train_one_epoch(
        amodel, random_model, num_lays, weights, patient_splits, update_lr, device,
        support_samples=32, query_samples=64,
        forget_support_patients=1, retain_support_patients=1,
        forget_query_patients=2, retain_query_patients=2):
    train_path = TRAIN_SPLIT_DIR
    weights = weights.to(device)

    meta_train_forget = patient_splits["meta_train_forget"]
    meta_val_forget = patient_splits["meta_val_forget"]
    retain_patients = patient_splits["retain"]

    if len(meta_train_forget) == 0 or len(retain_patients) == 0:
        raise RuntimeError("meta_train_forget / retain patient pool is empty.")

    rng = random.Random()
    fast_weights = [param for name, param in amodel.named_parameters() if param.requires_grad]

    # ===== 元训练循环：support/query 明确跨患者 =====
    num_meta_iters = min(50, len(meta_train_forget))

    for _ in range(num_meta_iters):
        sup_forget_ids = sample_patients(meta_train_forget, forget_support_patients, rng=rng)
        sup_retain_ids = sample_patients(retain_patients, retain_support_patients, rng=rng)

        query_forget_ids = sample_patients(
            meta_train_forget,
            forget_query_patients,
            exclude=set(sup_forget_ids),
            rng=rng,
        )
        query_retain_ids = sample_patients(
            retain_patients,
            retain_query_patients,
            exclude=set(sup_retain_ids),
            rng=rng,
        )

        sup_forget_dataloader = build_patient_episode_loader(
            train_path, sup_forget_ids, batch_size=8, sample_cap=support_samples, shuffle=True
        )
        sup_obtain_dataloader = build_patient_episode_loader(
            train_path, sup_retain_ids, batch_size=8, sample_cap=support_samples, shuffle=True
        )
        query_forget_dataloader = build_patient_episode_loader(
            train_path, query_forget_ids, batch_size=8, sample_cap=query_samples, shuffle=True
        )
        query_obtain_dataloader = build_patient_episode_loader(
            train_path, query_retain_ids, batch_size=8, sample_cap=query_samples, shuffle=True
        )

        grads = meta_adapter_train(
            amodel, random_model,
            sup_forget_dataloader, sup_obtain_dataloader,
            query_forget_dataloader, query_obtain_dataloader,
            num_lays, weights, device
        )
        fast_weights = list(map(lambda p: p[1] - update_lr * p[0], zip(grads, fast_weights)))
        updata_model(amodel, fast_weights)
        fast_weights = [param for name, param in amodel.named_parameters() if param.requires_grad]

    # ===== 元验证：只在 meta-val forget 患者上评估，retain 从 retain 池中采样 =====
    eval_forget_pool = meta_val_forget if len(meta_val_forget) > 0 else meta_train_forget
    num_eval_tasks = min(12, len(eval_forget_pool))
    if num_eval_tasks == 0:
        raise RuntimeError("No patients available for meta validation.")

    meta_matric = 0.0

    for i in range(num_eval_tasks):
        forget_eval_id = eval_forget_pool[i % len(eval_forget_pool)]
        retain_eval_ids = sample_patients(retain_patients, retain_query_patients, rng=rng)

        train_patient_dataloader = build_patient_episode_loader(
            train_path, [forget_eval_id], batch_size=8, sample_cap=support_samples, shuffle=True
        )
        patient_dataloader = build_patient_episode_loader(
            train_path, [forget_eval_id], batch_size=16, sample_cap=None, shuffle=False
        )
        obtain_dataloader = build_patient_episode_loader(
            train_path, retain_eval_ids, batch_size=16, sample_cap=query_samples, shuffle=False
        )

        copymodel = copy.deepcopy(amodel)
        for param in copymodel.parameters():
            param.requires_grad = False

        for layer_idx in range(num_lays):
            adapter_params = copymodel.encoders[layer_idx].adapter.parameters()
            for param in adapter_params:
                param.requires_grad = True

        _, beforeforgetacc, _ = evaluate(copymodel, patient_dataloader, weights, class_num, device)
        _, beforeobtainacc, _ = evaluate(copymodel, obtain_dataloader, weights, class_num, device)

        inner_optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, copymodel.parameters()), lr=1e-4
        )

        for wavs, labels, _, _ in train_patient_dataloader:
            wavs = torch.tensor(np.array(wavs)).to(device)
            features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
            features = pad_sequence(wavs, batch_first=True)
            features = apply_cmvn(features, features_len)
            features, features_len = reduce_time_resolution(features, features_len)
            model_output_pred = copymodel(features, features_len)
            with torch.no_grad():
                ranmodel_output_pred = random_model(features, features_len)
            KL_temperature = 1
            loss = torch.nn.functional.kl_div(
                torch.nn.functional.log_softmax(model_output_pred / KL_temperature, dim=1),
                torch.nn.functional.softmax(ranmodel_output_pred / KL_temperature, dim=1),
                reduction='batchmean'
            )
            inner_optimizer.zero_grad()
            loss.backward()
            inner_optimizer.step()

        _, afterforgetacc, _ = evaluate(copymodel, patient_dataloader, weights, class_num, device)
        _, afterobtainacc, _ = evaluate(copymodel, obtain_dataloader, weights, class_num, device)
        meta_matric += matric_s(beforeobtainacc, afterobtainacc, beforeforgetacc, afterforgetacc)

    return meta_matric / num_eval_tasks


def meta_train(loaded_model, amodel, random_model, train_dataloader, val_dataloader, test_dataloader, epochs,
               num_lays, weights,
               lr_adapter, bestname, savename, bestname_valf1, device,
               patient_splits,
               support_samples=32, query_samples=64,
               forget_support_patients=1, retain_support_patients=1,
               forget_query_patients=2, retain_query_patients=2,
               eval_retain_forget=True,
               split_eval_sample_cap=16,
               split_eval_batch_size=16,
               pretrain_epochs=3,
               skip_pretrain=False,
               pretrained_model="",
               pretrain_save_path="",
               pretrain_only=False,
               meta_body_train=True):
    # 1 先训练不带adapter的模型
    best_premodel = pretrain_save_path or pretrained_model or f'./log1/class{class_num}_pretrain_epoch15_b32_best.pth'
    pretrain_eval_dataloaders = None
    if eval_retain_forget:
        pretrain_eval_dataloaders = {
            "retain": build_split_eval_loader(
                TRAIN_SPLIT_DIR,
                patient_splits["retain"],
                batch_size=split_eval_batch_size,
                sample_cap=split_eval_sample_cap,
            ),
            "forget": build_split_eval_loader(
                TRAIN_SPLIT_DIR,
                patient_splits["forget_total"],
                batch_size=split_eval_batch_size,
                sample_cap=split_eval_sample_cap,
            ),
            "test": test_dataloader,
        }
    if skip_pretrain:
        if not os.path.exists(best_premodel):
            raise FileNotFoundError(f"pretrained model not found: {best_premodel}")
        print(f"[Skip Pretrain] load {best_premodel}", flush=True)
        loaded_model.load_state_dict(torch.load(best_premodel, map_location=device))
    else:
        pre_train(
            loaded_model, train_dataloader, val_dataloader,
            pretrain_epochs, best_premodel, device,
            eval_dataloaders=pretrain_eval_dataloaders,
        )
        if os.path.exists(best_premodel):
            loaded_model.load_state_dict(torch.load(best_premodel, map_location=device))

    if pretrain_only:
        final_eval_dataloaders = pretrain_eval_dataloaders or {"test": test_dataloader}
        final_metrics = {}
        for split_name, split_loader in final_eval_dataloaders.items():
            final_metrics[split_name] = evaluate(loaded_model, split_loader, weights, class_num, device)
        print("[Pretrain Only Final] " + " | ".join(
            f"{name}_loss={vals[0]:.4f}, {name}_acc={vals[1]:.4f}, {name}_f1={vals[2]:.4f}"
            for name, vals in final_metrics.items()
        ), flush=True)
        return

    # 2 插入adapter
    model_state_dict = loaded_model.state_dict()
    amodel_state_dict = amodel.state_dict()
    for name, param in amodel_state_dict.items():
        corresponding_param = model_state_dict.get(name, None)
        if corresponding_param is not None:
            amodel_state_dict[name] = corresponding_param
    amodel.load_state_dict(amodel_state_dict)

    # 3 冻结所有参数#
    for param in amodel.parameters():
        param.requires_grad = True
    # 选择性地解冻一些参数
    for layer_idx in range(num_lays):
        adapter_params = amodel.encoders[layer_idx].adapter.parameters()
        for param in adapter_params:
            param.requires_grad = False

    writer = SummaryWriter()
    losses = []
    body_params = [param for name, param in amodel.named_parameters() if param.requires_grad]
    optimizer_all = torch.optim.AdamW(body_params, lr=1e-5, weight_decay=1e-4)
    scheduler_all = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_all, T_max=epochs)
    scaler_all = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    print_patient_split_summary(patient_splits)
    train_s_matric = -1e18
    best_val_f1 = -1.0
    best_val_acc = -1.0
    retain_eval_dataloader = None
    forget_eval_dataloader = None
    if eval_retain_forget:
        retain_eval_dataloader = pretrain_eval_dataloaders["retain"]
        forget_eval_dataloader = pretrain_eval_dataloaders["forget"]
        print(
            f"[Split Eval] enabled: retain_patients={len(patient_splits['retain'])}, "
            f"forget_patients={len(patient_splits['forget_total'])}, "
            f"sample_cap_per_patient={split_eval_sample_cap}, batch_size={split_eval_batch_size}",
            flush=True,
        )
    weights = weights.to(device)
    # 4 交替训练
    for epoch in tqdm(range(epochs)):
        # 4.1  训练adapter
        for param in amodel.parameters():
            param.requires_grad = False
        for layer_idx in range(num_lays):
            adapter_params = amodel.encoders[layer_idx].adapter.parameters()
            for param in adapter_params:
                param.requires_grad = True
        s_matric = adapter_train_one_epoch(
            amodel, random_model, num_lays, weights, patient_splits,
            lr_adapter, device,
            support_samples=support_samples,
            query_samples=query_samples,
            forget_support_patients=forget_support_patients,
            retain_support_patients=retain_support_patients,
            forget_query_patients=forget_query_patients,
            retain_query_patients=retain_query_patients,
        )
        print(f"s_matric {s_matric}")
        # ----------------------------------------------------------------------------------------------------
        # 4.2 Optional body training. In strict unlearning, keep this off to avoid relearning forget samples.
        if meta_body_train:
            for param in amodel.parameters():
                param.requires_grad = True
            for layer_idx in range(num_lays):
                adapter_params = amodel.encoders[layer_idx].adapter.parameters()
                for param in adapter_params:
                    param.requires_grad = False
            amodel.train()
            for step, (wavs, labels, _, _) in enumerate(train_dataloader):
                wavs = torch.tensor(np.array(wavs)).to(device)
                features_len = torch.IntTensor([len(feat) for feat in wavs]).to(device)
                features = pad_sequence(wavs, batch_first=True)
                features = apply_cmvn(features, features_len)
                features, features_len = reduce_time_resolution(features, features_len)
                features = apply_train_time_augmentation(features, features_len)
                labels = convert_labels(labels, class_num)
                labels = torch.LongTensor(labels).to(device)
                optimizer_all.zero_grad()
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    predicted = amodel(features, features_len)
                    CE_loss = smoothed_ce_loss(predicted, labels, label_smoothing=0.05)
                    pt = torch.exp(-CE_loss)
                    gamma = 1
                    FL_loss = weights[labels] * (1 - pt) ** gamma * CE_loss
                    loss = torch.mean(FL_loss)
                scaler_all.scale(loss).backward()
                scaler_all.unscale_(optimizer_all)
                torch.nn.utils.clip_grad_norm_(body_params, 1.0)
                scaler_all.step(optimizer_all)
                scaler_all.update()
            scheduler_all.step()
        else:
            print("[Meta Body Train] skipped; adapter-only unlearning update", flush=True)

        val_loss, acc, f1 = evaluate(amodel, val_dataloader, weights, class_num, device)
        test_loss, test_acc, test_f1 = evaluate(amodel, test_dataloader, weights, class_num, device)
        retain_loss = retain_acc = retain_f1 = float("nan")
        forget_loss = forget_acc = forget_f1 = float("nan")
        if eval_retain_forget:
            retain_loss, retain_acc, retain_f1 = evaluate(
                amodel, retain_eval_dataloader, weights, class_num, device
            )
            forget_loss, forget_acc, forget_f1 = evaluate(
                amodel, forget_eval_dataloader, weights, class_num, device
            )
        losses.append([
            s_matric, val_loss, acc, f1, test_loss, test_acc, test_f1,
            retain_loss, retain_acc, retain_f1, forget_loss, forget_acc, forget_f1,
        ])

        for name, param in amodel.named_parameters():
            writer.add_histogram(name, param.clone().detach().cpu().numpy(), epoch + 1)
        writer.add_scalars('s_matric', {'s': s_matric}, epoch + 1)
        writer.add_scalars('valloss', {'loss': val_loss}, epoch + 1)
        writer.add_scalars('valacc', {'acc': acc}, epoch + 1)
        writer.add_scalars('valf1', {'f1': f1}, epoch + 1)
        writer.add_scalars('testloss', {'loss': test_loss}, epoch + 1)
        writer.add_scalars('testacc', {'acc': test_acc}, epoch + 1)
        writer.add_scalars('testf1', {'f1': test_f1}, epoch + 1)
        if eval_retain_forget:
            writer.add_scalars('retainloss', {'loss': retain_loss}, epoch + 1)
            writer.add_scalars('retainacc', {'acc': retain_acc}, epoch + 1)
            writer.add_scalars('retainf1', {'f1': retain_f1}, epoch + 1)
            writer.add_scalars('forgetloss', {'loss': forget_loss}, epoch + 1)
            writer.add_scalars('forgetacc', {'acc': forget_acc}, epoch + 1)
            writer.add_scalars('forgetf1', {'f1': forget_f1}, epoch + 1)

        print(
            f"[Epoch {epoch + 1}] s={s_matric:.6f} | val_loss={val_loss:.4f}, val_acc={acc:.4f}, val_f1={f1:.4f} | test_loss={test_loss:.4f}, test_acc={test_acc:.4f}, test_f1={test_f1:.4f}",
            flush=True,
        )
        if eval_retain_forget:
            print(
                f"[Epoch {epoch + 1} Split] "
                f"retain_loss={retain_loss:.4f}, retain_acc={retain_acc:.4f}, retain_f1={retain_f1:.4f} | "
                f"forget_loss={forget_loss:.4f}, forget_acc={forget_acc:.4f}, forget_f1={forget_f1:.4f} | "
                f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}, test_f1={test_f1:.4f}",
                flush=True,
            )

        # 按 s_matric 保存 best_s：用于后续 unlearning 起点候选
        if s_matric > train_s_matric:
            train_s_matric = s_matric
            torch.save(amodel.state_dict(), bestname)
            print(
                f"[Save Best-s] epoch={epoch + 1}, s={s_matric:.6f}, val_acc={acc:.4f}, val_f1={f1:.4f}, test_acc={test_acc:.4f}, test_f1={test_f1:.4f} -> {bestname}")

        # 同时保存 best_val_f1：用于 baseline utility 候选
        if (f1 > best_val_f1) or (f1 == best_val_f1 and acc > best_val_acc):
            best_val_f1 = f1
            best_val_acc = acc
            torch.save(amodel.state_dict(), bestname_valf1)
            print(
                f"[Save Best-ValF1] epoch={epoch + 1}, val_acc={acc:.4f}, val_f1={f1:.4f}, test_acc={test_acc:.4f}, test_f1={test_f1:.4f} -> {bestname_valf1}")
    writer.close()
    np_losses = np.array(losses)
    plot_training(np_losses)
    torch.save(amodel.state_dict(), savename)

    # ===== 训练结束后：对 best_valf1 和 best_s 做严格阈值评估 =====
    if class_num == 2 and EXPERIMENT_SWITCHES["run_threshold_search"]:
        ckpt_candidates = [
            ("best_valf1", bestname_valf1),
            ("best_s", bestname),
        ]

        for metric_name in EXPERIMENT_SWITCHES["threshold_metrics"]:
            print(f"[Threshold Compare Start] metric={metric_name}")
            threshold_results = []

            for tag, ckpt_path in ckpt_candidates:
                print(f"[Load {tag}] {ckpt_path}")
                amodel.load_state_dict(torch.load(ckpt_path, map_location=device))

                best_threshold = find_best_threshold_strict(
                    amodel,
                    val_dataloader,
                    device,
                    class_num=class_num,
                    metric=metric_name,
                )

                test_acc_thr, test_f1_thr = evaluate_with_threshold_strict(
                    amodel,
                    test_dataloader,
                    device,
                    threshold=best_threshold,
                    class_num=class_num,
                )

                threshold_results.append((tag, ckpt_path, best_threshold, test_acc_thr, test_f1_thr))
                print(
                    f"[Threshold Result:{metric_name}:{tag}] best_thr={best_threshold:.2f}, "
                    f"test_acc_thr={test_acc_thr:.4f}, test_f1_thr={test_f1_thr:.4f}"
                )

            if metric_name == "acc":
                best_pick = sorted(threshold_results, key=lambda x: (x[3], x[4]), reverse=True)[0]
            else:
                best_pick = sorted(threshold_results, key=lambda x: (x[4], x[3]), reverse=True)[0]

            print(
                f"[Threshold Compare:{metric_name}] 推荐 checkpoint={best_pick[0]} | "
                f"path={best_pick[1]} | best_thr={best_pick[2]:.2f} | "
                f"test_acc_thr={best_pick[3]:.4f} | test_f1_thr={best_pick[4]:.4f}"
            )


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--class-num", type=int, default=2, choices=[2, 3, 5],
                        help="训练类别数：方案一默认 2（重新训练更干净的二分类 base model）")
    parser.add_argument("--epochs", type=int, default=20, help="主训练 epoch 数（当前建议 20）")
    parser.add_argument("--pretrain-epochs", type=int, default=3, help="base model 预训练 epoch 数")
    parser.add_argument("--pretrain-only", type=int, default=0, help="1=只跑预训练并在test上评估，不进入元学习")
    parser.add_argument("--skip-pretrain", type=int, default=0, help="1=跳过预训练，直接加载已有base model")
    parser.add_argument("--pretrained-model", type=str, default="", help="已有base model权重路径；为空则使用默认路径")
    parser.add_argument("--run-name", type=str, default="",
                        help="实验名；设置后预训练权重保存为 <log-dir>/<run-name>_best.pth")
    parser.add_argument("--log-dir", type=str, default="./log1", help="模型权重保存目录")
    parser.add_argument("--train-batch-size", type=int, default=32, help="train dataloader batch size")
    parser.add_argument("--eval-batch-size", type=int, default=64, help="val/test dataloader batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker count")
    parser.add_argument("--pin-memory", type=int, default=1, help="1=use pinned host memory for CUDA dataloading")
    parser.add_argument("--cache-root", type=str, default="",
                        help="optional cached feature root, e.g. data/all_data_cache_s4")
    parser.add_argument("--lr-adapter", type=float, default=1e-5, help="adapter 元学习更新率")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-lays", type=int, default=6)

    # ===== 实验开关：用于逐步对比 / 消融实验 =====
    parser.add_argument("--use-cmvn", type=int, default=1, help="1=启用 CMVN, 0=关闭")
    parser.add_argument("--use-augment", type=int, default=1, help="1=启用 train-only 增强, 0=关闭")
    parser.add_argument("--use-label-smoothing", type=int, default=1, help="1=启用 Label Smoothing, 0=关闭")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="Label Smoothing 系数")
    parser.add_argument("--run-threshold-search", type=int, default=1, help="1=训练结束后跑阈值搜索, 0=关闭")
    parser.add_argument("--threshold-metrics", type=str, default="acc,f1",
                        help="阈值搜索指标，逗号分隔，如 acc,f1 或只写 acc")
    parser.add_argument("--noise-std", type=float, default=0.01, help="增强中的高斯噪声强度")
    parser.add_argument("--time-mask-ratio", type=float, default=0.08, help="时间遮挡比例")
    parser.add_argument("--freq-mask-ratio", type=float, default=0.08, help="频率遮挡比例")
    parser.add_argument("--temporal-stride", type=int, default=1,
                        help="time-axis average pooling stride; 1 keeps full 1998 frames, 4 gives about 500 frames")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="optional hard cap after pooling; 0 disables")

    # ===== 患者级 episodic 元学习设置 =====
    parser.add_argument("--meta-forget-total", type=int, default=60, help="train患者内部用于forget池的患者数")
    parser.add_argument("--meta-forget-val", type=int, default=12, help="forget池中用于meta-val的患者数")
    parser.add_argument("--support-samples", type=int, default=32, help="每个患者在support中最多采样多少条")
    parser.add_argument("--query-samples", type=int, default=64, help="每个患者在query中最多采样多少条")
    parser.add_argument("--forget-support-patients", type=int, default=1, help="每个episode的forget-support患者数")
    parser.add_argument("--retain-support-patients", type=int, default=1, help="每个episode的retain-support患者数")
    parser.add_argument("--forget-query-patients", type=int, default=2, help="每个episode的forget-query患者数")
    parser.add_argument("--retain-query-patients", type=int, default=2, help="每个episode的retain-query患者数")
    parser.add_argument("--meta-body-train", type=int, default=1,
                        help="1=meta阶段继续训练主体; 0=只更新adapter，避免重新学习forget")
    parser.add_argument("--eval-retain-forget", type=int, default=1,
                        help="1=extra retain/forget/test acc/f1 eval per epoch, 0=val/test only")
    parser.add_argument("--split-eval-sample-cap", type=int, default=16,
                        help="max samples per patient for retain/forget eval; <=0 means full")
    parser.add_argument("--split-eval-batch-size", type=int, default=16,
                        help="batch size for retain/forget eval")
    args = parser.parse_args()

    # 用命令行覆盖实验开关
    EXPERIMENT_SWITCHES["use_cmvn"] = bool(args.use_cmvn)
    EXPERIMENT_SWITCHES["use_augment"] = bool(args.use_augment)
    EXPERIMENT_SWITCHES["use_label_smoothing"] = bool(args.use_label_smoothing)
    EXPERIMENT_SWITCHES["label_smoothing"] = float(args.label_smoothing)
    EXPERIMENT_SWITCHES["run_threshold_search"] = bool(args.run_threshold_search)
    EXPERIMENT_SWITCHES["threshold_metrics"] = [m.strip() for m in args.threshold_metrics.split(",") if m.strip()]
    EXPERIMENT_SWITCHES["noise_std"] = float(args.noise_std)
    EXPERIMENT_SWITCHES["time_mask_ratio"] = float(args.time_mask_ratio)
    EXPERIMENT_SWITCHES["freq_mask_ratio"] = float(args.freq_mask_ratio)
    EXPERIMENT_SWITCHES["temporal_stride"] = int(args.temporal_stride)
    EXPERIMENT_SWITCHES["max_frames"] = int(args.max_frames)
    if args.cache_root:
        EXPERIMENT_SWITCHES["temporal_stride"] = 1
        EXPERIMENT_SWITCHES["max_frames"] = 0

    print("[Experiment Switches]", EXPERIMENT_SWITCHES)

    lr_adapter = args.lr_adapter
    epochs = args.epochs
    seed_value = args.seed
    setup_seed(seed_value)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    num_lays = args.num_lays
    class_num = args.class_num

    if class_num == 2:
        weights = torch.FloatTensor([0.50, 0.50])
    elif class_num == 3:
        weights = torch.FloatTensor([0.20, 0.50, 0.30])
    elif class_num == 5:
        weights = torch.FloatTensor([0.05, 0.15, 0.10, 0.50, 0.20])
    else:
        raise ValueError("Unsupported class_num")

    model = EBranchformer(input_dim=240, output_dim=class_num, encoder_dim=128, num_blocks=num_lays,
                          cgmlp_linear_units=256, linear_units=256).to(device)
    amodel = EBranchformerwithAdapter(input_dim=240, output_dim=class_num, encoder_dim=128, num_blocks=num_lays,
                                      cgmlp_linear_units=256, linear_units=256).to(device)
    random_model = EBranchformerwithAdapter(input_dim=240, output_dim=class_num, encoder_dim=128, num_blocks=num_lays,
                                            cgmlp_linear_units=256, linear_units=256).to(device)
    random_model.eval()

    if args.cache_root:
        train_path = os.path.join(args.cache_root, "train_split_by_patient")
        val_path = os.path.join(args.cache_root, "validation")
        test_path = os.path.join(args.cache_root, "test")
        print("[Cache] enabled:", args.cache_root)
    else:
        train_path = TRAIN_SPLIT_DIR
        val_path = VAL_DIR
        test_path = TEST_DIR

    print("[Data Paths]")
    print("train_path:", train_path)
    print("val_path  :", val_path)
    print("test_path :", test_path)
    globals()["TRAIN_SPLIT_DIR"] = train_path

    val_dataset = dataset_for_dir(val_path)
    test_dataset = dataset_for_dir(test_path)
    if args.cache_root:
        train_dataset = CachedTrainAllDataset(train_path)
    else:
        train_dataset = TrainAllDataset(train_path)

    print("[Dataset Sizes]")
    print("train samples:", len(train_dataset))
    print("val samples  :", len(val_dataset))
    print("test samples :", len(test_dataset))

    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": bool(args.pin_memory) and device.type == "cuda",
    }
    if args.num_workers > 0:
        loader_kwargs.update({
            "persistent_workers": True,
            "prefetch_factor": 2,
        })

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=collate_fn,
        **loader_kwargs,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
        **loader_kwargs,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
        **loader_kwargs,
    )

    patient_splits = split_train_patients_for_meta(
        train_path,
        forget_total=args.meta_forget_total,
        meta_val_forget=args.meta_forget_val,
        seed=seed_value,
    )

    # 动态命名，避免二分类/五分类互相覆盖
    os.makedirs(args.log_dir, exist_ok=True)
    run_name = args.run_name.strip()
    if not run_name:
        run_name = (
            f"base_c{class_num}_s{args.temporal_stride}_f"
            f"{args.max_frames if args.max_frames > 0 else 'full'}"
            f"_e{args.pretrain_epochs}_b{args.train_batch_size}"
            f"_aug{int(args.use_augment)}_ls{int(args.use_label_smoothing)}"
            f"_meta{0 if args.pretrain_only else 1}_seed{args.seed}"
        )
    pretrain_save_path = args.pretrained_model
    if not pretrain_save_path:
        pretrain_save_path = os.path.join(args.log_dir, f"{run_name}_best.pth")
    savename = os.path.join(args.log_dir, f"{run_name}_meta_last.pth")
    bestname = os.path.join(args.log_dir, f"{run_name}_meta_best_s.pth")
    bestname_valf1 = os.path.join(args.log_dir, f"{run_name}_meta_best_valf1.pth")
    print(f"[Run Name] {run_name}", flush=True)
    print(f"[Pretrain Save] {pretrain_save_path}", flush=True)

    meta_train(
        model, amodel, random_model,
        train_dataloader, val_dataloader, test_dataloader,
        epochs, num_lays, weights,
        lr_adapter, bestname, savename, bestname_valf1, device,
        patient_splits,
        support_samples=args.support_samples,
        query_samples=args.query_samples,
        forget_support_patients=args.forget_support_patients,
        retain_support_patients=args.retain_support_patients,
        forget_query_patients=args.forget_query_patients,
        retain_query_patients=args.retain_query_patients,
        eval_retain_forget=bool(args.eval_retain_forget),
        split_eval_sample_cap=args.split_eval_sample_cap,
        split_eval_batch_size=args.split_eval_batch_size,
        pretrain_epochs=args.pretrain_epochs,
        skip_pretrain=bool(args.skip_pretrain),
        pretrained_model=args.pretrained_model,
        pretrain_save_path=pretrain_save_path,
        pretrain_only=bool(args.pretrain_only),
        meta_body_train=bool(args.meta_body_train),
    )

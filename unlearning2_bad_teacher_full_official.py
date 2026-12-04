#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BadTeacher-Full-Official baseline for patient-level unlearning.

Method only:
  - good teacher: frozen original model
  - bad teacher: frozen randomly initialized model
  - student: initialized from original model, full-parameter update
  - forget set: student mimics bad teacher
  - retain set: student mimics good teacher

This file intentionally does not include LoRA, Natural Impair, Uniform-KL,
Repair Branch, PCGrad, Fisher-Anchor, or representation-level constraints.
Only the project data loading / evaluation / CSV protocol is reused so that
the baseline is comparable with the existing main tables.
"""

import os
import csv
import copy
import time
import uuid
import random
import itertools
from datetime import datetime
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

from utils import *
from ebranchformer import *
from data.process_data.extract_fbank_feature import *
from data.process_data.cached_feature_dataset import (
    CACHE_FILE,
    CachedNPZDataset,
    CachedTrainAllDataset,
    CachedTrainDataset,
)


BASE_MODEL_PATH = os.environ.get(
    "BASE_MODEL_PATH",
    "./log1/base_c2_cache_s4_pre10_meta15_b16_0531_paper_best.pth",
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(BASE_DIR, "data", "all_data_cache_s4"))
TRAIN_SPLIT_DIR = os.path.join(DATA_ROOT, "train_split_by_patient")
VAL_DIR = os.path.join(DATA_ROOT, "validation")
TEST_DIR = os.path.join(DATA_ROOT, "test")
TEMPORAL_STRIDE = int(os.environ.get("TEMPORAL_STRIDE", "1"))
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "0"))


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def unique_path(path: str) -> str:
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    k = 2
    while os.path.exists(f"{root}_v{k}{ext}"):
        k += 1
    return f"{root}_v{k}{ext}"


def new_run_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]


def make_artifact_dir(model_path: str, subdir: str = "artifacts") -> str:
    base = os.path.dirname(model_path) if model_path else "./log1"
    out = os.path.join(base, subdir)
    ensure_dir(out)
    return out


def sync_cuda_if_needed(device) -> None:
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def dataset_for_dir(root_dir: str):
    if os.path.exists(os.path.join(root_dir, CACHE_FILE)):
        return CachedNPZDataset(root_dir)
    return PSGDataset(root_dir)


def train_all_dataset_for_root(root_dir: str):
    patient_dirs = [
        d for d in os.listdir(root_dir)
        if os.path.exists(os.path.join(root_dir, d, CACHE_FILE))
    ]
    if patient_dirs:
        return CachedTrainAllDataset(root_dir)
    return TrainAllDataset(root_dir)


def train_dataset_for_patient(root_dir: str, patient_id: str, include: bool = False):
    if os.path.exists(os.path.join(root_dir, patient_id, CACHE_FILE)):
        return CachedTrainDataset(root_dir, patient_id, include=include)
    return TrainDataset(root_dir, patient_id, include=include)


def maybe_cap_dataset(dataset, max_samples: int):
    if max_samples is None or int(max_samples) <= 0:
        return dataset
    n = min(len(dataset), int(max_samples))
    return Subset(dataset, list(range(n)))


def load_base_model(path: str, class_num: int, num_layers: int, device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {path}")

    has_adapter = any(".adapter." in k or k.startswith("adapter.") for k in state.keys())
    model_cls = EBranchformerwithAdapter if has_adapter else EBranchformer
    model = model_cls(
        input_dim=240,
        output_dim=class_num,
        encoder_dim=128,
        num_blocks=num_layers,
        cgmlp_linear_units=256,
        linear_units=256,
    ).to(device)

    missing, unexpected = model.load_state_dict(state, strict=False)
    unexpected = [k for k in unexpected if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        print(f"[Load Base] strict=False missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
        if missing:
            print(f"[Load Base] missing head: {missing[:20]}", flush=True)
        if unexpected:
            print(f"[Load Base] unexpected head: {unexpected[:20]}", flush=True)
    print(f"[Load Base] path={path}", flush=True)
    print(f"[Load Base] model_type={model_cls.__name__}", flush=True)
    return model


def reinitialize_model_for_bad_teacher(model: torch.nn.Module, seed: int):
    """Create an incompetent teacher by resetting parameters of the copied model."""
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    for module in model.modules():
        if hasattr(module, "reset_parameters"):
            try:
                module.reset_parameters()
            except Exception:
                pass

    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    return model


def _to_padded_batch(wavs, device):
    tensors = []
    for w in wavs:
        if isinstance(w, torch.Tensor):
            tensors.append(w.detach().to(device=device, dtype=torch.float32))
        else:
            arr = np.array(w, dtype=np.float32, copy=True)
            tensors.append(torch.from_numpy(arr).to(device=device, non_blocking=True))

    lengths = torch.IntTensor([t.shape[0] for t in tensors]).to(device)
    padded = pad_sequence(tensors, batch_first=True)

    if TEMPORAL_STRIDE > 1:
        padded = F.avg_pool1d(
            padded.transpose(1, 2),
            kernel_size=TEMPORAL_STRIDE,
            stride=TEMPORAL_STRIDE,
            ceil_mode=True,
        ).transpose(1, 2)
        lengths = torch.div(lengths + TEMPORAL_STRIDE - 1, TEMPORAL_STRIDE, rounding_mode="floor")

    if MAX_FRAMES > 0 and padded.size(1) > MAX_FRAMES:
        padded = padded[:, :MAX_FRAMES, :]
        lengths = torch.clamp(lengths, max=MAX_FRAMES)

    return padded, lengths


def teacher_to_student_kl(teacher_logits, student_logits, temperature: float = 4.0):
    """KL(p_teacher || p_student) with temperature scaling."""
    t = float(temperature)
    return F.kl_div(
        F.log_softmax(student_logits / t, dim=1),
        F.softmax(teacher_logits / t, dim=1),
        reduction="batchmean",
    ) * (t * t)


def count_student_parameters(model: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = float(trainable) / float(total) if total > 0 else float("nan")
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_params_ratio": float(ratio),
        "trainable_params_ratio_pct": float(ratio * 100.0),
    }


def evaluate(model, dataloader, weights, class_num, device):
    model.eval()
    losses, y_true, y_pred = [], [], []
    weights = weights.to(device)

    with torch.no_grad():
        for wavs, labels, _, _ in dataloader:
            labels = convert_labels(labels, class_num)
            labels = torch.LongTensor(labels).to(device)
            feat, lengths = _to_padded_batch(wavs, device)

            logits = model(feat, lengths)
            probs = F.softmax(logits, dim=1)
            pred = probs.argmax(dim=1)

            ce = F.cross_entropy(logits, labels, reduction="none")
            pt = probs.gather(1, labels.unsqueeze(1)).squeeze(1).clamp_min(1e-8)
            loss = (weights[labels] * ((1.0 - pt) ** 1.0) * ce).mean()

            losses.append(float(loss.detach().cpu().item()))
            y_true.extend(labels.detach().cpu().numpy())
            y_pred.extend(pred.detach().cpu().numpy())

    return (
        float(np.mean(losses)) if losses else float("nan"),
        float(accuracy_score(np.asarray(y_true), np.asarray(y_pred))),
        float(f1_score(np.asarray(y_true), np.asarray(y_pred), average="macro")),
    )


def collect_mia_scores(model, dataloader, class_num, device, score_type="neg_loss", max_samples: Optional[int] = 2000):
    model.eval()
    scores = []
    n_seen = 0

    with torch.no_grad():
        for wavs, labels, _, _ in dataloader:
            labels = convert_labels(labels, class_num)
            labels = torch.LongTensor(labels).to(device)
            feat, lengths = _to_padded_batch(wavs, device)

            logits = model(feat, lengths)
            probs = F.softmax(logits, dim=1)

            if score_type == "neg_loss":
                ce = F.cross_entropy(logits, labels, reduction="none")
                score = -ce
            elif score_type == "max_conf":
                score = probs.max(dim=1).values
            elif score_type == "neg_entropy":
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
                score = -ent
            else:
                raise ValueError(f"Unsupported score_type: {score_type}")

            s_np = score.detach().cpu().numpy().astype(np.float32)
            scores.append(s_np)
            n_seen += len(s_np)
            if max_samples is not None and n_seen >= max_samples:
                break

    if not scores:
        return np.zeros((0,), dtype=np.float32)

    out = np.concatenate(scores, axis=0)
    if max_samples is not None and len(out) > max_samples:
        out = out[:max_samples]
    return out


def mia_auc(model, member_loader, nonmember_loader, class_num, device, score_type="neg_loss",
            max_samples: Optional[int] = 2000, balance: bool = True) -> float:
    s_m = collect_mia_scores(model, member_loader, class_num, device, score_type, max_samples)
    s_n = collect_mia_scores(model, nonmember_loader, class_num, device, score_type, max_samples)

    if s_m.size == 0 or s_n.size == 0:
        return float("nan")

    if balance:
        n = min(len(s_m), len(s_n))
        s_m, s_n = s_m[:n], s_n[:n]

    y = np.concatenate([np.ones_like(s_m, dtype=np.int32), np.zeros_like(s_n, dtype=np.int32)])
    s = np.concatenate([s_m, s_n], axis=0)

    try:
        return float(roc_auc_score(y, s))
    except Exception:
        return float("nan")


def collect_max_conf(model, dataloader, class_num, device, max_samples: Optional[int] = 2000):
    return collect_mia_scores(model, dataloader, class_num, device, score_type="max_conf", max_samples=max_samples)


def confidence_table(retain_conf, forget_conf, test_conf):
    def stat(x):
        if x.size == 0:
            return float("nan"), float("nan")
        return float(x.mean()), float(x.max())

    return {"Retain": stat(retain_conf), "Forget": stat(forget_conf), "Test": stat(test_conf)}


def print_conf_table(title: str, tab: dict):
    print(f"[{title}] mean/max confidence", flush=True)
    print("    set       mean_conf   max_conf", flush=True)
    for k in ["Retain", "Forget", "Test"]:
        mean_c, max_c = tab[k]
        print(f"    {k:<8}  {mean_c:>9.4f}  {max_c:>8.4f}", flush=True)
    print("", flush=True)


def save_dict_csv(csv_path: str, row: dict):
    ensure_dir(os.path.dirname(csv_path))
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def append_dict_csv(csv_path: str, row: dict):
    ensure_dir(os.path.dirname(csv_path))
    need_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if need_header:
            writer.writeheader()
        writer.writerow(row)


def save_rows_csv(csv_path: str, rows: list, columns: list):
    ensure_dir(os.path.dirname(csv_path))
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def summarize_epoch_timing(rows: list):
    if not rows:
        return {
            "executed_epochs": 0,
            "avg_epoch_time_s": float("nan"),
            "avg_epoch_train_time_s": float("nan"),
            "avg_epoch_eval_time_s": float("nan"),
        }
    return {
        "executed_epochs": len(rows),
        "avg_epoch_time_s": float(np.mean([x["epoch_total_time_s"] for x in rows])),
        "avg_epoch_train_time_s": float(np.mean([x["epoch_train_time_s"] for x in rows])),
        "avg_epoch_eval_time_s": float(np.mean([x["epoch_eval_time_s"] for x in rows])),
    }


def save_acc_compare_table(csv_path: str, before: dict, after: dict):
    rows = []
    for k in ["retain_acc", "forget_acc", "test_acc"]:
        b = float(before.get(k, float("nan")))
        a = float(after.get(k, float("nan")))
        rows.append({"metric": k, "before": b, "after": a, "delta_after_minus_before": a - b})
    save_rows_csv(csv_path, rows, ["metric", "before", "after", "delta_after_minus_before"])


def plot_metrics_curves(path: str, rows: list):
    if plt is None:
        return
    xs = [r["epoch"] for r in rows if isinstance(r.get("epoch"), int)]
    if not xs:
        return

    fig, ax = plt.subplots()
    for key in ["retain_acc", "forget_acc", "test_acc", "mia_auc"]:
        ys = [r.get(key, np.nan) for r in rows if isinstance(r.get("epoch"), int)]
        ax.plot(xs, ys, label=key)
    ax.set_xlabel("epoch")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="best")
    fig.tight_layout()
    ensure_dir(os.path.dirname(path))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def print_paper_summary(row: dict):
    print("\n========== Paper Metrics Summary ==========", flush=True)
    print(f"[Experiment] Method={row['method']} | idx={row['forget_index']} | patient={row['forget_patient']}", flush=True)
    print(f"[Retention]  ACC={row['retain_acc']:.4f}, F1={row['retain_f1']:.4f}", flush=True)
    print(f"[Forgetting] ACC={row['forget_acc']:.4f}, F1={row['forget_f1']:.4f}", flush=True)
    print(f"[General]    ACC={row['test_acc']:.4f}, F1={row['test_f1']:.4f}", flush=True)
    print(f"[Privacy]    MIA-AUC={row['mia_auc_after']:.4f}, MIA-Gap={row['mia_gap_after']:.4f}", flush=True)
    print(f"[Efficiency] Time={row['unlearning_time_s']:.2f}s, Params={row['trainable_params_ratio_pct']:.4f}%", flush=True)
    print("===========================================\n", flush=True)


def precheck_forward_once(model, dataloader, class_num, device, name: str):
    wavs, labels, _, _ = next(iter(dataloader))
    labels = convert_labels(labels, class_num)
    labels = torch.LongTensor(labels).to(device)
    feat, lengths = _to_padded_batch(wavs, device)
    with torch.no_grad():
        logits = model(feat, lengths)
    print(f"[Precheck] {name}: features={tuple(feat.shape)}, logits={tuple(logits.shape)}", flush=True)


def evaluate_full(model, retain_loader, forget_loader, test_loader, weights, class_num, device, mia_max_samples, conf_max_samples):
    _, retain_acc, retain_f1 = evaluate(model, retain_loader, weights, class_num, device)
    _, forget_acc, forget_f1 = evaluate(model, forget_loader, weights, class_num, device)
    _, test_acc, test_f1 = evaluate(model, test_loader, weights, class_num, device)
    mia = mia_auc(model, forget_loader, test_loader, class_num, device, score_type="neg_loss",
                  max_samples=mia_max_samples, balance=True)

    retain_conf = collect_max_conf(model, retain_loader, class_num, device, max_samples=conf_max_samples)
    forget_conf = collect_max_conf(model, forget_loader, class_num, device, max_samples=conf_max_samples)
    test_conf = collect_max_conf(model, test_loader, class_num, device, max_samples=conf_max_samples)
    tab = confidence_table(retain_conf, forget_conf, test_conf)

    return {
        "retain_acc": float(retain_acc),
        "retain_f1": float(retain_f1),
        "forget_acc": float(forget_acc),
        "forget_f1": float(forget_f1),
        "test_acc": float(test_acc),
        "test_f1": float(test_f1),
        "mia_auc": float(mia),
        "retain_mean_conf": tab["Retain"][0],
        "retain_max_conf": tab["Retain"][1],
        "forget_mean_conf": tab["Forget"][0],
        "forget_max_conf": tab["Forget"][1],
        "test_mean_conf": tab["Test"][0],
        "test_max_conf": tab["Test"][1],
    }


def run_bad_teacher_official(
    student,
    good_teacher,
    bad_teacher,
    train_forget_loader,
    train_retain_loader,
    forget_loader,
    retain_loader,
    test_loader,
    epochs,
    optimizer,
    weights,
    class_num,
    best_path,
    last_path,
    device,
    eval_every,
    mia_max_samples,
    conf_max_samples,
    retain_floor,
):
    temperature = env_float("BADTEACHER_T", 4.0)
    lam_forget = env_float("BADTEACHER_LAM_FORGET", 1.0)
    alpha_retain = env_float("BADTEACHER_ALPHA_KD", 1.0)
    gamma_ce = env_float("BADTEACHER_GAMMA_CE", 0.0)
    retain_steps_per_epoch = env_int("BADTEACHER_RETAIN_BATCHES_PER_EPOCH", 0)
    select_mode = os.environ.get("BADTEACHER_SELECT", "last").strip().lower()

    if select_mode not in {"last", "best_s", "best", "best_gap"}:
        print(f"[BadTeacher] unknown BADTEACHER_SELECT={select_mode}; fallback to last", flush=True)
        select_mode = "last"

    good_teacher.eval()
    bad_teacher.eval()
    for p in good_teacher.parameters():
        p.requires_grad = False
    for p in bad_teacher.parameters():
        p.requires_grad = False

    print(
        "[BadTeacher-Official Config] "
        f"epochs={epochs}, T={temperature}, lam_forget={lam_forget}, "
        f"alpha_retain={alpha_retain}, gamma_ce={gamma_ce}, "
        f"retain_steps_per_epoch={retain_steps_per_epoch}, select={select_mode}, "
        "full_parameter=True, lora=False, natural_impair=False, repair=False, pcgrad=False, fisher=False",
        flush=True,
    )

    metrics_history = []
    timing_history = []
    cumulative_time = 0.0
    best_s = -1e9
    best_gap = 1e9
    best_gap_path = best_path.replace(".pth", "_bestgap.pth")

    before = evaluate_full(
        student, retain_loader, forget_loader, test_loader, weights, class_num, device,
        mia_max_samples=mia_max_samples,
        conf_max_samples=conf_max_samples,
    )
    before["epoch"] = 0
    before["s"] = ""
    metrics_history.append(before.copy())
    print_conf_table("Before-Metrics", {
        "Retain": (before["retain_mean_conf"], before["retain_max_conf"]),
        "Forget": (before["forget_mean_conf"], before["forget_max_conf"]),
        "Test": (before["test_mean_conf"], before["test_max_conf"]),
    })
    print(
        f"[Before] retain_acc={before['retain_acc']:.4f}, retain_f1={before['retain_f1']:.4f}, "
        f"forget_acc={before['forget_acc']:.4f}, forget_f1={before['forget_f1']:.4f}, "
        f"test_acc={before['test_acc']:.4f}, test_f1={before['test_f1']:.4f}, "
        f"mia_auc={before['mia_auc']:.4f}",
        flush=True,
    )

    retain_iter = itertools.cycle(train_retain_loader)
    if retain_steps_per_epoch <= 0:
        retain_steps_per_epoch = max(1, len(train_forget_loader))

    for epoch in range(1, int(epochs) + 1):
        sync_cuda_if_needed(device)
        start = time.perf_counter()
        student.train()

        forget_losses = []
        retain_losses = []

        for wavs_f, _, _, _ in train_forget_loader:
            feat_f, len_f = _to_padded_batch(wavs_f, device)
            with torch.no_grad():
                logits_bad = bad_teacher(feat_f, len_f)
            logits_s = student(feat_f, len_f)
            loss_f = lam_forget * teacher_to_student_kl(logits_bad, logits_s, temperature)

            optimizer.zero_grad(set_to_none=True)
            loss_f.backward()
            torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, student.parameters()), 1.0)
            optimizer.step()
            forget_losses.append(float(loss_f.detach().cpu().item()))

        for _ in range(int(retain_steps_per_epoch)):
            batch_r = None
            for __try in range(3):
                try:
                    candidate = next(retain_iter)
                except StopIteration:
                    retain_iter = itertools.cycle(train_retain_loader)
                    candidate = next(retain_iter)

                if candidate is not None and hasattr(candidate, "__len__") and len(candidate) >= 4:
                    batch_r = candidate
                    break

                retain_iter = itertools.cycle(train_retain_loader)

            if batch_r is None:
                print("[Warn] skip one retain step because no valid retain batch was fetched.", flush=True)
                continue

            wavs_r, labels_r, _, _ = batch_r[:4]
            labels_r = convert_labels(labels_r, class_num)
            labels_r = torch.LongTensor(labels_r).to(device)
            feat_r, len_r = _to_padded_batch(wavs_r, device)

            with torch.no_grad():
                logits_good = good_teacher(feat_r, len_r)
            logits_s = student(feat_r, len_r)
            loss_kd = teacher_to_student_kl(logits_good, logits_s, temperature)
            loss_ce = F.cross_entropy(logits_s, labels_r)
            loss_r = alpha_retain * loss_kd + gamma_ce * loss_ce

            optimizer.zero_grad(set_to_none=True)
            loss_r.backward()
            torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, student.parameters()), 1.0)
            optimizer.step()
            retain_losses.append(float(loss_r.detach().cpu().item()))

        sync_cuda_if_needed(device)
        train_time = time.perf_counter() - start

        do_eval = (epoch % int(eval_every) == 0) or (epoch == int(epochs))
        if do_eval:
            eval_start = time.perf_counter()
            row = evaluate_full(
                student, retain_loader, forget_loader, test_loader, weights, class_num, device,
                mia_max_samples=mia_max_samples,
                conf_max_samples=conf_max_samples,
            )
            sync_cuda_if_needed(device)
            eval_time = time.perf_counter() - eval_start

            row["epoch"] = int(epoch)
            row["s"] = float((1.0 - row["forget_acc"]) + row["retain_acc"] + row["test_acc"])
            row["loss_forget"] = float(np.mean(forget_losses)) if forget_losses else 0.0
            row["loss_retain"] = float(np.mean(retain_losses)) if retain_losses else 0.0

            gap = abs(float(row["mia_auc"]) - 0.5)
            if row["retain_acc"] >= retain_floor and gap < best_gap:
                best_gap = gap
                torch.save(student.state_dict(), best_gap_path)
                print(f"[Save] best_gap={best_gap:.4f} -> {best_gap_path}", flush=True)

            if row["s"] > best_s:
                best_s = float(row["s"])
                torch.save(student.state_dict(), best_path)
        else:
            eval_time = 0.0
            row = {
                "epoch": int(epoch),
                "retain_acc": "",
                "retain_f1": "",
                "forget_acc": "",
                "forget_f1": "",
                "test_acc": "",
                "test_f1": "",
                "mia_auc": "",
                "s": "",
                "loss_forget": float(np.mean(forget_losses)) if forget_losses else 0.0,
                "loss_retain": float(np.mean(retain_losses)) if retain_losses else 0.0,
            }

        total_time = float(train_time + eval_time)
        cumulative_time += total_time
        row["epoch_train_time_s"] = float(train_time)
        row["epoch_eval_time_s"] = float(eval_time)
        row["epoch_total_time_s"] = float(total_time)
        row["cumulative_epoch_time_s"] = float(cumulative_time)
        row["did_full_eval"] = int(do_eval)
        metrics_history.append(row)

        timing_history.append({
            "epoch": int(epoch),
            "did_full_eval": int(do_eval),
            "epoch_train_time_s": float(train_time),
            "epoch_eval_time_s": float(eval_time),
            "epoch_total_time_s": float(total_time),
            "cumulative_epoch_time_s": float(cumulative_time),
        })

        if do_eval:
            print(
                f"[Epoch {epoch}/{epochs}] "
                f"retain_acc={row['retain_acc']:.4f}, retain_f1={row['retain_f1']:.4f}, "
                f"forget_acc={row['forget_acc']:.4f}, forget_f1={row['forget_f1']:.4f}, "
                f"test_acc={row['test_acc']:.4f}, test_f1={row['test_f1']:.4f}, "
                f"mia_auc={row['mia_auc']:.4f}, "
                f"loss_forget={row['loss_forget']:.4f}, loss_retain={row['loss_retain']:.4f}, "
                f"time={total_time:.2f}s",
                flush=True,
            )
        else:
            print(
                f"[Epoch {epoch}/{epochs}] train only | "
                f"loss_forget={row['loss_forget']:.4f}, loss_retain={row['loss_retain']:.4f}, "
                f"time={total_time:.2f}s",
                flush=True,
            )

    torch.save(student.state_dict(), last_path)
    print(f"[Save] last -> {last_path}", flush=True)

    if select_mode in {"best_s", "best"} and os.path.exists(best_path):
        selected_path = best_path
    elif select_mode == "best_gap" and os.path.exists(best_gap_path):
        selected_path = best_gap_path
    else:
        selected_path = last_path

    print(f"[BadTeacher Select] {select_mode} -> {selected_path}", flush=True)
    return metrics_history, timing_history, before, selected_path


def main():
    seed = env_int("UNLEARN_SEED", 42)
    setup_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device, flush=True)

    class_num = env_int("UNLEARN_CLASS_NUM", 2)
    num_layers = env_int("UNLEARN_NUM_LAYERS", 6)
    if class_num == 2:
        weights = torch.FloatTensor([0.50, 0.50])
    elif class_num == 3:
        weights = torch.FloatTensor([0.20, 0.50, 0.30])
    elif class_num == 5:
        weights = torch.FloatTensor([0.05, 0.15, 0.10, 0.50, 0.20])
    else:
        raise ValueError(f"Unsupported class_num={class_num}")

    epochs = env_int("UNLEARN_EPOCHS", env_int("BADTEACHER_EPOCHS", 150))
    forget_index = env_int("UNLEARN_FORGET_INDEX", 0)
    method_name = os.environ.get("UNLEARN_METHOD", "BadTeacher-Full-Official").strip() or "BadTeacher-Full-Official"

    batch_size = env_int("UNLEARN_BATCH_SIZE", 2)
    eval_batch_size = env_int("UNLEARN_EVAL_BATCH_SIZE", 16)
    num_workers = env_int("UNLEARN_NUM_WORKERS", 0)
    pin_memory = env_bool("UNLEARN_PIN_MEMORY", False)
    eval_sample_cap = env_int("UNLEARN_EVAL_SAMPLE_CAP", 1000)
    lr = env_float("UNLEARN_LR", 2e-6)
    eval_every = max(1, env_int("UNLEARN_EVAL_EVERY", 2))
    retain_floor = env_float("UNLEARN_RETAIN_FLOOR", 0.80)
    mia_max_samples = env_int("UNLEARN_MIA_MAX_SAMPLES", 1000)
    conf_max_samples = env_int("UNLEARN_CONF_MAX_SAMPLES", 1000)

    train_path = TRAIN_SPLIT_DIR
    test_path = TEST_DIR

    test_dataset = dataset_for_dir(test_path)

    patients = np.array(sorted(
        d for d in os.listdir(train_path)
        if os.path.isdir(os.path.join(train_path, d))
    ))
    if len(patients) == 0:
        raise RuntimeError(f"No patients found in {train_path}")

    forget_patient = str(patients[forget_index % len(patients)])
    print(f"forget patient: {forget_patient}", flush=True)

    test_loader = DataLoader(
        maybe_cap_dataset(test_dataset, eval_sample_cap),
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    student = load_base_model(BASE_MODEL_PATH, class_num, num_layers, device)
    for p in student.parameters():
        p.requires_grad = True

    good_teacher = copy.deepcopy(student).to(device)
    good_teacher.eval()
    for p in good_teacher.parameters():
        p.requires_grad = False

    bad_seed = env_int("BADTEACHER_BAD_SEED", 123)
    bad_teacher = copy.deepcopy(student).to(device)
    reinitialize_model_for_bad_teacher(bad_teacher, bad_seed)
    bad_teacher.eval()
    for p in bad_teacher.parameters():
        p.requires_grad = False

    print(
        "[BadTeacher-Official] good_teacher=original frozen; bad_teacher=random frozen; "
        "student=original full-parameter; CE default is 0 unless BADTEACHER_GAMMA_CE is set.",
        flush=True,
    )

    exp_name = os.environ.get("UNLEARN_RUN_NAME", "").strip()
    if not exp_name:
        exp_name = f"idx{forget_index}_bad_teacher_full_official_gpu{os.environ.get('CUDA_VISIBLE_DEVICES', 'x')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    best_path = f"./log1/{exp_name}_best.pth"
    last_path = f"./log1/{exp_name}_last.pth"
    artifact_dir = make_artifact_dir(best_path, "artifacts")
    run_tag = new_run_tag()

    param_stats = count_student_parameters(student)
    print(
        "[Parameter Efficiency] "
        f"trainable={param_stats['trainable_params']:,} / total={param_stats['total_params']:,} | "
        f"ratio={param_stats['trainable_params_ratio_pct']:.4f}%",
        flush=True,
    )
    print(
        "[Unlearn Config] "
        f"method={method_name}, forget_index={forget_index}, forget_patient={forget_patient}, "
        f"epochs={epochs}, lr={lr}, batch={batch_size}, eval_batch={eval_batch_size}, "
        f"eval_cap={eval_sample_cap}, eval_every={eval_every}, retain_floor={retain_floor}, "
        f"mia_samples={mia_max_samples}, conf_samples={conf_max_samples}",
        flush=True,
    )

    forget_dataset = dataset_for_dir(os.path.join(train_path, forget_patient))
    forget_eval_dataset = maybe_cap_dataset(forget_dataset, eval_sample_cap)
    train_forget_loader = DataLoader(
        forget_dataset,
        batch_size=batch_size,
        sampler=get_balanced_sampler(forget_dataset),
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    forget_loader = DataLoader(
        forget_eval_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    retain_dataset = train_dataset_for_patient(train_path, forget_patient, include=False)
    retain_eval_dataset = maybe_cap_dataset(retain_dataset, eval_sample_cap)
    train_retain_loader = DataLoader(
        retain_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    retain_loader = DataLoader(
        retain_eval_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    if env_bool("UNLEARN_PRECHECK_ONLY", False):
        precheck_forward_once(student, forget_loader, class_num, device, "forget")
        precheck_forward_once(student, retain_loader, class_num, device, "retain")
        precheck_forward_once(student, test_loader, class_num, device, "test")
        return

    before_acc = {
        "retain_acc": evaluate(student, retain_loader, weights, class_num, device)[1],
        "forget_acc": evaluate(student, forget_loader, weights, class_num, device)[1],
        "test_acc": evaluate(student, test_loader, weights, class_num, device)[1],
    }

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, student.parameters()), lr=lr)

    sync_cuda_if_needed(device)
    unlearn_start = time.perf_counter()
    metrics_history, timing_history, before, selected_path = run_bad_teacher_official(
        student,
        good_teacher,
        bad_teacher,
        train_forget_loader,
        train_retain_loader,
        forget_loader,
        retain_loader,
        test_loader,
        epochs,
        optimizer,
        weights,
        class_num,
        best_path,
        last_path,
        device,
        eval_every,
        mia_max_samples,
        conf_max_samples,
        retain_floor,
    )
    sync_cuda_if_needed(device)
    unlearn_time = time.perf_counter() - unlearn_start

    student.load_state_dict(torch.load(selected_path, map_location=device))
    final = evaluate_full(
        student, retain_loader, forget_loader, test_loader, weights, class_num, device,
        mia_max_samples=mia_max_samples,
        conf_max_samples=conf_max_samples,
    )

    before_mia = float(before["mia_auc"])
    final_mia = float(final["mia_auc"])
    timing_summary = summarize_epoch_timing(timing_history)

    paper_metrics = {
        "method": method_name,
        "forget_index": int(forget_index),
        "run_name": exp_name,
        "forget_patient": str(forget_patient),
        "retain_acc": float(final["retain_acc"]),
        "retain_f1": float(final["retain_f1"]),
        "forget_acc": float(final["forget_acc"]),
        "forget_f1": float(final["forget_f1"]),
        "test_acc": float(final["test_acc"]),
        "test_f1": float(final["test_f1"]),
        "mia_auc_before": float(before_mia),
        "mia_auc_after": float(final_mia),
        "delta_mia_auc": float(final_mia - before_mia),
        "mia_gap_before": float(abs(before_mia - 0.5)),
        "mia_gap_after": float(abs(final_mia - 0.5)),
        "delta_mia_gap": float(abs(final_mia - 0.5) - abs(before_mia - 0.5)),
        "unlearning_time_s": float(unlearn_time),
        "executed_epochs": int(timing_summary["executed_epochs"]),
        "avg_epoch_time_s": float(timing_summary["avg_epoch_time_s"]),
        "avg_epoch_train_time_s": float(timing_summary["avg_epoch_train_time_s"]),
        "avg_epoch_eval_time_s": float(timing_summary["avg_epoch_eval_time_s"]),
        "trainable_params": int(param_stats["trainable_params"]),
        "total_params": int(param_stats["total_params"]),
        "trainable_params_ratio": float(param_stats["trainable_params_ratio"]),
        "trainable_params_ratio_pct": float(param_stats["trainable_params_ratio_pct"]),
        "retain_acc_before": float(before_acc["retain_acc"]),
        "retain_acc_after": float(final["retain_acc"]),
        "delta_retain_acc": float(final["retain_acc"] - before_acc["retain_acc"]),
        "selected_checkpoint": str(selected_path),
        "select_mode": os.environ.get("BADTEACHER_SELECT", "last").strip().lower(),
        "bad_teacher_seed": int(bad_seed),
        "badteacher_gamma_ce": float(env_float("BADTEACHER_GAMMA_CE", 0.0)),
    }

    for row in metrics_history:
        row.setdefault("method", method_name)
        row.setdefault("forget_index", int(forget_index))
        row.setdefault("forget_patient", str(forget_patient))
        row.setdefault("run_name", exp_name)

    final_row = final.copy()
    final_row.update({
        "method": method_name,
        "forget_index": int(forget_index),
        "forget_patient": str(forget_patient),
        "run_name": exp_name,
        "epoch": "selected",
        "mia_auc_before": paper_metrics["mia_auc_before"],
        "delta_mia_auc": paper_metrics["delta_mia_auc"],
        "mia_gap_before": paper_metrics["mia_gap_before"],
        "mia_gap_after": paper_metrics["mia_gap_after"],
        "delta_mia_gap": paper_metrics["delta_mia_gap"],
        "unlearning_time_s": paper_metrics["unlearning_time_s"],
        "trainable_params": paper_metrics["trainable_params"],
        "total_params": paper_metrics["total_params"],
        "trainable_params_ratio": paper_metrics["trainable_params_ratio"],
        "trainable_params_ratio_pct": paper_metrics["trainable_params_ratio_pct"],
        "retain_acc_before": paper_metrics["retain_acc_before"],
        "retain_acc_after": paper_metrics["retain_acc_after"],
        "delta_retain_acc": paper_metrics["delta_retain_acc"],
    })
    metrics_history.append(final_row)

    metrics_columns = [
        "method", "forget_index", "forget_patient", "run_name", "epoch",
        "did_full_eval", "epoch_train_time_s", "epoch_eval_time_s", "epoch_total_time_s", "cumulative_epoch_time_s",
        "loss_forget", "loss_retain",
        "retain_acc", "retain_f1", "forget_acc", "forget_f1", "test_acc", "test_f1", "s", "mia_auc",
        "mia_auc_before", "delta_mia_auc", "mia_gap_before", "mia_gap_after", "delta_mia_gap",
        "unlearning_time_s", "trainable_params", "total_params", "trainable_params_ratio", "trainable_params_ratio_pct",
        "retain_acc_before", "retain_acc_after", "delta_retain_acc",
        "retain_mean_conf", "retain_max_conf", "forget_mean_conf", "forget_max_conf", "test_mean_conf", "test_max_conf",
    ]
    timing_columns = [
        "epoch", "did_full_eval", "epoch_train_time_s", "epoch_eval_time_s",
        "epoch_total_time_s", "cumulative_epoch_time_s",
    ]

    metrics_csv = unique_path(os.path.join(artifact_dir, f"{exp_name}_{run_tag}_metrics.csv"))
    timing_csv = unique_path(os.path.join(artifact_dir, f"{exp_name}_{run_tag}_epoch_timing.csv"))
    paper_csv = unique_path(os.path.join(artifact_dir, f"{exp_name}_{run_tag}_paper_metrics_summary.csv"))
    acc_csv = unique_path(os.path.join(artifact_dir, f"2分类data{forget_index}_acc_compare_{run_tag}.csv"))
    metrics_png = unique_path(os.path.join(artifact_dir, f"{exp_name}_{run_tag}_metrics.png"))

    save_rows_csv(metrics_csv, metrics_history, metrics_columns)
    save_rows_csv(timing_csv, timing_history, timing_columns)
    save_dict_csv(paper_csv, paper_metrics)
    save_acc_compare_table(acc_csv, before_acc, {
        "retain_acc": float(final["retain_acc"]),
        "forget_acc": float(final["forget_acc"]),
        "test_acc": float(final["test_acc"]),
    })
    plot_metrics_curves(metrics_png, metrics_history)

    print(f"[Saved] metrics_csv -> {metrics_csv}", flush=True)
    print(f"[Saved] epoch_timing_csv -> {timing_csv}", flush=True)
    print(f"[Saved] paper_metrics_summary -> {paper_csv}", flush=True)
    print(f"[Saved] acc_compare_csv -> {acc_csv}", flush=True)

    summary_csv = os.environ.get("UNLEARN_SUMMARY_CSV", "").strip()
    if summary_csv:
        append_dict_csv(summary_csv, paper_metrics)
        print(f"[Saved] summary_csv_append -> {summary_csv}", flush=True)

    print_paper_summary(paper_metrics)


if __name__ == "__main__":
    main()

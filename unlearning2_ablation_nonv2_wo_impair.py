#  Natural Impair–Repair（NIR）+ 表示层锚定/去相似化 + KD + Anchor
#
#  目标：在保持 retain/test 精度的同时，增强 forget 的遗忘效果。
#  关键思想：
#   1) forget：SpecAugment 输入扰动 + KL 到 Uniform（高熵遗忘）
#   2) retain：CE 保精度 + KD 到 teacher（遗忘前快照）
#   3) Anchor：限制 adapter 权重漂移
#   4) 表示层约束：retain 表示对齐 / forget 表示去相似化

import os
import copy
import itertools
import random
import sys
import csv
import time

from datetime import datetime
import uuid

from typing import Optional
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

from torch.nn import functional as F


# =========================
#  投影头（Projection Head）
#  目的：把表示约束放到一个可学习的‘缓冲空间’，避免直接在主干特征上‘硬拉硬拽’
#  典型结构：Linear -> ReLU -> Linear（可选 LayerNorm）
# =========================
class ProjectionHead(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 128, use_ln: bool = True):
        super().__init__()
        layers = [torch.nn.Linear(in_dim, hidden_dim), torch.nn.ReLU()]
        if use_ln:
            layers.append(torch.nn.LayerNorm(hidden_dim))
        layers.append(torch.nn.Linear(hidden_dim, out_dim))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D]
        return self.net(x)


# =========================
# 新增：LoRA（Low-Rank Adaptation）
# 目的：用“低秩增量”替代 Adapter 的大幅非线性改动，让遗忘更新更稳定、对 Retain 误伤更小。
# 说明：这里实现的是对 nn.Linear 的 LoRA 包装：y = Wx + (B(A(x)) * scaling)
# - W（原线性层）冻结不动
# - A/B 是可训练的低秩矩阵（参数量很小）
# =========================
class LoRALinear(torch.nn.Module):
    def __init__(self, base_linear: torch.nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base_linear, torch.nn.Linear):
            raise TypeError("LoRALinear 只能包装 nn.Linear")
        self.base = base_linear
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(r) if r > 0 else 1.0
        self.lora_dropout = torch.nn.Dropout(p=float(dropout)) if dropout and dropout > 0 else torch.nn.Identity()

        # 冻结原线性层参数
        for p in self.base.parameters():
            p.requires_grad = False

        # 低秩分支：A(in->r), B(r->out)
        if self.r > 0:
            self.lora_A = torch.nn.Linear(self.in_features, self.r, bias=False)
            self.lora_B = torch.nn.Linear(self.r, self.out_features, bias=False)

            # 确保 LoRA 参数与 base Linear 在同一 device / dtype（避免 CUDA/CPU 混用报错）
            dev = self.base.weight.device
            dt = self.base.weight.dtype
            self.lora_A.to(device=dev, dtype=dt)
            self.lora_B.to(device=dev, dtype=dt)

            # 初始化：A 用较标准的初始化，B 置零保证初始等价于原模型
            torch.nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
            torch.nn.init.zeros_(self.lora_B.weight)
        else:
            # r=0 等价不启用
            self.lora_A = None
            self.lora_B = None

    def forward(self, x):
        # 安全护栏：若 LoRA 参数 device/dtype 与 base 不一致，则对齐一次
        if self.r > 0 and (self.lora_A is not None) and (self.lora_B is not None):
            dev = self.base.weight.device
            dt = self.base.weight.dtype
            if self.lora_A.weight.device != dev or self.lora_A.weight.dtype != dt:
                self.lora_A.to(device=dev, dtype=dt)
            if self.lora_B.weight.device != dev or self.lora_B.weight.dtype != dt:
                self.lora_B.to(device=dev, dtype=dt)

        y = self.base(x)
        if self.r > 0 and (self.lora_A is not None) and (self.lora_B is not None):
            y = y + self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return y


def _get_parent_module(model: torch.nn.Module, full_name: str):
    """给定 'a.b.0.c' 这种名字，返回 (parent_module, child_attr_name)"""
    parts = full_name.split('.')
    parent = model
    for p in parts[:-1]:
        if p.isdigit():
            parent = parent[int(p)]
        else:
            parent = getattr(parent, p)
    return parent, parts[-1]


def inject_lora(model: torch.nn.Module,
                class_num: int,
                last_k: int = 2,
                r: int = 8,
                alpha: int = 16,
                dropout: float = 0.05,
                scope: str = "narrow",
                include_out_linear: bool = True,
                verbose: bool = True):
    """在最后 last_k 个 encoder block 的 Linear 上注入 LoRA，并额外覆盖输出层 Linear（若能识别）。

    设计意图：
    - 只改最后几层：更稳，retain 不容易崩
    - 输出层也加 LoRA：遗忘/对齐更“省参数”，不需要动整个分类器
    """
    # 1) 生成目标前缀：encoders.(n-last_k)...
    prefixes = []
    if hasattr(model, 'encoders'):
        try:
            n_blocks = len(model.encoders)
            start = max(0, n_blocks - int(last_k))
            prefixes = [f"encoders.{i}." for i in range(start, n_blocks)]
        except Exception:
            prefixes = []

    # 2) 收集需要替换的 Linear
    # 2) 收集需要替换的 Linear
    # scope：
    # - narrow(默认)：只对注意力投影(q/k/v/out)做 LoRA + 可选输出层 Linear
    # - full：最后 last_k 个 encoder block 内所有 Linear（更激进，retain 更容易波动）
    # - attn：最后 last_k 个 block 内所有包含"attn"的 Linear
    scope_l = str(scope).lower().strip()
    attn_keywords = (
        "attn.linear_q",
        "attn.linear_k",
        "attn.linear_v",
        "attn.linear_out",
    )

    to_replace = []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            if 'proj_head' in name:
                continue
            if 'adapter' in name.lower():
                # Adapter 不动：保持原训练好的 Adapter 结构，但本方案不再训练它
                continue
            # 只选最后 K 层 encoder 的 Linear
            if prefixes and any(name.startswith(pfx) for pfx in prefixes):
                # 收缩注入范围：默认只打在注意力投影层上
                if scope_l == "narrow":
                    if not any(k in name for k in attn_keywords):
                        continue
                elif scope_l == "attn":
                    if (".attn." not in name) and ("attn." not in name):
                        continue
                to_replace.append(name)

    # 3) 可选：识别输出层 Linear（out_features == class_num）并注入
    if include_out_linear:
        out_linear_name = None
        for name, m in model.named_modules():
            if isinstance(m, torch.nn.Linear) and (getattr(m, 'out_features', None) == int(class_num)):
                if 'proj_head' in name:
                    continue
                out_linear_name = name
        if out_linear_name and out_linear_name not in to_replace:
            to_replace.append(out_linear_name)

    # 4) 执行替换（注意：named_modules 遍历的是快照，所以先收集再替换）
    replaced = []
    for full_name in to_replace:
        parent, child = _get_parent_module(model, full_name)
        current = getattr(parent, child)
        if isinstance(current, LoRALinear):
            continue
        if not isinstance(current, torch.nn.Linear):
            continue
        setattr(parent, child, LoRALinear(current, r=r, alpha=alpha, dropout=dropout))
        replaced.append(full_name)

    if verbose:
        print(f"[LoRA] scope={scope_l}, include_out_linear={include_out_linear}")
        print(f"[LoRA] 注入完成：Linear->LoRALinear 替换数量 = {len(replaced)}")
        if len(replaced) > 0:
            preview = replaced[:15]
            print("[LoRA] 示例模块名:", preview, "..." if len(replaced) > 15 else "")

    return replaced


from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset

from utils import *
from ebranchformer import *
from data.process_data.extract_fbank_feature import *
from data.process_data.cached_feature_dataset import CACHE_FILE, CachedNPZDataset, CachedTrainAllDataset, \
    CachedTrainDataset

BASE_MODEL_PATH = os.environ.get("BASE_MODEL_PATH", "./log1/base_c2_cache_s4_pre10_meta15_b16_0531_paper_best.pth")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(BASE_DIR, "data", "all_data"))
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


def maybe_cap_dataset(dataset, max_samples: int):
    if max_samples is None or int(max_samples) <= 0:
        return dataset
    n = min(len(dataset), int(max_samples))
    return Subset(dataset, list(range(n)))


def load_base_model_for_unlearning(path: str, class_num: int, num_lays: int, device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {path}")

    state_keys = list(state.keys())
    has_adapter = any(".adapter." in k or k.startswith("adapter.") for k in state_keys)
    model_cls = EBranchformerwithAdapter if has_adapter else EBranchformer
    model = model_cls(
        input_dim=240, output_dim=class_num, encoder_dim=128,
        num_blocks=num_lays, cgmlp_linear_units=256, linear_units=256
    ).to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)

    if not has_adapter:
        unexpected = [k for k in unexpected if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        print(f"[Load Base] strict=False, missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            print("[Load Base] missing head:", missing[:20])
        if unexpected:
            print("[Load Base] unexpected head:", unexpected[:20])
    print(f"[Load Base] path={path}")
    print(f"[Load Base] model_type={model_cls.__name__}")
    return model


def dataset_for_dir(root_dir):
    if os.path.exists(os.path.join(root_dir, CACHE_FILE)):
        return CachedNPZDataset(root_dir)
    return PSGDataset(root_dir)


def train_all_dataset_for_root(root_dir):
    patient_dirs = [
        d for d in os.listdir(root_dir)
        if os.path.exists(os.path.join(root_dir, d, CACHE_FILE))
    ]
    if patient_dirs:
        return CachedTrainAllDataset(root_dir)
    return TrainAllDataset(root_dir)


def train_dataset_for_patient(root_dir, patient_id, include=False):
    if os.path.exists(os.path.join(root_dir, patient_id, CACHE_FILE)):
        return CachedTrainDataset(root_dir, patient_id, include=include)
    return TrainDataset(root_dir, patient_id, include=include)


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def new_run_tag() -> str:
    """生成一次运行的唯一标识（时间戳 + 随机后缀），用于避免覆盖输出文件。"""
    return datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]


def ensure_dir(path: str) -> None:
    """确保目录存在（用于服务器/无GUI环境保存图表）。"""
    if path and (not os.path.exists(path)):
        os.makedirs(path, exist_ok=True)


def unique_path(path: str) -> str:
    """若文件已存在，自动在文件名后追加 _v2/_v3... 避免覆盖。"""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    i = 2
    while os.path.exists(f"{root}_v{i}{ext}"):
        i += 1
    return f"{root}_v{i}{ext}"


def make_artifact_dir(bestsavename: str, subdir: str = "artifacts") -> str:
    """统一把所有图/表输出到同一个目录（通常是 ./log1/artifacts）。"""
    base = os.path.dirname(bestsavename) if bestsavename else "./log1"
    out_dir = os.path.join(base, subdir)
    ensure_dir(out_dir)
    return out_dir


def sync_cuda_if_needed(device) -> None:
    """GPU 计时前后同步 CUDA，避免异步执行导致耗时统计偏小。"""
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def count_student_parameters(model: torch.nn.Module) -> dict:
    """统计 Student Model 的参数效率；不统计冻结 Teacher。

    返回：
      - total_params：学生模型总参数量
      - trainable_params：实际参与遗忘更新的参数量
      - trainable_params_ratio：比例，范围 [0, 1]
      - trainable_params_ratio_pct：百分比，范围 [0, 100]
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = float(trainable_params) / float(total_params) if total_params > 0 else float("nan")
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_params_ratio": float(ratio),
        "trainable_params_ratio_pct": float(ratio * 100.0),
    }


def save_paper_metrics_summary(csv_path: str, metrics: dict) -> None:
    """保存一行式论文指标汇总表，便于后续横向比较不同方法。"""
    out_dir = os.path.dirname(csv_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)


def append_paper_metrics_summary(csv_path: str, metrics: dict) -> None:
    """Append one run to a cross-method summary CSV without changing training."""
    out_dir = os.path.dirname(csv_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    need_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        if need_header:
            writer.writeheader()
        writer.writerow(metrics)


def save_epoch_timing_csv(csv_path: str, epoch_timing_history: list,
                          method: str, forget_index: int, forget_patient: str) -> None:
    """保存每个 epoch 的耗时。

    说明：
      - epoch_train_time_s：仅参数更新阶段耗时。
      - epoch_eval_time_s：本轮完整评估耗时；若本轮按 eval_every 跳过评估，则为 0。
      - epoch_total_time_s：该 epoch 的墙钟总耗时，等于训练阶段与本轮评估阶段的总耗时。
      - cumulative_epoch_time_s：从第 1 个 epoch 开始累计的耗时。

    该函数只写日志，不参与损失计算、反向传播和参数更新。
    """
    out_dir = os.path.dirname(csv_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    columns = [
        "method", "forget_index", "forget_patient",
        "epoch", "did_full_eval",
        "epoch_train_time_s", "epoch_eval_time_s",
        "epoch_total_time_s", "cumulative_epoch_time_s",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in epoch_timing_history:
            out = {
                "method": method,
                "forget_index": int(forget_index),
                "forget_patient": str(forget_patient),
            }
            out.update(row)
            writer.writerow({k: out.get(k, "") for k in columns})


def summarize_epoch_timing(epoch_timing_history: list) -> dict:
    """汇总每个 epoch 的耗时，供论文结果表记录。"""
    if not epoch_timing_history:
        return {
            "executed_epochs": 0,
            "avg_epoch_time_s": float("nan"),
            "avg_epoch_train_time_s": float("nan"),
            "avg_epoch_eval_time_s": float("nan"),
        }

    return {
        "executed_epochs": int(len(epoch_timing_history)),
        "avg_epoch_time_s": float(np.mean([x["epoch_total_time_s"] for x in epoch_timing_history])),
        "avg_epoch_train_time_s": float(np.mean([x["epoch_train_time_s"] for x in epoch_timing_history])),
        "avg_epoch_eval_time_s": float(np.mean([x["epoch_eval_time_s"] for x in epoch_timing_history])),
    }


def print_paper_metrics_summary(metrics: dict) -> None:
    """在终端打印论文所需的核心指标。"""
    print("\n========== Paper Metrics Summary ==========", flush=True)
    print(
        f"[Experiment]   Method={metrics['method']}, "
        f"Forget Index={metrics['forget_index']}, "
        f"Forget Patient={metrics['forget_patient']}",
        flush=True,
    )
    print(
        f"[Retention]    Retain ACC={metrics['retain_acc']:.4f}, "
        f"F1={metrics['retain_f1']:.4f}",
        flush=True,
    )
    print(
        f"[Forgetting]   Forget ACC={metrics['forget_acc']:.4f}, "
        f"F1={metrics['forget_f1']:.4f}",
        flush=True,
    )
    print(
        f"[Generalize]   Test ACC={metrics['test_acc']:.4f}, "
        f"F1={metrics['test_f1']:.4f}",
        flush=True,
    )
    print(
        f"[Privacy]      MIA-AUC={metrics['mia_auc_after']:.4f}, "
        f"Delta MIA-AUC={metrics['delta_mia_auc']:+.4f}, "
        f"MIA-Gap={metrics['mia_gap_after']:.4f}",
        flush=True,
    )
    print(
        f"[Efficiency]   Time={metrics['unlearning_time_s']:.2f}s, "
        f"Avg Epoch Time={metrics['avg_epoch_time_s']:.2f}s, "
        f"Trainable Params Ratio={metrics['trainable_params_ratio_pct']:.4f}%",
        flush=True,
    )
    print(
        f"[Side Effect]  Delta Retain ACC={metrics['delta_retain_acc']:+.4f}",
        flush=True,
    )
    print("===========================================\n", flush=True)


def save_acc_compare_table(csv_path: str, png_path: str, before: dict, after: dict):
    """保存‘遗忘前 vs 遗忘后’精度对比表（庞涛论文风格：CSV + PNG表格图）。
    仅在 class_num==2 时调用（论文需求：二分类对比表）。
    """
    import csv
    import matplotlib.pyplot as plt

    rows = [
        ("retain_acc", float(before.get("retain_acc", float("nan"))), float(after.get("retain_acc", float("nan")))),
        ("forget_acc", float(before.get("forget_acc", float("nan"))), float(after.get("forget_acc", float("nan")))),
        ("test_acc", float(before.get("test_acc", float("nan"))), float(after.get("test_acc", float("nan")))),
    ]

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["指标", "遗忘前", "遗忘后", "变化Δ(后-前)"])
        for k, b, a in rows:
            w.writerow([k, round(b, 4), round(a, 4), round(a - b, 4)])

    col_labels = ["指标", "遗忘前", "遗忘后", "变化Δ(后-前)"]
    cell_text = [[k, f"{b:.4f}", f"{a:.4f}", f"{(a - b):+.4f}"] for k, b, a in rows]

    fig, ax = plt.subplots(figsize=(7.2, 1.8))
    ax.axis("off")
    tbl = ax.table(cellText=cell_text, colLabels=col_labels, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.0, 1.6)
    fig.tight_layout()
    fig.savefig(png_path, dpi=250)
    plt.close(fig)


def _to_padded_batch(wavs, device):
    """将变长特征列表转换为（padding后的张量，长度）."""
    # wavs: List[np.ndarray]，每个元素是变长特征 [T, D]（fbank）或 [T]
    tensors = []
    for w in wavs:
        if isinstance(w, torch.Tensor):
            tensors.append(w.detach().to(device=device, dtype=torch.float32))
        else:
            # Cached numpy/memmap slices can be read-only; copying avoids PyTorch/CUDA crashes.
            arr = np.array(w, dtype=np.float32, copy=True)
            tensors.append(torch.from_numpy(arr).to(device=device, non_blocking=True))
    lengths = torch.IntTensor([t.shape[0] for t in tensors]).to(device)
    padded = pad_sequence(tensors, batch_first=True)  # [B, T, D]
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


def spec_augment_fbank(x, lengths, time_mask_param=20, freq_mask_param=10, num_time_masks=2, num_freq_masks=2):
    """轻量级“自然扰动”模块：对 fbank 做 SpecAugment（时间遮挡/频带遮挡）。

    仅在 forget-batch 上使用，用“输入层扰动”来替代不自然的标签篡改，
    让遗忘过程更接近 NatMU 提倡的 natural unlearning 思路。
    """
    if x.dim() != 3:
        return x
    x = x.clone()
    B, T, D = x.shape
    for b in range(B):
        L = int(lengths[b].item())
        if L <= 1:
            continue

        # 时间遮挡（Time Mask）
        for _ in range(num_time_masks):
            max_w = min(time_mask_param, max(1, L // 2))
            w = random.randint(0, max_w)
            if w <= 0:
                continue
            t0 = random.randint(0, max(0, L - w))
            x[b, t0:t0 + w, :] = 0.0

        # 频带遮挡（Frequency Mask）
        for _ in range(num_freq_masks):
            max_f = min(freq_mask_param, max(1, D // 2))
            f = random.randint(0, max_f)
            if f <= 0:
                continue
            f0 = random.randint(0, max(0, D - f))
            x[b, :, f0:f0 + f] = 0.0
    return x


def asymmetric_forget_perturb_fbank(
        x,
        lengths,
        time_mask_param=30,
        freq_mask_param=12,
        num_time_masks=2,
        num_freq_masks=2,
        noise_std=0.0):
    """
    非对称输入扰动：
    - Retain 分支保持干净
    - Forget 分支使用更强一点的 SpecAugment
    - 默认不加高斯噪声，避免一上来就把输入分布破坏得太厉害
    """
    x_aug = spec_augment_fbank(
        x,
        lengths,
        time_mask_param=time_mask_param,
        freq_mask_param=freq_mask_param,
        num_time_masks=num_time_masks,
        num_freq_masks=num_freq_masks,
    )
    if noise_std > 0:
        x_aug = x_aug + torch.randn_like(x_aug) * noise_std
    return x_aug


def kd_kl(student_logits, teacher_logits, T=2.0):
    """带温度缩放的 KL 蒸馏损失（用于 retain 侧保持行为）。"""
    return F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction="batchmean",
    ) * (T * T)


def uniform_kl(logits, class_num: int, T=2.0):
    """KL(student || Uniform)：让 forget 样本输出更高熵/更低置信度（实现“自然遗忘”）。"""
    target_prob = torch.full_like(logits, 1.0 / class_num)
    return F.kl_div(
        F.log_softmax(logits / T, dim=1),
        target_prob,
        reduction="batchmean",
    ) * (T * T)


# ---------------- 表示层约束模块（可作为“我的贡献点”写进论文） ----------------
def _extract_tensor(out):
    """从 hook 输出中提取“表示张量”。

    说明：
    - 很多 encoder 层 forward 可能返回 (x, mask) 或 {"x": x, "mask": mask}
    - 这里优先选择 **浮点型** 且形状像 [B, T, D] 的张量
    - 自动跳过 bool / int 这类 mask，避免后续 mean() 报错
    """

    def _walk(obj):
        if torch.is_tensor(obj):
            yield obj
        elif isinstance(obj, dict):
            for v in obj.values():
                yield from _walk(v)
        elif isinstance(obj, (tuple, list)):
            for v in obj:
                yield from _walk(v)

    float_seq = None  # 优先：序列表示 [B, T, D] 等
    float_any = None  # 其次：任意浮点张量

    for t in _walk(out):
        if not torch.is_tensor(t):
            continue
        if t.dtype == torch.bool:
            continue
        if not (t.dtype.is_floating_point or t.dtype.is_complex):
            continue

        if float_any is None:
            float_any = t
        # 常见序列表示维度 >= 3（例如 [B, T, D]）
        if t.dim() >= 3:
            float_seq = t
            break

    return float_seq if float_seq is not None else float_any


def _masked_mean_time(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """将序列表示池化为 [B, D]（按长度 mask 做平均池化，避免 padding 干扰）。"""
    # 防御性处理：如果意外拿到 bool mask（而不是表示张量），先转为 float 避免 mean() 直接崩溃。
    # 正常情况下 _extract_tensor 会跳过 bool，因此这里更多是兜底。
    if torch.is_tensor(x) and x.dtype == torch.bool:
        x = x.float()
    if not torch.is_tensor(x) or x.dim() < 2:
        return x
    if lengths is None or lengths.numel() == 0:
        return x.mean(dim=1) if x.dim() == 3 else x

    # 常见形状：[B, T, D] 或 [B, D, T]
    B = x.shape[0]
    if x.dim() == 3:
        if x.shape[1] == lengths.max().item() or x.shape[1] >= lengths.max().item():
            T = x.shape[1]
            mask = (torch.arange(T, device=x.device)[None, :] < lengths[:, None]).float()
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            return (x * mask.unsqueeze(-1)).sum(dim=1) / denom
        if x.shape[2] >= lengths.max().item():
            T = x.shape[2]
            mask = (torch.arange(T, device=x.device)[None, :] < lengths[:, None]).float()
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            return (x * mask.unsqueeze(1)).sum(dim=2) / denom
        # 兜底策略
        return x.mean(dim=1)
    if x.dim() == 2:
        return x
    # 兜底策略：处理更高维张量的情况
    return x.reshape(B, -1)


def register_encoder_hooks(model, layer_indices):
    """在指定 encoder 层注册 forward hook，用于抓取中间层表示。"""
    if not hasattr(model, "encoders"):
        raise AttributeError("Model has no attribute 'encoders'. Please expose encoder blocks as model.encoders.")
    cache = {}
    hooks = []

    def _make_hook(key):
        def _hook(module, inputs, output):
            t = _extract_tensor(output)
            if t is None:
                # 有些层 output 不是 tensor/不含表示张量，则尝试从 inputs 中取
                t = _extract_tensor(inputs)
            cache[key] = t

        return _hook

    for idx in layer_indices:
        layer = model.encoders[idx]
        hooks.append(layer.register_forward_hook(_make_hook(idx)))
    return cache, hooks


def rep_mse_loss(student_cache, teacher_cache, lengths, layer_indices, proj_s=None, proj_t=None,
                 normalize: bool = True):
    """retain 侧表示锚定：选定层的池化表示做 MSE（让 student 表示贴近 teacher）。

    参数：
    - student_cache / teacher_cache：hook 缓存的中间层输出
    - lengths：序列真实长度（mask mean 用）
    - layer_indices：要约束的层号列表
    - proj_s / proj_t：投影头（可选）。建议：student 可训练，teacher 固定。
    - normalize：是否对投影后的向量做 L2 归一化（更稳定）
    """
    losses = []
    for idx in layer_indices:
        hs = student_cache.get(idx, None)
        ht = teacher_cache.get(idx, None)
        if hs is None or ht is None:
            continue
        vs = _masked_mean_time(hs, lengths)  # [B, D]
        vt = _masked_mean_time(ht, lengths)  # [B, D]

        # —— 新增：投影头缓冲（只在表示约束里用，不影响主分类头）
        if proj_s is not None:
            vs = proj_s(vs)
        if proj_t is not None:
            with torch.no_grad():
                vt = proj_t(vt)

        if normalize:
            vs = F.normalize(vs, dim=1)
            vt = F.normalize(vt, dim=1)

        losses.append(F.mse_loss(vs, vt))
    return sum(losses) / max(len(losses), 1)


def rep_cos2_loss(student_cache, teacher_cache, lengths, layer_indices, proj_s=None, proj_t=None,
                  normalize: bool = True):
    """forget 侧表示去相似化：最小化 cosine^2，使表示近似正交（稳定的 repulsion）。

    直观理解：
    - 如果 student 与 teacher 在 forget 样本上的表示仍然很像（cos 很大），说明模型还‘记得’。
    - 我们让 cos^2 变小，相当于让两者方向更接近正交，从表示层打散‘记忆’。
    """
    losses = []
    for idx in layer_indices:
        hs = student_cache.get(idx, None)
        ht = teacher_cache.get(idx, None)
        if hs is None or ht is None:
            continue
        vs = _masked_mean_time(hs, lengths)
        vt = _masked_mean_time(ht, lengths)

        # —— 新增：投影头缓冲
        if proj_s is not None:
            vs = proj_s(vs)
        if proj_t is not None:
            with torch.no_grad():
                vt = proj_t(vt)

        if normalize:
            vs = F.normalize(vs, dim=1)
            vt = F.normalize(vt, dim=1)

        cos = F.cosine_similarity(vs, vt, dim=1).clamp(-1.0, 1.0)
        losses.append((cos ** 2).mean())
    return sum(losses) / max(len(losses), 1)


def evaluate(model, dataloader, weights, class_num, device):
    """评估函数：修正 CE/Focal 的实现（CE 必须输入 logits，而不是 softmax 概率）。"""
    model.eval()
    losses = []
    true_labels = []
    predicted_labels = []
    weights = weights.to(device)

    with torch.no_grad():
        for _, (wavs, labels, _, _) in enumerate(dataloader):
            labels = convert_labels(labels, class_num)
            labels = torch.LongTensor(labels).to(device)

            features, features_len = _to_padded_batch(wavs, device)
            logits = model(features, features_len)  # [B, C]
            probs = F.softmax(logits, dim=1)

            # 预测类别
            _, pred_cls = torch.max(probs, dim=1)

            # CE 直接作用于 logits（关键：不是 softmax）
            ce = F.cross_entropy(logits, labels, reduction='none')  # [B]
            # Focal 加权（可选）
            pt = probs.gather(1, labels.unsqueeze(1)).squeeze(1).clamp_min(1e-8)
            gamma = 1.0
            fl = weights[labels] * ((1 - pt) ** gamma) * ce
            loss = fl.mean()

            losses.append(loss.item())
            true_labels.extend(labels.cpu().numpy())
            predicted_labels.extend(pred_cls.cpu().numpy())

    accuracy = accuracy_score(np.array(true_labels), np.array(predicted_labels))
    macro_f1 = f1_score(np.array(true_labels), np.array(predicted_labels), average='macro')
    return float(np.mean(losses)), float(accuracy), float(macro_f1)


def precheck_forward_once(model, dataloader, class_num, device, name: str):
    print(f"[Precheck] {name}: fetch batch", flush=True)
    wavs, labels, _, _ = next(iter(dataloader))
    print(f"[Precheck] {name}: batch_size={len(wavs)}, first_shape={np.asarray(wavs[0]).shape}", flush=True)
    labels = convert_labels(labels, class_num)
    labels = torch.LongTensor(labels).to(device)
    print(f"[Precheck] {name}: to_padded start", flush=True)
    features, features_len = _to_padded_batch(wavs, device)
    print(f"[Precheck] {name}: features={tuple(features.shape)}, lens_head={features_len[:5].detach().cpu().tolist()}", flush=True)
    print(f"[Precheck] {name}: forward start", flush=True)
    with torch.no_grad():
        logits = model(features, features_len)
        loss = F.cross_entropy(logits, labels)
        pred = logits.argmax(dim=1)
    print(f"[Precheck] {name}: forward ok, logits={tuple(logits.shape)}, loss={float(loss):.4f}, pred_head={pred[:5].detach().cpu().tolist()}", flush=True)


# ==============================================================
#  MIA-AUC（成员推断攻击）评估模块
#  目的：衡量“遗忘有效性”——遗忘后，forget 样本应更像 non-member（测试集），
#        攻击者越难区分 member/non-member 越好（AUC 越接近 0.5 越好）。
#
#  我们这里将：member = forget_dataloader（曾参与训练、请求删除）
#            non-member = test_dataloader（未参与训练）
#
#  打分方式（score_type）：
#    - 'neg_loss'：-CE_loss（成员通常loss更低→score更高，AUC越高越容易被攻击）
#    - 'max_conf'：max softmax 置信度（成员通常更自信→score更高）
# ==============================================================

def _collect_mia_scores(model, dataloader, class_num, device,
                        score_type: str = "neg_loss",
                        max_samples: Optional[int] = 2000):
    """收集用于 MIA 的样本打分（不改变训练）。"""
    model.eval()
    scores = []

    with torch.no_grad():
        for _, (wavs, labels, _, _) in enumerate(dataloader):
            labels = convert_labels(labels, class_num)
            labels = torch.LongTensor(labels).to(device)

            features, features_len = _to_padded_batch(wavs, device)
            logits = model(features, features_len)  # [B, C]
            probs = F.softmax(logits, dim=1)  # [B, C]

            if score_type == "neg_loss":
                ce = F.cross_entropy(logits, labels, reduction="none")  # [B]
                score = (-ce).detach().cpu().numpy()
            elif score_type == "max_conf":
                score = probs.max(dim=1).values.detach().cpu().numpy()
            else:
                raise ValueError(f"Unsupported score_type: {score_type}")

            scores.append(score)

            if max_samples is not None and sum(len(x) for x in scores) >= max_samples:
                break

    if len(scores) == 0:
        return np.array([], dtype=np.float32)

    scores = np.concatenate(scores, axis=0)
    if max_samples is not None and scores.shape[0] > max_samples:
        scores = scores[:max_samples]
    return scores.astype(np.float32)


def mia_auc(model,
            member_loader,
            nonmember_loader,
            class_num,
            device,
            score_type: str = "neg_loss",
            max_samples: Optional[int] = 2000,
            balance: bool = True) -> float:
    """计算 MIA 的 ROC-AUC。AUC 越接近 0.5 表示越“不可区分”（更符合遗忘目标）。"""
    s_m = _collect_mia_scores(model, member_loader, class_num, device, score_type, max_samples)
    s_n = _collect_mia_scores(model, nonmember_loader, class_num, device, score_type, max_samples)

    if s_m.size == 0 or s_n.size == 0:
        return float("nan")

    if balance:
        n = min(len(s_m), len(s_n))
        s_m = s_m[:n]
        s_n = s_n[:n]

    y = np.concatenate([np.ones_like(s_m, dtype=np.int32),
                        np.zeros_like(s_n, dtype=np.int32)], axis=0)
    s = np.concatenate([s_m, s_n], axis=0)

    # 若某种极端情况下只有一个类别，roc_auc_score 会报错，这里做兜底
    try:
        return float(roc_auc_score(y, s))
    except Exception:
        return float("nan")


# =========================
#  置信度统计 & JS散度模块
# =========================
def collect_max_conf(model,
                     dataloader,
                     class_num: int,
                     device,
                     max_samples: Optional[int] = 2000):
    """
    收集一批样本的“最大Softmax置信度”（max confidence，范围[0,1]）。
    用于：
      1) 画置信度直方图
      2) 计算 mean/max confidence
      3) 计算分布距离（JS散度）
    """
    model.eval()
    scores = []
    with torch.no_grad():
        for wavs, labels, _, _ in dataloader:
            feat, lengths = _to_padded_batch(wavs, device)
            logits = model(feat, lengths)  # [B, C]
            probs = F.softmax(logits, dim=-1)  # [B, C]
            mx = probs.max(dim=-1).values.detach().cpu().numpy().astype(np.float32)  # [B]
            scores.append(mx)
            if max_samples is not None:
                if sum(x.shape[0] for x in scores) >= max_samples:
                    break
    if len(scores) == 0:
        return np.zeros((0,), dtype=np.float32)
    scores = np.concatenate(scores, axis=0)
    if max_samples is not None and scores.shape[0] > max_samples:
        scores = scores[:max_samples]
    return scores


def _js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """计算 JS Divergence（对称，范围[0, ln2]；这里返回自然对数底）。"""
    p = p.astype(np.float64) + eps
    q = q.astype(np.float64) + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return float(0.5 * (kl_pm + kl_qm))


def js_divergence_from_scores_removed_removed(a_scores: np.ndarray,
                                              b_scores: np.ndarray,
                                              bins: int = 10) -> float:
    """
    将置信度分数映射到直方图分布后，计算 JS散度。
    bins=10 对应 0-0.1,0.1-0.2,...,0.9-1.0（与你柱状图区间一致）。
    """
    if a_scores.size == 0 or b_scores.size == 0:
        return float("nan")
    a_hist, _ = np.histogram(a_scores, bins=bins, range=(0.0, 1.0))
    b_hist, _ = np.histogram(b_scores, bins=bins, range=(0.0, 1.0))
    return _js_divergence(a_hist, b_hist)


def confidence_table(retain_conf: np.ndarray, forget_conf: np.ndarray, test_conf: np.ndarray):
    """返回一个用于打印的(均值, 最大值)字典。"""

    def _stat(x):
        if x.size == 0:
            return float("nan"), float("nan")
        return float(x.mean()), float(x.max())

    r_mean, r_max = _stat(retain_conf)
    f_mean, f_max = _stat(forget_conf)
    t_mean, t_max = _stat(test_conf)

    return {
        "Retain": (r_mean, r_max),
        "Forget": (f_mean, f_max),
        "Test": (t_mean, t_max),
    }


def print_conf_table(title: str, tab: dict):
    """论文可用：只打印 mean/max confidence（不再计算/输出 JS）。"""
    print(f"[{title}] mean/max confidence（范围0~1）")
    print("    集合    mean_conf    max_conf")
    for k in ["Retain", "Forget", "Test"]:
        mean_c, max_c = tab[k]
        print(f"    {k:<6}  {mean_c:>9.4f}   {max_c:>8.4f}")
    print("")


def save_metrics_history_csv(metrics_csv: str, metrics_history: list):
    """将每个 epoch 的指标写入 CSV（便于论文制表/画图）。"""
    out_dir = os.path.dirname(metrics_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # 统一列顺序（若某列不存在则留空）
    columns = [
        "method", "forget_index", "forget_patient",
        "epoch",
        "epoch_train_time_s", "epoch_eval_time_s",
        "epoch_total_time_s", "cumulative_epoch_time_s", "did_full_eval",
        "retain_acc", "retain_f1",
        "forget_acc", "forget_f1",
        "test_acc", "test_f1",
        "s",
        "mia_auc",
        # 以下字段主要在 final_bestmia 行中写入；普通 epoch 行留空
        "mia_auc_before", "delta_mia_auc",
        "mia_gap_before", "mia_gap_after", "delta_mia_gap",
        "unlearning_time_s",
        "trainable_params", "total_params",
        "trainable_params_ratio", "trainable_params_ratio_pct",
        "retain_acc_before", "retain_acc_after", "delta_retain_acc",
        "retain_mean_conf", "retain_max_conf",
        "forget_mean_conf", "forget_max_conf",
        "test_mean_conf", "test_max_conf",
    ]

    import csv

    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for row in metrics_history:
            w.writerow([row.get(c, "") for c in columns])


def plot_metrics_curves(metrics_png: str, metrics_history: list):
    """保存一张曲线图PNG：retain/forget/test acc（可选：MIA-AUC）。不再绘制 JS 曲线。"""
    xs = []
    retain_accs, forget_accs, test_accs = [], [], []
    mia_aucs = []
    for row in metrics_history:
        ep = row.get("epoch", None)
        if isinstance(ep, int) or (isinstance(ep, float) and float(ep).is_integer()):
            ep = int(ep)
        else:
            continue
        xs.append(ep)
        retain_accs.append(row.get("retain_acc", None))
        forget_accs.append(row.get("forget_acc", None))
        test_accs.append(row.get("test_acc", None))
        mia_aucs.append(row.get("mia_auc", None))

    if len(xs) == 0:
        return

    import matplotlib.pyplot as plt
    fig = plt.figure()
    ax1 = fig.add_subplot(111)
    ax1.plot(xs, retain_accs, label="retain_acc")
    ax1.plot(xs, forget_accs, label="forget_acc")
    ax1.plot(xs, test_accs, label="test_acc")
    ax1.plot(xs, mia_aucs, label="mia_auc")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("acc / mia_auc")
    ax1.set_ylim(0.0, 1.0)
    ax1.legend(loc="best")
    fig.tight_layout()

    out_dir = os.path.dirname(metrics_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    metrics_png = unique_path(metrics_png)
    fig.savefig(metrics_png, dpi=200)
    plt.close(fig)


def estimate_fisher_diag(model, dataloader, class_num, device, max_batches: int = 40):
    """用 retain 数据估计可训练参数的 Fisher 对角项（近似）。

    Fisher 直觉：参数对 retain 任务越重要（梯度方差/强度越大），越不应该被遗忘步骤随意改动。
    这里只对 requires_grad=True 的参数计算，计算成本很低（adapter-only 时更快）。
    """
    model.eval()
    fisher = {}
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    for n, p in params:
        fisher[n] = torch.zeros_like(p, device=device)

    n_batches = 0
    for _, (wavs, labels, _, _) in enumerate(dataloader):
        n_batches += 1
        labels = convert_labels(labels, class_num)
        labels = torch.LongTensor(labels).to(device)
        feat, lengths = _to_padded_batch(wavs, device)

        logits = model(feat, lengths)
        loss = F.cross_entropy(logits, labels)

        grads = torch.autograd.grad(loss, [p for _, p in params], retain_graph=False, create_graph=False,
                                    allow_unused=True)
        for (name, p), g in zip(params, grads):
            if g is None:
                continue
            fisher[name] += (g.detach() ** 2)

        if n_batches >= max_batches:
            break

    if n_batches > 0:
        for k in fisher:
            fisher[k] /= float(n_batches)
    model.train()
    return fisher


def pcgrad_apply(grads_f, grads_r, params, eps: float = 1e-12):
    """PCGrad：如果 g_f 与 g_r 冲突（内积<0），将 g_f 投影到 g_r 的正交子空间。

    - 我们保留 repair 梯度 g_r（保精度优先），只修正 forget 梯度 g_f。
    - 返回修正后的 (g_f_hat + g_r)。
    """
    # 将 None -> 0
    gf = [torch.zeros_like(p) if g is None else g for g, p in zip(grads_f, params)]
    gr = [torch.zeros_like(p) if g is None else g for g, p in zip(grads_r, params)]

    dot = 0.0
    norm2 = 0.0
    for a, b in zip(gf, gr):
        dot = dot + (a * b).sum()
        norm2 = norm2 + (b * b).sum()

    if dot < 0:
        scale = dot / (norm2 + eps)
        gf = [a - scale * b for a, b in zip(gf, gr)]

    g = [a + b for a, b in zip(gf, gr)]
    return g


def step_with_pcgrad(model, optimizer, loss_forget_total, loss_repair_total, clip_norm: float = 1.0):
    """对同一组参数，分别对 forget 与 repair 求梯度，然后做 PCGrad 融合并更新。"""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)

    grads_f = torch.autograd.grad(loss_forget_total, params, retain_graph=True, create_graph=False, allow_unused=True)
    grads_r = torch.autograd.grad(loss_repair_total, params, retain_graph=True, create_graph=False, allow_unused=True)

    grads = pcgrad_apply(grads_f, grads_r, params)

    # 写回 .grad
    for p, g in zip(params, grads):
        p.grad = g.detach()

    torch.nn.utils.clip_grad_norm_(params, clip_norm)
    optimizer.step()


def _is_anchor_param(name: str) -> bool:
    """哪些参数参与 Anchor（漂移惩罚）？

    经验：
      - Adapter 这类‘主干上的小模块’适合被 Anchor 约束（防止误伤 retain）
      - Projection Head 是‘缓冲空间’，不建议被 Anchor 钉死，否则失去缓冲作用
    """
    return ('proj_head' not in name)


def blindspot_unlearner_nir(
        model,
        teacher_model,
        train_forget_dataloader,
        train_retain_dataloader,
        forget_dataloader,
        retain_dataloader,
        test_dataloader,
        epochs,
        optimizer,
        weights,
        class_num,
        bestsavename,
        lastname,
        device,
        # --- 算法组件开关（不是“调参”，而是定义方法结构的模块权重） ---
        T_forget=5.0,
        T_kd=2.0,
        lam_forget=1.0,
        lam_ng=1.0,  # NegGrad（-CE反学习）权重：增强遗忘
        k_forget=3,  # Impair-first 日程：连续k步遗忘，再1步修复
        retain_floor=0.80,  # ✅ 只要保留集精度 >= 该阈值，就允许继续加强遗忘/并参与best_mia选择
        adaptive_k_forget=True,  # ✅ 是否按保留精度自动调整k_forget（更像方法而不是手调）
        k_forget_max=6,  # k_forget 最大值（遗忘步占比上限）
        use_pcgrad=True,  # ✅ 梯度冲突消解：forget/repair 梯度冲突时做投影
        use_repair=True,  # ✅ 消融开关：False 时完全跳过 Repair 分支及其 retain 前向
        use_impair=True,  # ✅ 消融开关：False 时完全跳过 Impair/forget 分支及 Uniform-KL
        use_fisher_anchor=True,  # ✅ Fisher-Anchor：重要参数更稳，允许更强遗忘
        fisher_batches=40,  # Fisher估计用多少个retain batch（越大越稳，但更慢）
        # --- 加速遗忘：让遗忘效果更早出现（不是盲目加epoch） ---
        forget_warmup_epochs=5,  # 前N个epoch更偏向遗忘（更快出现遗忘趋势）
        k_forget_warmup=6,  # warmup阶段使用的k_forget（>=k_forget）
        forget_repeat=2,  # 每个epoch重复遍历forget数据的次数（等价于增加遗忘更新步数）
        target_mia=0.51,  # 达到该MIA-AUC且retain>=retain_floor时可提前停止
        retain_patience=4,  # 连续多少个epoch低于retain_floor就提前停止（防止精度崩）
        lam_ce=0.3,
        lam_kd=0.5,
        lam_anchor=1e-4,
        rep_layer_indices=None,
        lam_rep_retain=0.2,
        lam_rep_forget=0.05,
        use_asymmetric_processing=False,
        forget_time_mask_param=30,
        forget_freq_mask_param=12,
        forget_num_time_masks=2,
        forget_num_freq_masks=2,
        forget_noise_std=0.0,
        eval_every=1,
        mia_max_samples=2000,
        conf_max_samples=2000,
):
    """Natural Impair–Repair（NIR）+ 表示层约束 的 Adapter 机器遗忘框架。

    Impair（遗忘分支，forget）：
      - 对输入做 SpecAugment 风格扰动（更“自然”）
      - 对输出做 KL 到 Uniform（拉高熵/压低置信度）
      - NegGrad：对 forget 样本做 -CE（梯度上升），直接削弱判别能力

    训练日程（Impair-first schedule）：
      - 连续 k_forget 步只做遗忘（Impair），再 1 步做修复（Repair），缓解梯度冲突

    Repair（修复分支，retain）：
      - retain 上做标准交叉熵 CE（保精度）
      - retain 上做 KD 蒸馏到 teacher（teacher=遗忘前快照，保行为）

    Anchor（参数锚定）：
      - 对可训练参数（adapter）加 L2 漂移惩罚，限制更新幅度

    表示层约束（Representation constraints）：
      - retain 表示锚定：中间层/最后层表示对齐 teacher（MSE）
      - forget 表示去相似化：最后层表示与 teacher 表示近似正交（cos^2）

    这一套组合用于：在“强遗忘”的同时尽量保持 retain/test 精度。
    """
    # --- 记录每个epoch的MIA-AUC/置信度/JS散度，用于画曲线和写表格 ---
    metrics_history = []  # 指标曲线：Before、执行完整评估的 epoch、Final-BestMIA
    epoch_timing_history = []  # 每个 epoch 都记录耗时，包括按 eval_every 跳过完整评估的轮次
    cumulative_epoch_time_s = 0.0
    metrics_csv = bestsavename.replace('.pth', '_metrics.csv')
    metrics_png = bestsavename.replace('.pth', '_metrics.png')

    result_array = np.empty((0, 3))

    # --- 保存可训练参数初值，用于 Anchor 正则（控制漂移） ---
    init_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    # --- Fisher-Anchor：用 retain 数据估计参数重要性（只对可训练参数） ---
    fisher = None
    if use_fisher_anchor:
        try:
            fisher = estimate_fisher_diag(model, train_retain_dataloader, class_num, device,
                                          max_batches=int(fisher_batches))
            print(f"[Fisher] 已估计 Fisher 对角项（batches={fisher_batches}），用于加权Anchor")
        except Exception as e:
            fisher = None
            print(f"[Fisher] 估计失败，退回普通Anchor：{e}")

    # --- 表示层 hook（默认：中间层 + 最后一层 encoder） ---
    if rep_layer_indices is None:
        if hasattr(model, "encoders"):
            n_layers = len(model.encoders)
            rep_layer_indices = sorted(set([max(0, n_layers // 2), n_layers - 1]))
        else:
            rep_layer_indices = []
    rep_layer_indices = list(rep_layer_indices) if rep_layer_indices else []

    if rep_layer_indices:
        s_cache, s_hooks = register_encoder_hooks(model, rep_layer_indices)
        t_cache, t_hooks = register_encoder_hooks(teacher_model, rep_layer_indices)
        # forget 侧 repulsion 只用最后一层（最任务相关、效果最直接）
        rep_layers_forget = [rep_layer_indices[-1]]
    else:
        s_cache, t_cache, s_hooks, t_hooks, rep_layers_forget = {}, {}, [], [], []
    # --- 遗忘前评估（Before） ---
    _, acc_retain, f1_retain = evaluate(model, retain_dataloader, weights, class_num, device)
    _, acc_forget, f1_forget = evaluate(model, forget_dataloader, weights, class_num, device)
    _, acc_test, f1_test = evaluate(model, test_dataloader, weights, class_num, device)
    mia_before = mia_auc(model, forget_dataloader, test_dataloader, class_num, device,
                         score_type='neg_loss', max_samples=mia_max_samples, balance=True)
    # AUC 越接近 0.5 越“不可区分”（越符合遗忘/隐私目标）

    # -------- 置信度统计（Before）& JS散度（Forget vs Test）--------
    retain_conf_b = collect_max_conf(model, retain_dataloader, class_num, device, max_samples=conf_max_samples)
    forget_conf_b = collect_max_conf(model, forget_dataloader, class_num, device, max_samples=conf_max_samples)
    test_conf_b = collect_max_conf(model, test_dataloader, class_num, device, max_samples=conf_max_samples)
    tab_b = confidence_table(retain_conf_b, forget_conf_b, test_conf_b)
    print_conf_table("Before-Metrics", tab_b)

    # 记录遗忘前（Before）的指标：用于论文做 Before vs After 对比
    metrics_history.append({
        "epoch": 0,
        "retain_acc": float(acc_retain),
        "retain_f1": float(f1_retain),
        "forget_acc": float(acc_forget),
        "forget_f1": float(f1_forget),
        "test_acc": float(acc_test),
        "test_f1": float(f1_test),
        # Before 阶段还没有 s（综合指标），用空值占位
        "s": "",
        "mia_auc": float(mia_before),
        "retain_mean_conf": tab_b["Retain"][0],
        "retain_max_conf": tab_b["Retain"][1],
        "forget_mean_conf": tab_b["Forget"][0],
        "forget_max_conf": tab_b["Forget"][1],
        "test_mean_conf": tab_b["Test"][0],
        "test_max_conf": tab_b["Test"][1],
    })
    print(f"[Before] retain_acc={acc_retain:.4f}, retain_f1={f1_retain:.4f}, "
          f"forget_acc={acc_forget:.4f}, forget_f1={f1_forget:.4f}, "
          f"test_acc={acc_test:.4f}, test_f1={f1_test:.4f}, mia_auc={mia_before:.4f}")
    result_array = np.vstack((result_array, [acc_retain, acc_forget, acc_test]))
    before_retain = acc_retain
    before_forget = acc_forget
    best_s = -1e9

    # --- 以“保留精度约束下的最小 MIA-AUC”为目标保存最佳模型（更符合机器遗忘论文口径） ---
    best_mia = 1e9
    bestmia_savename = bestsavename.replace('.pth', '_bestmia.pth')
    bestmia_epoch = -1
    retain_bad_epochs = 0

    try:
        # 让 retain loader 循环供给（每个 forget batch 后拿一批 retain 做修复）
        retain_iter = itertools.cycle(train_retain_dataloader)
        global_step = 0  # 贯穿所有epoch的步计数，用于Impair-first日程

        for epoch in range(epochs):
            # 每个 epoch 的计时仅做旁路统计，不参与训练逻辑。
            sync_cuda_if_needed(device)
            epoch_start_time = time.perf_counter()
            model.train()

            # warmup：前 forget_warmup_epochs 个epoch提高遗忘步占比，让遗忘效果更早出现
            k_forget_cur = k_forget_warmup if epoch < forget_warmup_epochs else k_forget
            # 在每个epoch内可重复遍历forget数据，等价于增加遗忘更新步数（更快出现遗忘趋势）
            for _rep in range(forget_repeat):
                for (wavs_f, labels_f, _, _) in train_forget_dataloader:
                    global_step += 1
                    # Impair-first 日程：连续 k_forget 步只做遗忘，再 1 步做修复。
                    # w/o Impair Branch 时没有 forget 梯度，因此每个 step 都执行 Repair 更新。
                    if use_impair:
                        do_repair = use_repair and (global_step % (k_forget_cur + 1) == 0)
                    else:
                        do_repair = use_repair

                    # ====== forget 分支（Impair：自然遗忘）======
                    # w/o Impair Branch：完全跳过 forget 输入扰动、Uniform-KL、NegGrad 和 forget 表示约束。
                    loss_forget = torch.tensor(0.0, device=device)
                    loss_rep_forget = torch.tensor(0.0, device=device)
                    if use_impair:
                        feat_f, len_f = _to_padded_batch(wavs_f, device)
                        if use_asymmetric_processing:
                            # Forget 分支：更强一点的输入扰动
                            feat_f_aug = asymmetric_forget_perturb_fbank(
                                feat_f,
                                len_f,
                                time_mask_param=forget_time_mask_param,
                                freq_mask_param=forget_freq_mask_param,
                                num_time_masks=forget_num_time_masks,
                                num_freq_masks=forget_num_freq_masks,
                                noise_std=forget_noise_std,
                            )
                        else:
                            feat_f_aug = spec_augment_fbank(feat_f, len_f)
                        if rep_layer_indices:
                            s_cache.clear()
                        logits_f = model(feat_f_aug, len_f)

                        # NegGrad：对 forget 做“反学习”（梯度上升），直接削弱判别能力
                        labels_f_ng = convert_labels(labels_f, class_num)
                        labels_f_ng = torch.LongTensor(labels_f_ng).to(device)
                        loss_ng = -F.cross_entropy(logits_f, labels_f_ng)

                        # 高熵遗忘：输出拉向均匀分布（压低置信度）
                        loss_uniform = uniform_kl(logits_f, class_num=class_num, T=T_forget)

                        # 合并：结构融合（不是调参）
                        loss_forget = loss_uniform + lam_ng * loss_ng

                        # forget 表示去相似化（只用最后一层）
                        if rep_layers_forget and lam_rep_forget > 0:
                            t_cache.clear()
                            with torch.no_grad():
                                _ = teacher_model(feat_f, len_f)
                            loss_rep_forget = rep_cos2_loss(s_cache, t_cache, len_f, rep_layers_forget,
                                                            proj_s=getattr(model, "proj_head", None),
                                                            proj_t=getattr(teacher_model, "proj_head", None))

                    # ====== Anchor：adapter 参数漂移控制（每一步都做，防止更新过猛）======
                    # Anchor：优先 Fisher-Anchor（重要参数更“钉住”），否则退回普通 L2 anchor
                    anchor = 0.0
                    if fisher is not None:
                        for n, p in model.named_parameters():
                            if p.requires_grad and _is_anchor_param(n):
                                anchor = anchor + (fisher[n] * (p - init_params[n]).pow(2)).mean()
                    else:
                        for n, p in model.named_parameters():
                            if p.requires_grad and _is_anchor_param(n):
                                anchor = anchor + (p - init_params[n]).pow(2).mean()

                    # ====== Repair 分支（只在 do_repair=True 时执行）======
                    loss_ce = torch.tensor(0.0, device=device)
                    loss_kd = torch.tensor(0.0, device=device)
                    loss_rep_retain = torch.tensor(0.0, device=device)

                    if do_repair:
                        # Robustly fetch one retain batch.
                        # Do NOT check len(labels_r): the original collate_fn may return scalar-like
                        # labels for some batches, and such batches are still valid for convert_labels().
                        # We only retry when the dataloader actually returns an empty/malformed object.
                        batch_r = None
                        for _try_get_retain in range(20):
                            try:
                                cand_r = next(retain_iter)
                            except StopIteration:
                                retain_iter = itertools.cycle(train_retain_dataloader)
                                continue

                            try:
                                wavs_r, labels_r, meta_r, path_r = cand_r
                            except (TypeError, ValueError):
                                # Rare empty tuple/list from the iterator; reset and retry.
                                retain_iter = itertools.cycle(train_retain_dataloader)
                                continue

                            if wavs_r is None or labels_r is None:
                                retain_iter = itertools.cycle(train_retain_dataloader)
                                continue

                            batch_r = (wavs_r, labels_r, meta_r, path_r)
                            break

                        if batch_r is None:
                            print("[Warn] skip one repair step because no valid retain batch was fetched.", flush=True)
                            continue

                        wavs_r, labels_r, _, _ = batch_r
                        labels_r = convert_labels(labels_r, class_num)
                        labels_r = torch.LongTensor(labels_r).to(device)

                        feat_r, len_r = _to_padded_batch(wavs_r, device)
                        if rep_layer_indices:
                            s_cache.clear()
                            t_cache.clear()
                        logits_r = model(feat_r, len_r)
                        loss_ce = F.cross_entropy(logits_r, labels_r)

                        with torch.no_grad():
                            t_logits = teacher_model(feat_r, len_r)
                        loss_kd = kd_kl(logits_r, t_logits, T=T_kd)

                        if rep_layer_indices and lam_rep_retain > 0:
                            loss_rep_retain = rep_mse_loss(s_cache, t_cache, len_r, rep_layer_indices,
                                                           proj_s=getattr(model, "proj_head", None),
                                                           proj_t=getattr(teacher_model, "proj_head", None))

                    # ====== 总损失：按日程组合（解决“刚忘就被修回去”）======
                    loss = (lam_forget * loss_forget
                            + lam_anchor * anchor
                            + lam_rep_forget * loss_rep_forget)

                    if do_repair:
                        loss = loss + (lam_ce * loss_ce
                                       + lam_kd * loss_kd
                                       + lam_rep_retain * loss_rep_retain)

                    # ====== 更新：优先使用 PCGrad（forget/repair 冲突消解）======
                    if use_impair and do_repair and use_pcgrad:
                        # forget_total：遗忘 + anchor + forget-repulsion
                        loss_forget_total = (lam_forget * loss_forget
                                             + lam_anchor * anchor
                                             + lam_rep_forget * loss_rep_forget)
                        # repair_total：CE + KD + retain-rep
                        loss_repair_total = (lam_ce * loss_ce
                                             + lam_kd * loss_kd
                                             + lam_rep_retain * loss_rep_retain)
                        step_with_pcgrad(model, optimizer, loss_forget_total, loss_repair_total, clip_norm=1.0)
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(filter(lambda x: x.requires_grad, model.parameters()), 1.0)
                        optimizer.step()
            # 训练更新阶段结束，记录 train-only 耗时。
            sync_cuda_if_needed(device)
            epoch_train_time_s = time.perf_counter() - epoch_start_time

            should_eval = ((epoch + 1) % int(eval_every) == 0) or ((epoch + 1) == epochs)
            if not should_eval:
                epoch_eval_time_s = 0.0
                epoch_total_time_s = float(epoch_train_time_s)
                cumulative_epoch_time_s += epoch_total_time_s
                epoch_timing_history.append({
                    "epoch": int(epoch + 1),
                    "did_full_eval": 0,
                    "epoch_train_time_s": float(epoch_train_time_s),
                    "epoch_eval_time_s": float(epoch_eval_time_s),
                    "epoch_total_time_s": float(epoch_total_time_s),
                    "cumulative_epoch_time_s": float(cumulative_epoch_time_s),
                })
                print(
                    f"[Epoch {epoch + 1}/{epochs}] train step done; skip full eval "
                    f"(eval_every={eval_every}) | train_time={epoch_train_time_s:.4f}s | "
                    f"total_time={epoch_total_time_s:.4f}s"
                )
                continue

            # --- 每个 epoch 结束按 eval_every 执行一次完整评估 ---
            sync_cuda_if_needed(device)
            epoch_eval_start_time = time.perf_counter()
            _, acc_retain, f1_retain = evaluate(model, retain_dataloader, weights, class_num, device)
            _, acc_forget, f1_forget = evaluate(model, forget_dataloader, weights, class_num, device)
            _, acc_test, f1_test = evaluate(model, test_dataloader, weights, class_num, device)

            s = matric_s(before_retain, acc_retain, before_forget, acc_forget)
            mia_now = mia_auc(model, forget_dataloader, test_dataloader, class_num, device,
                              score_type='neg_loss', max_samples=mia_max_samples, balance=True)

            # -------- 置信度统计（每个epoch）& JS散度（Forget vs Test）--------
            retain_conf = collect_max_conf(model, retain_dataloader, class_num, device, max_samples=conf_max_samples)
            forget_conf = collect_max_conf(model, forget_dataloader, class_num, device, max_samples=conf_max_samples)
            test_conf = collect_max_conf(model, test_dataloader, class_num, device, max_samples=conf_max_samples)
            tab_now = confidence_table(retain_conf, forget_conf, test_conf)

            # 完整评估阶段结束：记录 eval 与 total 耗时。
            sync_cuda_if_needed(device)
            epoch_eval_time_s = time.perf_counter() - epoch_eval_start_time
            epoch_total_time_s = time.perf_counter() - epoch_start_time
            cumulative_epoch_time_s += epoch_total_time_s
            epoch_timing_history.append({
                "epoch": int(epoch + 1),
                "did_full_eval": 1,
                "epoch_train_time_s": float(epoch_train_time_s),
                "epoch_eval_time_s": float(epoch_eval_time_s),
                "epoch_total_time_s": float(epoch_total_time_s),
                "cumulative_epoch_time_s": float(cumulative_epoch_time_s),
            })

            metrics_history.append({
                "epoch": int(epoch + 1),
                "epoch_train_time_s": float(epoch_train_time_s),
                "epoch_eval_time_s": float(epoch_eval_time_s),
                "epoch_total_time_s": float(epoch_total_time_s),
                "cumulative_epoch_time_s": float(cumulative_epoch_time_s),
                "did_full_eval": 1,
                "retain_acc": float(acc_retain),
                "retain_f1": float(f1_retain),
                "forget_acc": float(acc_forget),
                "forget_f1": float(f1_forget),
                "test_acc": float(acc_test),
                "test_f1": float(f1_test),
                "s": float(s),
                "mia_auc": float(mia_now),
                "retain_mean_conf": tab_now["Retain"][0],
                "retain_max_conf": tab_now["Retain"][1],
                "forget_mean_conf": tab_now["Forget"][0],
                "forget_max_conf": tab_now["Forget"][1],
                "test_mean_conf": tab_now["Test"][0],
                "test_max_conf": tab_now["Test"][1],
            })
            print(f"[Epoch {epoch + 1}/{epochs}] "
                  f"retain_acc={acc_retain:.4f}, retain_f1={f1_retain:.4f}, "
                  f"forget_acc={acc_forget:.4f}, forget_f1={f1_forget:.4f}, "
                  f"test_acc={acc_test:.4f}, test_f1={f1_test:.4f}, s={s:.4f}, mia_auc={mia_now:.4f} | "
                  f"train_time={epoch_train_time_s:.4f}s, eval_time={epoch_eval_time_s:.4f}s, "
                  f"total_time={epoch_total_time_s:.4f}s")

            # --- 1）按 retain_floor 约束保存 MIA-AUC 最低的模型（越接近0.5越好） ---
            if acc_retain >= retain_floor:
                retain_bad_epochs = 0
                if mia_now < best_mia:
                    best_mia = mia_now
                    bestmia_epoch = epoch + 1
                    torch.save(model.state_dict(), bestmia_savename)
                    print(f"    [Save Best-MIA] epoch={bestmia_epoch}, mia_auc={best_mia:.4f} -> {bestmia_savename}")
            else:
                retain_bad_epochs += 1
                print(
                    f"    [Warn] retain_acc={acc_retain:.4f} < retain_floor={retain_floor:.2f} (bad_epochs={retain_bad_epochs}/{retain_patience})")

            # --- 1.5）若已达到目标遗忘强度（MIA-AUC足够低）且保留满足阈值，则提前停止以节省训练 ---
            if (acc_retain >= retain_floor) and (mia_now <= target_mia):
                print(
                    f"    [EarlyStop] 已达到目标遗忘：mia_auc={mia_now:.4f} <= target_mia={target_mia:.2f} 且 retain_acc={acc_retain:.4f} >= {retain_floor:.2f}")
                break

            # --- 2）自适应调整 k_forget：保留集越稳，就让遗忘步占比越高 ---
            if adaptive_k_forget:
                if acc_retain >= (retain_floor + 0.02) and k_forget < k_forget_max:
                    k_forget += 1
                    print(f"    [Adaptive] retain稳健 -> k_forget 增加到 {k_forget}")
                elif acc_retain < retain_floor and k_forget > 1:
                    k_forget = max(1, k_forget - 1)
                    print(f"    [Adaptive] retain偏低 -> k_forget 降低到 {k_forget}")

            # --- 3）若保留集连续多轮低于阈值，则提前停止，避免精度继续崩 ---
            if retain_bad_epochs >= retain_patience:
                print("    [EarlyStop] 保留精度连续低于阈值，提前结束训练。")
                break

            if s > best_s:
                best_s = s
                torch.save(model.state_dict(), bestsavename)

            result_array = np.vstack((result_array, [acc_retain, acc_forget, acc_test]))

    finally:
        # 移除 forward hooks（避免内存泄漏/重复注册）
        for _h in s_hooks:
            _h.remove()
        for _h in t_hooks:
            _h.remove()

    torch.save(model.state_dict(), lastname)
    return result_array, metrics_history, epoch_timing_history


if __name__ == "__main__":
    epochs = env_int("UNLEARN_EPOCHS", 20)
    data = env_int("UNLEARN_FORGET_INDEX", 0)
    # 用于方法对比表。可通过环境变量显式命名，例如 NIR-LoRA、NIR-noPCGrad、Retrain。
    method_name = os.environ.get("UNLEARN_METHOD", "").strip()
    seed_value = 42
    setup_seed(seed_value)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    num_lays = 6
    class_num = 2
    if class_num == 2:
        weights = torch.FloatTensor([0.50, 0.50])
    elif class_num == 3:
        weights = torch.FloatTensor([0.20, 0.50, 0.30])
    elif class_num == 5:
        weights = torch.FloatTensor([0.05, 0.15, 0.10, 0.50, 0.20])
    else:
        raise ValueError("Unsupported class_num")

    train_path = TRAIN_SPLIT_DIR
    val_path = VAL_DIR
    test_path = TEST_DIR

    val_dataset = dataset_for_dir(val_path)
    test_dataset = dataset_for_dir(test_path)
    train_dataset = train_all_dataset_for_root(train_path)

    # 从真实存在的病人目录里取 ID
    patients_np = np.array(
        sorted(
            d for d in os.listdir(train_path)
            if os.path.isdir(os.path.join(train_path, d))
        )
    )
    forget_patients_np = patients_np.copy()

    if len(forget_patients_np) == 0:
        raise RuntimeError(f"No patients found in {train_path}")

    specified_idx = forget_patients_np[data % len(forget_patients_np)]
    print("forget patient:", specified_idx)

    train_batch_size = env_int("UNLEARN_BATCH_SIZE", 16)
    eval_batch_size = env_int("UNLEARN_EVAL_BATCH_SIZE", 256)
    num_workers = env_int("UNLEARN_NUM_WORKERS", 0)
    pin_memory = env_bool("UNLEARN_PIN_MEMORY", False)
    eval_sample_cap = env_int("UNLEARN_EVAL_SAMPLE_CAP", 2000)

    test_dataloader = DataLoader(
        maybe_cap_dataset(test_dataset, eval_sample_cap), batch_size=eval_batch_size, shuffle=False, drop_last=False,
        num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn
    )

    lr_all = env_float("UNLEARN_LR", 2e-5)
    batch_size = train_batch_size

    amodel = load_base_model_for_unlearning(BASE_MODEL_PATH, class_num, num_lays, device)

    # =========================
    # 新增：Projection Head（只用于表示约束，不改主干训练流程）
    # - in_dim/out_dim 一般设为 encoder_dim
    # - 训练时会与 adapter 一起更新；teacher 侧是冻结的快照
    # =========================
    amodel.proj_head = ProjectionHead(in_dim=128, hidden_dim=256, out_dim=128, use_ln=True).to(device)

    # =========================
    # LoRA 版：冻结主干 + 不再训练 Adapter
    # - 仅训练：LoRA 低秩增量 + ProjectionHead
    # - 目的：更稳地提升遗忘强度，同时尽量守住 retain 精度
    # =========================

    # 先冻结所有参数
    for p in amodel.parameters():
        p.requires_grad = False

    # LoRA 超参（可按需调）
    lora_r = 8
    lora_alpha = 16
    lora_dropout = 0.05
    use_lora = env_bool("UNLEARN_USE_LORA", True)
    if not method_name:
        method_name = "NIR-LoRA" if use_lora else "NIR"
    last_k = 2  # 只在最后 K 层 encoder 注入 LoRA（更稳）

    # 注入 LoRA（替代 Adapter 的训练更新）
    if use_lora:
        inject_lora(amodel, class_num=class_num, last_k=last_k, r=lora_r, alpha=lora_alpha, dropout=lora_dropout,
                    verbose=True)
    else:
        print("[LoRA] disabled by UNLEARN_USE_LORA=0", flush=True)

    # 解冻 LoRA 参数
    for n, p in amodel.named_parameters():
        if ('lora_A' in n) or ('lora_B' in n):
            p.requires_grad = True

    # Projection Head 需要可训练（作为表示约束的‘缓冲空间’）
    # 消融实验中关闭表示约束时，可同步冻结 Projection Head，确保参数统计准确。
    train_proj_head = env_bool("UNLEARN_TRAIN_PROJ_HEAD", True)
    if hasattr(amodel, 'proj_head') and train_proj_head:
        for p in amodel.proj_head.parameters():
            p.requires_grad = True
    elif hasattr(amodel, 'proj_head'):
        print("[Projection Head] frozen by UNLEARN_TRAIN_PROJ_HEAD=0", flush=True)

    # --- teacher 快照（遗忘前模型，用于 KD + 表示锚定） ---
    # 注意：在注入 LoRA 后再拷贝，保证 teacher/student 结构一致；LoRA 初始增量为 0，因此等价于原模型
    teacher_model = copy.deepcopy(amodel).to(device)
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False

    # 实验名/日志文件名
    exp_name = f"class{class_num}_unlearn_NIR_asymSpec_data{data}_lr{lr_all}"
    unlearn_run_name = os.environ.get("UNLEARN_RUN_NAME", "").strip()
    if unlearn_run_name:
        exp_name = unlearn_run_name
    bestsavename = f"./log1/{exp_name}_best.pth"
    lastname = f"./log1/{exp_name}_last.pth"
    print(f"[Unlearn Run Name] {exp_name}", flush=True)

    run_tag = new_run_tag()
    artifact_dir = make_artifact_dir(bestsavename, subdir="artifacts")
    print(f"[Artifacts] 本次运行输出目录: {artifact_dir} (run_tag={run_tag})")

    # ============================================================
    # 参数效率统计：仅统计 Student Model，不统计 Frozen Teacher。
    # 此时已经完成 LoRA 注入和 Projection Head 解冻，因此结果准确。
    # ============================================================
    param_stats = count_student_parameters(amodel)
    print(
        "[Parameter Efficiency] "
        f"trainable={param_stats['trainable_params']:,} / "
        f"total={param_stats['total_params']:,} | "
        f"ratio={param_stats['trainable_params_ratio_pct']:.4f}%",
        flush=True,
    )

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, amodel.parameters()), lr=lr_all)

    forget_path = os.path.join(train_path, specified_idx)
    forget_dataset = dataset_for_dir(forget_path)
    forget_eval_dataset = maybe_cap_dataset(forget_dataset, eval_sample_cap)
    sampler = get_balanced_sampler(forget_dataset)
    train_forget_dataloader = DataLoader(
        forget_dataset, batch_size=batch_size, sampler=sampler, drop_last=False,
        num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn
    )
    forget_dataloader = DataLoader(forget_eval_dataset, batch_size=eval_batch_size, shuffle=False, drop_last=False,
                                   num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn)

    obtain_dataset = train_dataset_for_patient(train_path, specified_idx, include=False)
    obtain_eval_dataset = maybe_cap_dataset(obtain_dataset, eval_sample_cap)
    # retain 评估用 dataloader（大 batch，不 shuffle）
    obtain_dataloader = DataLoader(obtain_eval_dataset, batch_size=eval_batch_size, shuffle=False, drop_last=False,
                                   num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn)
    # retain 训练用 dataloader（小 batch，shuffle，用于 repair 分支）
    train_retain_dataloader = DataLoader(obtain_dataset, batch_size=batch_size, shuffle=True, drop_last=False,
                                         num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn)
    fig_name = os.path.join(artifact_dir, f"{class_num}分类asymSpec_data{data}_lr{lr_all}_{run_tag}")
    save_conf_plots = env_bool("UNLEARN_SAVE_CONF_PLOTS", False)
    retain_floor = env_float("UNLEARN_RETAIN_FLOOR", 0.86)
    target_mia = env_float("UNLEARN_TARGET_MIA", 0.65)
    eval_every = max(1, env_int("UNLEARN_EVAL_EVERY", 2))
    mia_max_samples = env_int("UNLEARN_MIA_MAX_SAMPLES", 1000)
    conf_max_samples = env_int("UNLEARN_CONF_MAX_SAMPLES", 1000)
    fisher_batches = env_int("UNLEARN_FISHER_BATCHES", 10)
    use_fisher_anchor = env_bool("UNLEARN_USE_FISHER", True)
    use_pcgrad = env_bool("UNLEARN_USE_PCGRAD", True)
    use_repair = env_bool("UNLEARN_USE_REPAIR", True)
    use_impair = env_bool("UNLEARN_USE_IMPAIR", True)
    lam_rep_retain = env_float("UNLEARN_LAM_REP_RETAIN", 0.2)
    lam_rep_forget = env_float("UNLEARN_LAM_REP_FORGET", 0.05)
    use_rep_hooks = env_bool("UNLEARN_USE_REP_HOOKS", True)
    rep_layer_indices = None if use_rep_hooks else []
    print(
        "[Unlearn Config] "
        f"method={method_name}, forget_index={data}, forget_patient={specified_idx}, "
        f"epochs={epochs}, batch={batch_size}, eval_batch={eval_batch_size}, eval_cap={eval_sample_cap}, eval_every={eval_every}, "
        f"retain_floor={retain_floor}, target_mia={target_mia}, mia_samples={mia_max_samples}, "
        f"conf_samples={conf_max_samples}, fisher={use_fisher_anchor}, fisher_batches={fisher_batches}, "
        f"pcgrad={use_pcgrad}, repair={use_repair}, impair={use_impair}, lora={use_lora}, "
        f"train_proj_head={train_proj_head}, save_conf_plots={save_conf_plots}"
    )

    if env_bool("UNLEARN_PRECHECK_ONLY", False):
        precheck_forward_once(amodel, forget_dataloader, class_num, device, "forget")
        precheck_forward_once(amodel, obtain_dataloader, class_num, device, "retain")
        precheck_forward_once(amodel, test_dataloader, class_num, device, "test")
        print("[Precheck] all forward checks passed; exit because UNLEARN_PRECHECK_ONLY=1", flush=True)
        sys.exit(0)

    # 1）遗忘前：画置信度/分布对比图
    # -------- 遗忘前（Before）：计算一次精度（用于二分类论文对比表）--------
    _, before_retain_acc, _ = evaluate(amodel, obtain_dataloader, weights, class_num, device)
    _, before_forget_acc, _ = evaluate(amodel, forget_dataloader, weights, class_num, device)
    _, before_test_acc, _ = evaluate(amodel, test_dataloader, weights, class_num, device)
    before_acc = {
        "retain_acc": float(before_retain_acc),
        "forget_acc": float(before_forget_acc),
        "test_acc": float(before_test_acc),
    }
    # 提示：要同时得到“二分类&五分类”两套置信度图，请分别运行两次（class_num=2 与 class_num=5）。

    if save_conf_plots:
        caculate_conf(
            amodel, fig_name, "Before Forgetting",
            forget_dataloader, obtain_dataloader, test_dataloader, class_num, device
        )

    # 2）执行机器遗忘：NIR（Impair–Repair + KD + Anchor + 表示约束）
    # Time(s) 统计完整遗忘过程：训练更新 + 周期评估 + MIA/置信度计算。
    sync_cuda_if_needed(device)
    unlearn_start_time = time.perf_counter()

    unlearn_result, metrics_history, epoch_timing_history = blindspot_unlearner_nir(
        amodel, teacher_model,
        train_forget_dataloader, train_retain_dataloader,
        forget_dataloader, obtain_dataloader, test_dataloader,
        epochs, optimizer, weights,
        class_num, bestsavename, lastname, device,
        T_forget=5.0,
        T_kd=2.0,
        lam_forget=1.0,
        lam_ng=env_float("UNLEARN_LAM_NG", 0.0),
        k_forget=env_int("UNLEARN_K_FORGET", 1),
        retain_floor=retain_floor,
        adaptive_k_forget=env_bool("UNLEARN_ADAPTIVE_K_FORGET", False),
        k_forget_max=env_int("UNLEARN_K_FORGET_MAX", env_int("UNLEARN_K_FORGET", 1)),
        use_pcgrad=use_pcgrad,
        use_repair=use_repair,
        use_impair=use_impair,
        use_fisher_anchor=use_fisher_anchor,
        fisher_batches=fisher_batches,
        forget_warmup_epochs=env_int("UNLEARN_FORGET_WARMUP_EPOCHS", 2),
        k_forget_warmup=env_int("UNLEARN_K_FORGET_WARMUP", 1),
        forget_repeat=env_int("UNLEARN_FORGET_REPEAT", 1),
        target_mia=target_mia,
        retain_patience=4,
        lam_ce=env_float("UNLEARN_LAM_CE", 0.5),
        lam_kd=env_float("UNLEARN_LAM_KD", 1.0),
        lam_anchor=env_float("UNLEARN_LAM_ANCHOR", 1e-4),
        rep_layer_indices=rep_layer_indices,
        lam_rep_retain=lam_rep_retain,
        lam_rep_forget=lam_rep_forget,
        eval_every=eval_every,
        mia_max_samples=mia_max_samples,
        conf_max_samples=conf_max_samples,
        # 非对称处理：retain 保持干净，forget 侧做更强 SpecAugment
        use_asymmetric_processing=False,
        forget_time_mask_param=30,
        forget_freq_mask_param=12,
        forget_num_time_masks=2,
        forget_num_freq_masks=2,
        forget_noise_std=0.0,
    )

    sync_cuda_if_needed(device)
    unlearning_time_s = time.perf_counter() - unlearn_start_time
    print(f"[Efficiency] unlearning_time_s={unlearning_time_s:.4f}", flush=True)

    # 为方法对比补充统一元数据。该步骤只修改日志字典，不改变模型。
    for row in metrics_history:
        row.setdefault("method", method_name)
        row.setdefault("forget_index", int(data))
        row.setdefault("forget_patient", str(specified_idx))

    epoch_timing_summary = summarize_epoch_timing(epoch_timing_history)
    epoch_timing_csv = unique_path(
        os.path.join(artifact_dir, f"{exp_name}_{run_tag}_epoch_timing.csv")
    )
    save_epoch_timing_csv(
        epoch_timing_csv, epoch_timing_history,
        method=method_name, forget_index=int(data), forget_patient=str(specified_idx)
    )
    print(f"[Saved] epoch_timing_csv -> {epoch_timing_csv}", flush=True)

    # 加载 S 指标最佳的权重（你的原评估逻辑）
    # 优先加载“保留精度约束下 MIA-AUC 最低”的权重（更符合机器遗忘目标）
    bestmia_savename = bestsavename.replace('.pth', '_bestmia.pth')
    if os.path.exists(bestmia_savename):
        print(f"[Load] 使用 Best-MIA 权重: {bestmia_savename}")
        amodel.load_state_dict(torch.load(bestmia_savename, map_location=device))
    else:
        print(f"[Load] 未找到 Best-MIA 权重，退回加载 best_s: {bestsavename}")
        amodel.load_state_dict(torch.load(bestsavename, map_location=device))

    # -------- Final-BestMIA：置信度表格 & JS散度（Forget vs Test）& MIA-AUC --------
    mia_final = mia_auc(amodel, forget_dataloader, test_dataloader, class_num, device,
                        score_type='neg_loss', max_samples=mia_max_samples, balance=True)
    retain_conf_f = collect_max_conf(amodel, obtain_dataloader, class_num, device, max_samples=conf_max_samples)
    forget_conf_f = collect_max_conf(amodel, forget_dataloader, class_num, device, max_samples=conf_max_samples)
    test_conf_f = collect_max_conf(amodel, test_dataloader, class_num, device, max_samples=conf_max_samples)
    tab_f = confidence_table(retain_conf_f, forget_conf_f, test_conf_f)
    print_conf_table("Final-BestMIA-Metrics", tab_f)
    print(f"[Final-BestMIA] mia_auc={mia_final:.4f}  （越接近0.5越好）")
    # -------- 保存 metrics：CSV + 曲线图PNG（与 bestmia 权重同目录）--------
    # 额外再评估一次 bestmia 模型的 acc/f1，便于论文直接对比
    _, final_retain_acc, final_retain_f1 = evaluate(amodel, obtain_dataloader, weights, class_num, device)
    _, final_forget_acc, final_forget_f1 = evaluate(amodel, forget_dataloader, weights, class_num, device)
    _, final_test_acc, final_test_f1 = evaluate(amodel, test_dataloader, weights, class_num, device)

    # ============================================================
    # 论文指标汇总：仅做旁路统计，不改变任何训练、优化或模型选择逻辑。
    # Delta 指标统一定义为 after - before。
    # MIA-Gap = |MIA-AUC - 0.5|，越小越接近随机猜测。
    # ============================================================
    before_mia_auc = float(metrics_history[0]["mia_auc"])
    delta_mia_auc = float(mia_final - before_mia_auc)
    delta_retain_acc = float(final_retain_acc - before_retain_acc)

    mia_gap_before = float(abs(before_mia_auc - 0.5))
    mia_gap_after = float(abs(mia_final - 0.5))
    delta_mia_gap = float(mia_gap_after - mia_gap_before)

    paper_metrics = {
        # 基本信息：用于横向比较不同机器遗忘方法和不同待遗忘患者
        "method": method_name,
        "forget_index": int(data),
        "run_name": exp_name,
        "forget_patient": str(specified_idx),

        # 保留性能
        "retain_acc": float(final_retain_acc),
        "retain_f1": float(final_retain_f1),

        # 遗忘效果
        "forget_acc": float(final_forget_acc),
        "forget_f1": float(final_forget_f1),

        # 泛化能力
        "test_acc": float(final_test_acc),
        "test_f1": float(final_test_f1),

        # 隐私风险
        "mia_auc_before": float(before_mia_auc),
        "mia_auc_after": float(mia_final),
        "delta_mia_auc": float(delta_mia_auc),
        "mia_gap_before": float(mia_gap_before),
        "mia_gap_after": float(mia_gap_after),
        "delta_mia_gap": float(delta_mia_gap),

        # 计算效率
        "unlearning_time_s": float(unlearning_time_s),
        "executed_epochs": int(epoch_timing_summary["executed_epochs"]),
        "avg_epoch_time_s": float(epoch_timing_summary["avg_epoch_time_s"]),
        "avg_epoch_train_time_s": float(epoch_timing_summary["avg_epoch_train_time_s"]),
        "avg_epoch_eval_time_s": float(epoch_timing_summary["avg_epoch_eval_time_s"]),

        # 参数效率：Student Model only
        "trainable_params": int(param_stats["trainable_params"]),
        "total_params": int(param_stats["total_params"]),
        "trainable_params_ratio": float(param_stats["trainable_params_ratio"]),
        "trainable_params_ratio_pct": float(param_stats["trainable_params_ratio_pct"]),

        # 副作用控制
        "retain_acc_before": float(before_retain_acc),
        "retain_acc_after": float(final_retain_acc),
        "delta_retain_acc": float(delta_retain_acc),
    }

    paper_metrics_csv = unique_path(
        os.path.join(artifact_dir, f"{exp_name}_{run_tag}_paper_metrics_summary.csv")
    )
    save_paper_metrics_summary(paper_metrics_csv, paper_metrics)
    print(f"[Saved] paper_metrics_summary -> {paper_metrics_csv}", flush=True)
    print_paper_metrics_summary(paper_metrics)
    summary_csv = os.environ.get("UNLEARN_SUMMARY_CSV", "").strip()
    if summary_csv:
        append_paper_metrics_summary(summary_csv, paper_metrics)
        print(f"[Saved] summary_csv_append -> {summary_csv}", flush=True)

    # -------- 二分类：生成“遗忘前后精度对比表”（CSV + PNG）--------
    if class_num == 2:
        try:
            after_acc = {
                "retain_acc": float(final_retain_acc),
                "forget_acc": float(final_forget_acc),
                "test_acc": float(final_test_acc),
            }
            acc_csv = unique_path(os.path.join(artifact_dir, f"{class_num}分类data{data}_acc_compare_{run_tag}.csv"))
            acc_png = unique_path(os.path.join(artifact_dir, f"{class_num}分类data{data}_acc_compare_{run_tag}.png"))
            save_acc_compare_table(acc_csv, acc_png, before_acc, after_acc)
            print(f"[Saved] acc_compare_csv -> {acc_csv}")
            print(f"[Saved] acc_compare_png -> {acc_png}")
        except Exception as _e:
            print(f"[Warn] 生成二分类精度对比表失败：{_e}")

    # 将 Final-BestMIA 的指标写入一行，形成“Before vs After”的可复现实验记录
    metrics_history.append({
        "method": method_name,
        "forget_index": int(data),
        "forget_patient": str(specified_idx),
        "epoch": "final_bestmia",
        "unlearning_time_s": float(unlearning_time_s),
        "retain_acc": float(final_retain_acc),
        "retain_f1": float(final_retain_f1),
        "forget_acc": float(final_forget_acc),
        "forget_f1": float(final_forget_f1),
        "test_acc": float(final_test_acc),
        "test_f1": float(final_test_f1),
        "s": "",
        "mia_auc": float(mia_final),
        "mia_auc_before": float(before_mia_auc),
        "delta_mia_auc": float(delta_mia_auc),
        "mia_gap_before": float(mia_gap_before),
        "mia_gap_after": float(mia_gap_after),
        "delta_mia_gap": float(delta_mia_gap),
        "trainable_params": int(param_stats["trainable_params"]),
        "total_params": int(param_stats["total_params"]),
        "trainable_params_ratio": float(param_stats["trainable_params_ratio"]),
        "trainable_params_ratio_pct": float(param_stats["trainable_params_ratio_pct"]),
        "retain_acc_before": float(before_retain_acc),
        "retain_acc_after": float(final_retain_acc),
        "delta_retain_acc": float(delta_retain_acc),
        "retain_mean_conf": tab_f["Retain"][0],
        "retain_max_conf": tab_f["Retain"][1],
        "forget_mean_conf": tab_f["Forget"][0],
        "forget_max_conf": tab_f["Forget"][1],
        "test_mean_conf": tab_f["Test"][0],
        "test_max_conf": tab_f["Test"][1],
    })
    # metrics 文件：统一放到 artifacts 目录，并在文件名中加入 run_tag，避免多次运行互相覆盖
    _metrics_prefix_path = bestmia_savename if os.path.exists(bestmia_savename) else bestsavename
    _metrics_prefix = os.path.basename(_metrics_prefix_path).replace('.pth', '')
    metrics_csv = unique_path(os.path.join(artifact_dir, f"{_metrics_prefix}_{run_tag}_metrics.csv"))
    metrics_png = unique_path(os.path.join(artifact_dir, f"{_metrics_prefix}_{run_tag}_metrics.png"))
    save_metrics_history_csv(metrics_csv, metrics_history)
    plot_metrics_curves(metrics_png, metrics_history)
    print(f"[Saved] metrics_csv -> {metrics_csv}")
    print(f"[Saved] metrics_png -> {metrics_png}")
    # 3）遗忘后：再画一张图做 before/after 对比
    if save_conf_plots:
        caculate_conf(
            amodel, fig_name, "After Forgetting",
            forget_dataloader, obtain_dataloader, test_dataloader, class_num, device
        )

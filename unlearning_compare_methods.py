#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified comparison launcher for patient-level machine unlearning baselines.

Design principle
----------------
This file DOES NOT modify the existing Ours-Full training implementation.
When UNLEARN_BASELINE_MODE=ours_full, it directly executes the original
`unlearning2_with_method_epoch_timing.py` file unchanged.

The additional baseline modes use independent, deliberately simple training loops:
  - original : evaluation only, no parameter update
  - finetune : retain-set CE only
  - neggrad  : forget-set negative CE only
  - kl       : forget-set Uniform-KL only
  - retrain  : delegated to a separate original-training script via RETRAIN_SCRIPT

The simple trainable baselines use the same LoRA injection range as Ours-Full by
default, so their trainable-parameter budgets remain small and transparent.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

# Reuse data processing, model loading, evaluation, logging, LoRA injection and
# metric utilities from the user's existing file. Importing the module does not
# enter its __main__ branch.
import unlearning2_with_method_epoch_timing as core


SUPPORTED_MODES = {"original", "finetune", "neggrad", "kl", "ours_full", "retrain"}
MODE_ALIASES = {
    "ours": "ours_full",
    "full": "ours_full",
    "ours-full": "ours_full",
    "ours_full": "ours_full",
    "fine-tune": "finetune",
    "fine_tune": "finetune",
    "ng": "neggrad",
    "uniform-kl": "kl",
    "uniform_kl": "kl",
}
DEFAULT_METHOD_NAMES = {
    "original": "Original",
    "finetune": "FineTune-LoRA",
    "neggrad": "NegGrad-LoRA",
    "kl": "KL-LoRA",
    "ours_full": "Ours-Full",
    "retrain": "Retrain-Full",
}


def _mode() -> str:
    raw = os.environ.get("UNLEARN_BASELINE_MODE", "ours_full").strip().lower()
    mode = MODE_ALIASES.get(raw, raw)
    if mode not in SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported UNLEARN_BASELINE_MODE={raw!r}. "
            f"Choose one of: {sorted(SUPPORTED_MODES)}"
        )
    return mode


def _method_name(mode: str) -> str:
    return os.environ.get("UNLEARN_METHOD", "").strip() or DEFAULT_METHOD_NAMES[mode]


def _weights_for(class_num: int) -> torch.Tensor:
    if class_num == 2:
        return torch.FloatTensor([0.50, 0.50])
    if class_num == 3:
        return torch.FloatTensor([0.20, 0.50, 0.30])
    if class_num == 5:
        return torch.FloatTensor([0.05, 0.15, 0.10, 0.50, 0.20])
    raise ValueError(f"Unsupported class_num={class_num}")


def _new_model_for_simple_baseline(
    *,
    class_num: int,
    num_lays: int,
    device: torch.device,
    use_lora: bool,
) -> torch.nn.Module:
    """Load the same base checkpoint and prepare a small-parameter baseline.

    For finetune / neggrad / kl, only LoRA matrices are trained. ProjectionHead is
    intentionally not attached because these strict baselines do not use
    representation losses. This avoids counting unused parameters as trainable.
    """
    model = core.load_base_model_for_unlearning(core.BASE_MODEL_PATH, class_num, num_lays, device)

    for p in model.parameters():
        p.requires_grad = False

    if use_lora:
        core.inject_lora(
            model,
            class_num=class_num,
            last_k=core.env_int("UNLEARN_LORA_LAST_K", 2),
            r=core.env_int("UNLEARN_LORA_R", 8),
            alpha=core.env_int("UNLEARN_LORA_ALPHA", 16),
            dropout=core.env_float("UNLEARN_LORA_DROPOUT", 0.05),
            scope=os.environ.get("UNLEARN_LORA_SCOPE", "narrow").strip() or "narrow",
            include_out_linear=core.env_bool("UNLEARN_LORA_INCLUDE_OUT", True),
            verbose=True,
        )
        for name, p in model.named_parameters():
            if ("lora_A" in name) or ("lora_B" in name):
                p.requires_grad = True
    else:
        raise ValueError(
            "Strict simple baselines require trainable parameters. "
            "Keep UNLEARN_USE_LORA=1, or implement an explicitly named full-parameter baseline."
        )

    return model


def _make_dataloaders(
    *,
    train_path: str,
    test_path: str,
    patient_id: str,
    train_batch_size: int,
    eval_batch_size: int,
    eval_sample_cap: int,
    num_workers: int,
    pin_memory: bool,
):
    test_dataset = core.dataset_for_dir(test_path)
    test_loader = DataLoader(
        core.maybe_cap_dataset(test_dataset, eval_sample_cap),
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=core.collate_fn,
    )

    forget_path = os.path.join(train_path, patient_id)
    forget_dataset = core.dataset_for_dir(forget_path)
    forget_eval_dataset = core.maybe_cap_dataset(forget_dataset, eval_sample_cap)
    train_forget_loader = DataLoader(
        forget_dataset,
        batch_size=train_batch_size,
        sampler=core.get_balanced_sampler(forget_dataset),
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=core.collate_fn,
    )
    forget_loader = DataLoader(
        forget_eval_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=core.collate_fn,
    )

    retain_dataset = core.train_dataset_for_patient(train_path, patient_id, include=False)
    retain_eval_dataset = core.maybe_cap_dataset(retain_dataset, eval_sample_cap)
    train_retain_loader = DataLoader(
        retain_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=core.collate_fn,
    )
    retain_loader = DataLoader(
        retain_eval_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=core.collate_fn,
    )

    return train_forget_loader, train_retain_loader, forget_loader, retain_loader, test_loader


def _evaluate_all(
    model: torch.nn.Module,
    retain_loader,
    forget_loader,
    test_loader,
    weights: torch.Tensor,
    class_num: int,
    device: torch.device,
    mia_max_samples: int,
    conf_max_samples: int,
) -> Dict[str, float]:
    _, retain_acc, retain_f1 = core.evaluate(model, retain_loader, weights, class_num, device)
    _, forget_acc, forget_f1 = core.evaluate(model, forget_loader, weights, class_num, device)
    _, test_acc, test_f1 = core.evaluate(model, test_loader, weights, class_num, device)
    mia = core.mia_auc(
        model,
        forget_loader,
        test_loader,
        class_num,
        device,
        score_type="neg_loss",
        max_samples=mia_max_samples,
        balance=True,
    )

    retain_conf = core.collect_max_conf(model, retain_loader, class_num, device, max_samples=conf_max_samples)
    forget_conf = core.collect_max_conf(model, forget_loader, class_num, device, max_samples=conf_max_samples)
    test_conf = core.collect_max_conf(model, test_loader, class_num, device, max_samples=conf_max_samples)
    conf = core.confidence_table(retain_conf, forget_conf, test_conf)

    return {
        "retain_acc": float(retain_acc),
        "retain_f1": float(retain_f1),
        "forget_acc": float(forget_acc),
        "forget_f1": float(forget_f1),
        "test_acc": float(test_acc),
        "test_f1": float(test_f1),
        "mia_auc": float(mia),
        "retain_mean_conf": conf["Retain"][0],
        "retain_max_conf": conf["Retain"][1],
        "forget_mean_conf": conf["Forget"][0],
        "forget_max_conf": conf["Forget"][1],
        "test_mean_conf": conf["Test"][0],
        "test_max_conf": conf["Test"][1],
    }


def _metric_row(
    *,
    method_name: str,
    forget_index: int,
    patient_id: str,
    epoch,
    values: Dict[str, float],
    timing: Optional[Dict[str, float]] = None,
) -> Dict:
    row = {
        "method": method_name,
        "forget_index": int(forget_index),
        "forget_patient": str(patient_id),
        "epoch": epoch,
    }
    if timing:
        row.update(timing)
    row.update(values)
    return row


def _baseline_loss(mode: str, model, batch, class_num: int, device: torch.device) -> torch.Tensor:
    wavs, labels, _, _ = batch
    feat, lengths = core._to_padded_batch(wavs, device)
    logits = model(feat, lengths)

    if mode == "finetune":
        labels = torch.LongTensor(core.convert_labels(labels, class_num)).to(device)
        return F.cross_entropy(logits, labels)
    if mode == "neggrad":
        labels = torch.LongTensor(core.convert_labels(labels, class_num)).to(device)
        return -F.cross_entropy(logits, labels)
    if mode == "kl":
        return core.uniform_kl(
            logits,
            class_num=class_num,
            T=core.env_float("UNLEARN_KL_T", 5.0),
        )
    raise ValueError(f"Unsupported simple baseline mode={mode}")


def _save_outputs(
    *,
    model: torch.nn.Module,
    mode: str,
    method_name: str,
    forget_index: int,
    patient_id: str,
    exp_name: str,
    artifact_dir: str,
    run_tag: str,
    param_stats: Dict,
    before: Dict[str, float],
    after: Dict[str, float],
    metrics_history: List[Dict],
    epoch_timing_history: List[Dict],
    unlearning_time_s: float,
) -> Dict:
    timing_summary = core.summarize_epoch_timing(epoch_timing_history)
    before_mia = float(before["mia_auc"])
    after_mia = float(after["mia_auc"])
    delta_mia = after_mia - before_mia
    mia_gap_before = abs(before_mia - 0.5)
    mia_gap_after = abs(after_mia - 0.5)
    delta_mia_gap = mia_gap_after - mia_gap_before
    delta_retain = float(after["retain_acc"] - before["retain_acc"])

    paper_metrics = {
        "method": method_name,
        "forget_index": int(forget_index),
        "run_name": exp_name,
        "forget_patient": str(patient_id),
        "retain_acc": float(after["retain_acc"]),
        "retain_f1": float(after["retain_f1"]),
        "forget_acc": float(after["forget_acc"]),
        "forget_f1": float(after["forget_f1"]),
        "test_acc": float(after["test_acc"]),
        "test_f1": float(after["test_f1"]),
        "mia_auc_before": before_mia,
        "mia_auc_after": after_mia,
        "delta_mia_auc": float(delta_mia),
        "mia_gap_before": float(mia_gap_before),
        "mia_gap_after": float(mia_gap_after),
        "delta_mia_gap": float(delta_mia_gap),
        "unlearning_time_s": float(unlearning_time_s),
        "executed_epochs": int(timing_summary["executed_epochs"]),
        "avg_epoch_time_s": float(timing_summary["avg_epoch_time_s"]),
        "avg_epoch_train_time_s": float(timing_summary["avg_epoch_train_time_s"]),
        "avg_epoch_eval_time_s": float(timing_summary["avg_epoch_eval_time_s"]),
        "trainable_params": int(param_stats["trainable_params"]),
        "total_params": int(param_stats["total_params"]),
        "trainable_params_ratio": float(param_stats["trainable_params_ratio"]),
        "trainable_params_ratio_pct": float(param_stats["trainable_params_ratio_pct"]),
        "retain_acc_before": float(before["retain_acc"]),
        "retain_acc_after": float(after["retain_acc"]),
        "delta_retain_acc": float(delta_retain),
    }

    metrics_history.append(
        _metric_row(
            method_name=method_name,
            forget_index=forget_index,
            patient_id=patient_id,
            epoch="final_bestmia",
            values={
                **after,
                "mia_auc_before": before_mia,
                "delta_mia_auc": delta_mia,
                "mia_gap_before": mia_gap_before,
                "mia_gap_after": mia_gap_after,
                "delta_mia_gap": delta_mia_gap,
                "unlearning_time_s": float(unlearning_time_s),
                "trainable_params": int(param_stats["trainable_params"]),
                "total_params": int(param_stats["total_params"]),
                "trainable_params_ratio": float(param_stats["trainable_params_ratio"]),
                "trainable_params_ratio_pct": float(param_stats["trainable_params_ratio_pct"]),
                "retain_acc_before": float(before["retain_acc"]),
                "retain_acc_after": float(after["retain_acc"]),
                "delta_retain_acc": float(delta_retain),
            },
        )
    )

    metrics_csv = core.unique_path(os.path.join(artifact_dir, f"{exp_name}_{run_tag}_metrics.csv"))
    metrics_png = core.unique_path(os.path.join(artifact_dir, f"{exp_name}_{run_tag}_metrics.png"))
    core.save_metrics_history_csv(metrics_csv, metrics_history)
    core.plot_metrics_curves(metrics_png, metrics_history)

    timing_csv = core.unique_path(os.path.join(artifact_dir, f"{exp_name}_{run_tag}_epoch_timing.csv"))
    core.save_epoch_timing_csv(
        timing_csv,
        epoch_timing_history,
        method=method_name,
        forget_index=int(forget_index),
        forget_patient=str(patient_id),
    )

    summary_one = core.unique_path(os.path.join(artifact_dir, f"{exp_name}_{run_tag}_paper_metrics_summary.csv"))
    core.save_paper_metrics_summary(summary_one, paper_metrics)

    summary_csv = os.environ.get("UNLEARN_SUMMARY_CSV", "").strip()
    if summary_csv:
        core.append_paper_metrics_summary(summary_csv, paper_metrics)
        print(f"[Saved] summary_csv_append -> {summary_csv}", flush=True)

    print(f"[Saved] metrics_csv -> {metrics_csv}", flush=True)
    print(f"[Saved] metrics_png -> {metrics_png}", flush=True)
    print(f"[Saved] epoch_timing_csv -> {timing_csv}", flush=True)
    print(f"[Saved] paper_metrics_summary -> {summary_one}", flush=True)
    core.print_paper_metrics_summary(paper_metrics)
    return paper_metrics


def run_original(
    *,
    model: torch.nn.Module,
    method_name: str,
    forget_index: int,
    patient_id: str,
    exp_name: str,
    artifact_dir: str,
    run_tag: str,
    retain_loader,
    forget_loader,
    test_loader,
    weights,
    class_num: int,
    device: torch.device,
    mia_max_samples: int,
    conf_max_samples: int,
):
    print("[Baseline] original: evaluation only; no parameter update", flush=True)
    core.sync_cuda_if_needed(device)
    start = time.perf_counter()
    values = _evaluate_all(
        model,
        retain_loader,
        forget_loader,
        test_loader,
        weights,
        class_num,
        device,
        mia_max_samples,
        conf_max_samples,
    )
    core.sync_cuda_if_needed(device)
    eval_time = time.perf_counter() - start
    print(f"[Original Evaluation] elapsed={eval_time:.4f}s", flush=True)

    total_params = sum(p.numel() for p in model.parameters())
    param_stats = {
        "total_params": int(total_params),
        "trainable_params": 0,
        "trainable_params_ratio": 0.0,
        "trainable_params_ratio_pct": 0.0,
    }
    metrics_history = [
        _metric_row(
            method_name=method_name,
            forget_index=forget_index,
            patient_id=patient_id,
            epoch=0,
            values=values,
        )
    ]
    _save_outputs(
        model=model,
        mode="original",
        method_name=method_name,
        forget_index=forget_index,
        patient_id=patient_id,
        exp_name=exp_name,
        artifact_dir=artifact_dir,
        run_tag=run_tag,
        param_stats=param_stats,
        before=values,
        after=values,
        metrics_history=metrics_history,
        epoch_timing_history=[],
        unlearning_time_s=0.0,
    )


def run_simple_baseline(
    *,
    mode: str,
    model: torch.nn.Module,
    method_name: str,
    forget_index: int,
    patient_id: str,
    exp_name: str,
    artifact_dir: str,
    run_tag: str,
    train_forget_loader,
    train_retain_loader,
    forget_loader,
    retain_loader,
    test_loader,
    weights,
    class_num: int,
    device: torch.device,
):
    epochs = core.env_int("UNLEARN_EPOCHS", 20)
    eval_every = max(1, core.env_int("UNLEARN_EVAL_EVERY", 2))
    retain_floor = core.env_float("UNLEARN_RETAIN_FLOOR", 0.80)
    retain_patience = core.env_int("UNLEARN_RETAIN_PATIENCE", 4)
    mia_max_samples = core.env_int("UNLEARN_MIA_MAX_SAMPLES", 1000)
    conf_max_samples = core.env_int("UNLEARN_CONF_MAX_SAMPLES", 1000)
    lr = core.env_float("UNLEARN_LR", 2e-5)

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters found for the baseline.")
    optimizer = torch.optim.Adam(params, lr=lr)
    param_stats = core.count_student_parameters(model)

    print(
        "[Baseline Config] "
        f"mode={mode}, method={method_name}, epochs={epochs}, lr={lr}, "
        f"eval_every={eval_every}, retain_floor={retain_floor}, "
        f"retain_patience={retain_patience}, mia_samples={mia_max_samples}, "
        f"conf_samples={conf_max_samples}, trainable_ratio={param_stats['trainable_params_ratio_pct']:.4f}%",
        flush=True,
    )

    core.sync_cuda_if_needed(device)
    total_start = time.perf_counter()
    before = _evaluate_all(
        model,
        retain_loader,
        forget_loader,
        test_loader,
        weights,
        class_num,
        device,
        mia_max_samples,
        conf_max_samples,
    )
    print(
        f"[Before] retain_acc={before['retain_acc']:.4f}, retain_f1={before['retain_f1']:.4f}, "
        f"forget_acc={before['forget_acc']:.4f}, forget_f1={before['forget_f1']:.4f}, "
        f"test_acc={before['test_acc']:.4f}, test_f1={before['test_f1']:.4f}, "
        f"mia_auc={before['mia_auc']:.4f}",
        flush=True,
    )

    metrics_history: List[Dict] = [
        _metric_row(
            method_name=method_name,
            forget_index=forget_index,
            patient_id=patient_id,
            epoch=0,
            values=before,
        )
    ]
    epoch_timing_history: List[Dict] = []
    cumulative = 0.0
    best_mia = float("inf")
    best_path = f"./log1/{exp_name}_bestmia.pth"
    last_path = f"./log1/{exp_name}_last.pth"
    retain_bad_epochs = 0

    train_loader = train_retain_loader if mode == "finetune" else train_forget_loader

    for epoch in range(epochs):
        core.sync_cuda_if_needed(device)
        epoch_start = time.perf_counter()
        model.train()

        for batch in train_loader:
            loss = _baseline_loss(mode, model, batch, class_num, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

        core.sync_cuda_if_needed(device)
        train_time = time.perf_counter() - epoch_start
        should_eval = ((epoch + 1) % eval_every == 0) or ((epoch + 1) == epochs)
        if not should_eval:
            total_time = float(train_time)
            cumulative += total_time
            epoch_timing_history.append({
                "epoch": int(epoch + 1),
                "did_full_eval": 0,
                "epoch_train_time_s": float(train_time),
                "epoch_eval_time_s": 0.0,
                "epoch_total_time_s": total_time,
                "cumulative_epoch_time_s": float(cumulative),
            })
            print(
                f"[Epoch {epoch + 1}/{epochs}] train step done; skip full eval "
                f"(eval_every={eval_every}) | train_time={train_time:.4f}s",
                flush=True,
            )
            continue

        core.sync_cuda_if_needed(device)
        eval_start = time.perf_counter()
        now = _evaluate_all(
            model,
            retain_loader,
            forget_loader,
            test_loader,
            weights,
            class_num,
            device,
            mia_max_samples,
            conf_max_samples,
        )
        core.sync_cuda_if_needed(device)
        eval_time = time.perf_counter() - eval_start
        total_time = time.perf_counter() - epoch_start
        cumulative += total_time
        timing = {
            "did_full_eval": 1,
            "epoch_train_time_s": float(train_time),
            "epoch_eval_time_s": float(eval_time),
            "epoch_total_time_s": float(total_time),
            "cumulative_epoch_time_s": float(cumulative),
        }
        epoch_timing_history.append({"epoch": int(epoch + 1), **timing})
        metrics_history.append(
            _metric_row(
                method_name=method_name,
                forget_index=forget_index,
                patient_id=patient_id,
                epoch=int(epoch + 1),
                values=now,
                timing=timing,
            )
        )
        print(
            f"[Epoch {epoch + 1}/{epochs}] "
            f"retain_acc={now['retain_acc']:.4f}, retain_f1={now['retain_f1']:.4f}, "
            f"forget_acc={now['forget_acc']:.4f}, forget_f1={now['forget_f1']:.4f}, "
            f"test_acc={now['test_acc']:.4f}, test_f1={now['test_f1']:.4f}, "
            f"mia_auc={now['mia_auc']:.4f} | train_time={train_time:.4f}s, "
            f"eval_time={eval_time:.4f}s, total_time={total_time:.4f}s",
            flush=True,
        )

        if now["retain_acc"] >= retain_floor:
            retain_bad_epochs = 0
            # Keep the same checkpoint-selection policy as the user's current Ours-Full code:
            # choose the numerically smallest MIA-AUC under the retain constraint.
            if now["mia_auc"] < best_mia:
                best_mia = float(now["mia_auc"])
                torch.save(model.state_dict(), best_path)
                print(f"    [Save Best-MIA] mia_auc={best_mia:.4f} -> {best_path}", flush=True)
        else:
            retain_bad_epochs += 1
            print(
                f"    [Warn] retain_acc={now['retain_acc']:.4f} < retain_floor={retain_floor:.2f} "
                f"(bad_epochs={retain_bad_epochs}/{retain_patience})",
                flush=True,
            )

        if retain_bad_epochs >= retain_patience:
            print("    [EarlyStop] retain accuracy stayed below the floor; stop baseline training.", flush=True)
            break

    torch.save(model.state_dict(), last_path)
    chosen_path = best_path if os.path.exists(best_path) else last_path
    print(f"[Load] baseline checkpoint -> {chosen_path}", flush=True)
    model.load_state_dict(torch.load(chosen_path, map_location=device))

    after = _evaluate_all(
        model,
        retain_loader,
        forget_loader,
        test_loader,
        weights,
        class_num,
        device,
        mia_max_samples,
        conf_max_samples,
    )
    core.sync_cuda_if_needed(device)
    unlearning_time_s = time.perf_counter() - total_start

    _save_outputs(
        model=model,
        mode=mode,
        method_name=method_name,
        forget_index=forget_index,
        patient_id=patient_id,
        exp_name=exp_name,
        artifact_dir=artifact_dir,
        run_tag=run_tag,
        param_stats=param_stats,
        before=before,
        after=after,
        metrics_history=metrics_history,
        epoch_timing_history=epoch_timing_history,
        unlearning_time_s=unlearning_time_s,
    )


def _run_retrain_delegate() -> None:
    """Delegate retraining to the user's original full-training script.

    A scientifically valid Retrain-Full baseline must reuse the original training
    pipeline after removing the target patient. This wrapper refuses to silently
    substitute a simplified CE-only loop.
    """
    script = os.environ.get("RETRAIN_SCRIPT", "").strip()
    if not script:
        raise RuntimeError(
            "UNLEARN_BASELINE_MODE=retrain requires RETRAIN_SCRIPT=/path/to/your_original_training_script.py. "
            "Retrain-Full must be executed with the original training pipeline on the retain set. "
            "A simplified replacement would not be a rigorous retraining baseline."
        )
    script_path = Path(script).expanduser().resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"RETRAIN_SCRIPT does not exist: {script_path}")
    print(f"[Dispatch] retrain -> {script_path}", flush=True)
    os.execvpe(sys.executable, [sys.executable, "-u", str(script_path)], os.environ.copy())


def main() -> None:
    mode = _mode()
    method_name = _method_name(mode)
    print(f"[Compare Launcher] mode={mode}, method={method_name}", flush=True)

    # Preserve Ours-Full byte-for-byte: execute the user's current script directly.
    if mode == "ours_full":
        target = Path(__file__).with_name("unlearning2_with_method_epoch_timing.py")
        if not target.exists():
            raise FileNotFoundError(
                f"Cannot find {target}. Place this launcher next to unlearning2_with_method_epoch_timing.py."
            )
        env = os.environ.copy()
        env.setdefault("UNLEARN_METHOD", method_name)
        print(f"[Dispatch] ours_full -> {target} (original training logic unchanged)", flush=True)
        os.execvpe(sys.executable, [sys.executable, "-u", str(target)], env)

    if mode == "retrain":
        _run_retrain_delegate()

    seed = core.env_int("UNLEARN_SEED", 42)
    core.setup_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}", flush=True)

    class_num = core.env_int("UNLEARN_CLASS_NUM", 2)
    num_lays = core.env_int("UNLEARN_NUM_LAYERS", 6)
    weights = _weights_for(class_num)
    forget_index = core.env_int("UNLEARN_FORGET_INDEX", 0)

    train_path = core.TRAIN_SPLIT_DIR
    test_path = core.TEST_DIR
    patients = np.array(sorted(
        d for d in os.listdir(train_path)
        if os.path.isdir(os.path.join(train_path, d))
    ))
    if len(patients) == 0:
        raise RuntimeError(f"No patients found in {train_path}")
    patient_id = str(patients[forget_index % len(patients)])
    print(f"[Forget Patient] index={forget_index}, patient={patient_id}", flush=True)

    train_batch_size = core.env_int("UNLEARN_BATCH_SIZE", 2)
    eval_batch_size = core.env_int("UNLEARN_EVAL_BATCH_SIZE", 16)
    eval_sample_cap = core.env_int("UNLEARN_EVAL_SAMPLE_CAP", 1000)
    num_workers = core.env_int("UNLEARN_NUM_WORKERS", 0)
    pin_memory = core.env_bool("UNLEARN_PIN_MEMORY", False)
    mia_max_samples = core.env_int("UNLEARN_MIA_MAX_SAMPLES", 1000)
    conf_max_samples = core.env_int("UNLEARN_CONF_MAX_SAMPLES", 1000)

    train_forget_loader, train_retain_loader, forget_loader, retain_loader, test_loader = _make_dataloaders(
        train_path=train_path,
        test_path=test_path,
        patient_id=patient_id,
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        eval_sample_cap=eval_sample_cap,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    run_name = os.environ.get("UNLEARN_RUN_NAME", "").strip()
    if not run_name:
        run_name = f"{method_name.lower().replace('-', '_')}_idx{forget_index}_{core.new_run_tag()}"
    exp_name = run_name
    bestsavename = f"./log1/{exp_name}_best.pth"
    artifact_dir = core.make_artifact_dir(bestsavename, subdir="artifacts")
    run_tag = core.new_run_tag()
    print(f"[Run Name] {exp_name}", flush=True)
    print(f"[Artifacts] {artifact_dir} (run_tag={run_tag})", flush=True)

    if mode == "original":
        base_model = core.load_base_model_for_unlearning(core.BASE_MODEL_PATH, class_num, num_lays, device)
        run_original(
            model=base_model,
            method_name=method_name,
            forget_index=forget_index,
            patient_id=patient_id,
            exp_name=exp_name,
            artifact_dir=artifact_dir,
            run_tag=run_tag,
            retain_loader=retain_loader,
            forget_loader=forget_loader,
            test_loader=test_loader,
            weights=weights,
            class_num=class_num,
            device=device,
            mia_max_samples=mia_max_samples,
            conf_max_samples=conf_max_samples,
        )
        return

    model = _new_model_for_simple_baseline(
        class_num=class_num,
        num_lays=num_lays,
        device=device,
        use_lora=core.env_bool("UNLEARN_USE_LORA", True),
    )
    run_simple_baseline(
        mode=mode,
        model=model,
        method_name=method_name,
        forget_index=forget_index,
        patient_id=patient_id,
        exp_name=exp_name,
        artifact_dir=artifact_dir,
        run_tag=run_tag,
        train_forget_loader=train_forget_loader,
        train_retain_loader=train_retain_loader,
        forget_loader=forget_loader,
        retain_loader=retain_loader,
        test_loader=test_loader,
        weights=weights,
        class_num=class_num,
        device=device,
    )


if __name__ == "__main__":
    main()

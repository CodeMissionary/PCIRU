#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Retrain-Full wrapper for train2_fixed.py.

Purpose
-------
Create a patient-excluded *symlink view* of the cached dataset, run the user's
original full training script unchanged on that view, and evaluate the resulting
checkpoint with the same Retain / Forget / Test / MIA protocol used by
unlearning_compare_methods.py.

The wrapper does NOT edit train2_fixed.py and does NOT replace its training
loop. It only changes the training data visible to that script by excluding the
target patient directory from train_split_by_patient.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

import unlearning2_with_method_epoch_timing as core
import unlearning_compare_methods as compare


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _env_str(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _link(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.symlink_to(src, target_is_directory=src.is_dir())


def _safe_rebuild_view(view_root: Path, allowed_parent: Path) -> None:
    view_root = view_root.resolve(strict=False)
    allowed_parent = allowed_parent.resolve(strict=False)
    if allowed_parent not in view_root.parents:
        raise RuntimeError(
            f"Refuse to rebuild view outside allowed directory: view={view_root}, allowed_parent={allowed_parent}"
        )
    if view_root.exists() or view_root.is_symlink():
        shutil.rmtree(view_root)
    (view_root / "train_split_by_patient").mkdir(parents=True, exist_ok=True)


def build_excluded_cache_view(
    *,
    source_root: Path,
    view_parent: Path,
    forget_index: int,
) -> Dict[str, str]:
    """Build a lightweight cache-root view that excludes one patient.

    The original cached features are not copied. The view contains symlinks to
    all retained patient directories plus the original validation and test
    directories.
    """
    source_root = source_root.resolve()
    source_train = source_root / "train_split_by_patient"
    source_val = source_root / "validation"
    source_test = source_root / "test"

    for required in (source_train, source_val, source_test):
        if not required.exists():
            raise FileNotFoundError(f"Required cached-data path does not exist: {required}")

    patients: List[str] = sorted(p.name for p in source_train.iterdir() if p.is_dir())
    if not patients:
        raise RuntimeError(f"No patient directories found in {source_train}")

    target_patient = patients[forget_index % len(patients)]
    view_parent.mkdir(parents=True, exist_ok=True)
    view_root = view_parent / f"idx{forget_index}_{target_patient}"
    _safe_rebuild_view(view_root, view_parent)

    target_train = view_root / "train_split_by_patient"
    retained_patients = []
    for patient in patients:
        if patient == target_patient:
            continue
        _link(source_train / patient, target_train / patient)
        retained_patients.append(patient)

    _link(source_val, view_root / "validation")
    _link(source_test, view_root / "test")

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_root": str(source_root),
        "view_root": str(view_root),
        "forget_index": int(forget_index),
        "excluded_patient": str(target_patient),
        "original_patient_count": len(patients),
        "retained_patient_count": len(retained_patients),
    }
    with open(view_root / "retrain_view_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def build_train_command(
    *,
    train_script: Path,
    view_root: Path,
    run_name: str,
    log_dir: Path,
) -> List[str]:
    """Create the command for the unchanged train2_fixed.py pipeline."""
    return [
        sys.executable,
        "-u",
        str(train_script),
        "--class-num", str(_env_int("UNLEARN_CLASS_NUM", 2)),
        "--epochs", str(_env_int("RETRAIN_META_EPOCHS", 15)),
        "--pretrain-epochs", str(_env_int("RETRAIN_PRETRAIN_EPOCHS", 10)),
        "--pretrain-only", "0",
        "--skip-pretrain", "0",
        "--run-name", run_name,
        "--log-dir", str(log_dir),
        "--train-batch-size", str(_env_int("RETRAIN_TRAIN_BATCH_SIZE", 16)),
        "--eval-batch-size", str(_env_int("RETRAIN_EVAL_BATCH_SIZE", 16)),
        "--num-workers", str(_env_int("RETRAIN_NUM_WORKERS", 4)),
        "--pin-memory", str(_env_int("RETRAIN_PIN_MEMORY", 1)),
        "--cache-root", str(view_root),
        "--lr-adapter", str(_env_float("RETRAIN_LR_ADAPTER", 1e-5)),
        "--seed", str(_env_int("UNLEARN_SEED", 42)),
        "--num-lays", str(_env_int("UNLEARN_NUM_LAYERS", 6)),
        "--use-cmvn", str(_env_int("RETRAIN_USE_CMVN", 1)),
        "--use-augment", str(_env_int("RETRAIN_USE_AUGMENT", 1)),
        "--use-label-smoothing", str(_env_int("RETRAIN_USE_LABEL_SMOOTHING", 1)),
        "--label-smoothing", str(_env_float("RETRAIN_LABEL_SMOOTHING", 0.05)),
        # Threshold search is a post-training diagnostic. Default off for a fair
        # wall-clock retraining comparison; set RETRAIN_RUN_THRESHOLD_SEARCH=1
        # if you also want the original post-training threshold report.
        "--run-threshold-search", str(_env_int("RETRAIN_RUN_THRESHOLD_SEARCH", 0)),
        "--threshold-metrics", _env_str("RETRAIN_THRESHOLD_METRICS", "acc,f1"),
        "--noise-std", str(_env_float("RETRAIN_NOISE_STD", 0.01)),
        "--time-mask-ratio", str(_env_float("RETRAIN_TIME_MASK_RATIO", 0.08)),
        "--freq-mask-ratio", str(_env_float("RETRAIN_FREQ_MASK_RATIO", 0.08)),
        "--temporal-stride", str(_env_int("RETRAIN_TEMPORAL_STRIDE", 1)),
        "--max-frames", str(_env_int("RETRAIN_MAX_FRAMES", 0)),
        "--meta-forget-total", str(_env_int("RETRAIN_META_FORGET_TOTAL", 60)),
        "--meta-forget-val", str(_env_int("RETRAIN_META_FORGET_VAL", 12)),
        "--support-samples", str(_env_int("RETRAIN_SUPPORT_SAMPLES", 32)),
        "--query-samples", str(_env_int("RETRAIN_QUERY_SAMPLES", 64)),
        "--forget-support-patients", str(_env_int("RETRAIN_FORGET_SUPPORT_PATIENTS", 1)),
        "--retain-support-patients", str(_env_int("RETRAIN_RETAIN_SUPPORT_PATIENTS", 1)),
        "--forget-query-patients", str(_env_int("RETRAIN_FORGET_QUERY_PATIENTS", 2)),
        "--retain-query-patients", str(_env_int("RETRAIN_RETAIN_QUERY_PATIENTS", 2)),
        "--meta-body-train", str(_env_int("RETRAIN_META_BODY_TRAIN", 1)),
        "--eval-retain-forget", str(_env_int("RETRAIN_EVAL_RETAIN_FORGET", 1)),
        "--split-eval-sample-cap", str(_env_int("RETRAIN_SPLIT_EVAL_SAMPLE_CAP", 16)),
        "--split-eval-batch-size", str(_env_int("RETRAIN_SPLIT_EVAL_BATCH_SIZE", 16)),
    ]


def choose_checkpoint(log_dir: Path, run_name: str) -> Path:
    preferred = _env_str("RETRAIN_CHECKPOINT_KIND", "meta_best_valf1").lower()
    candidates = {
        "meta_best_valf1": log_dir / f"{run_name}_meta_best_valf1.pth",
        "meta_best_s": log_dir / f"{run_name}_meta_best_s.pth",
        "meta_last": log_dir / f"{run_name}_meta_last.pth",
    }
    ordered = [preferred, "meta_best_valf1", "meta_best_s", "meta_last"]
    checked = []
    for key in ordered:
        if key not in candidates or key in checked:
            continue
        checked.append(key)
        path = candidates[key]
        if path.exists():
            print(f"[Retrain Checkpoint] selected {key}: {path}", flush=True)
            return path
    raise FileNotFoundError(
        "Retrain finished but no expected adapter checkpoint was found. Checked: "
        + ", ".join(str(candidates[k]) for k in checked)
    )


def main() -> None:
    project_root = Path(__file__).resolve().parent
    forget_index = _env_int("UNLEARN_FORGET_INDEX", 0)
    class_num = _env_int("UNLEARN_CLASS_NUM", 2)
    num_lays = _env_int("UNLEARN_NUM_LAYERS", 6)
    method_name = _env_str("UNLEARN_METHOD", "Retrain-Full") or "Retrain-Full"
    run_name = _env_str("UNLEARN_RUN_NAME") or f"idx{forget_index}_retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    source_root = Path(
        _env_str(
            "RETRAIN_SOURCE_CACHE_ROOT",
            _env_str("DATA_ROOT", str(project_root / "data" / "all_data_cache_s4")),
        )
    ).expanduser().resolve()
    view_parent = Path(
        _env_str("RETRAIN_VIEW_PARENT", str(project_root / "log1" / "retrain_views"))
    ).expanduser().resolve()
    train_script = Path(
        _env_str("RETRAIN_ORIGINAL_TRAIN_SCRIPT", str(project_root / "train2_fixed.py"))
    ).expanduser().resolve()
    log_dir = Path(_env_str("RETRAIN_LOG_DIR", str(project_root / "log1"))).expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    if not train_script.exists():
        raise FileNotFoundError(f"Original training script does not exist: {train_script}")

    print("[Retrain-Full] Build patient-excluded cached-data view", flush=True)
    manifest = build_excluded_cache_view(
        source_root=source_root,
        view_parent=view_parent,
        forget_index=forget_index,
    )
    patient_id = manifest["excluded_patient"]
    view_root = Path(manifest["view_root"])
    print(
        f"[Retrain-Full] exclude index={forget_index}, patient={patient_id}; "
        f"retained_patients={manifest['retained_patient_count']}/{manifest['original_patient_count']}",
        flush=True,
    )
    print(f"[Retrain-Full] symlink view -> {view_root}", flush=True)

    # Shared evaluation protocol: evaluate the original model before retraining.
    seed = _env_int("UNLEARN_SEED", 42)
    core.setup_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}", flush=True)
    weights = compare._weights_for(class_num)

    original_train_path = source_root / "train_split_by_patient"
    original_test_path = source_root / "test"
    train_forget_loader, train_retain_loader, forget_loader, retain_loader, test_loader = compare._make_dataloaders(
        train_path=str(original_train_path),
        test_path=str(original_test_path),
        patient_id=patient_id,
        train_batch_size=_env_int("UNLEARN_BATCH_SIZE", 2),
        eval_batch_size=_env_int("UNLEARN_EVAL_BATCH_SIZE", 16),
        eval_sample_cap=_env_int("UNLEARN_EVAL_SAMPLE_CAP", 1000),
        num_workers=_env_int("UNLEARN_NUM_WORKERS", 0),
        pin_memory=core.env_bool("UNLEARN_PIN_MEMORY", False),
    )
    del train_forget_loader, train_retain_loader

    before_model = core.load_base_model_for_unlearning(core.BASE_MODEL_PATH, class_num, num_lays, device)
    before = compare._evaluate_all(
        before_model,
        retain_loader,
        forget_loader,
        test_loader,
        weights,
        class_num,
        device,
        _env_int("UNLEARN_MIA_MAX_SAMPLES", 1000),
        _env_int("UNLEARN_CONF_MAX_SAMPLES", 1000),
    )
    print(
        f"[Before Retrain] retain_acc={before['retain_acc']:.4f}, forget_acc={before['forget_acc']:.4f}, "
        f"test_acc={before['test_acc']:.4f}, mia_auc={before['mia_auc']:.4f}",
        flush=True,
    )
    del before_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cmd = build_train_command(
        train_script=train_script,
        view_root=view_root,
        run_name=run_name,
        log_dir=log_dir,
    )
    print("[Retrain-Full] Execute unchanged training pipeline:", flush=True)
    print(" ".join(cmd), flush=True)

    core.sync_cuda_if_needed(device)
    retrain_start = time.perf_counter()
    subprocess.run(cmd, check=True, cwd=str(project_root), env=os.environ.copy())
    core.sync_cuda_if_needed(device)
    retrain_time_s = time.perf_counter() - retrain_start
    print(f"[Retrain-Full] training wall time={retrain_time_s:.4f}s", flush=True)

    checkpoint = choose_checkpoint(log_dir, run_name)
    retrained_model = core.load_base_model_for_unlearning(str(checkpoint), class_num, num_lays, device)
    after = compare._evaluate_all(
        retrained_model,
        retain_loader,
        forget_loader,
        test_loader,
        weights,
        class_num,
        device,
        _env_int("UNLEARN_MIA_MAX_SAMPLES", 1000),
        _env_int("UNLEARN_CONF_MAX_SAMPLES", 1000),
    )
    print(
        f"[After Retrain] retain_acc={after['retain_acc']:.4f}, forget_acc={after['forget_acc']:.4f}, "
        f"test_acc={after['test_acc']:.4f}, mia_auc={after['mia_auc']:.4f}",
        flush=True,
    )

    total_params = sum(p.numel() for p in retrained_model.parameters())
    param_stats = {
        "total_params": int(total_params),
        "trainable_params": int(total_params),
        "trainable_params_ratio": 1.0,
        "trainable_params_ratio_pct": 100.0,
    }

    artifact_dir = core.make_artifact_dir(str(log_dir / f"{run_name}_best.pth"), subdir="artifacts")
    run_tag = core.new_run_tag()
    metrics_history = [
        compare._metric_row(
            method_name=method_name,
            forget_index=forget_index,
            patient_id=patient_id,
            epoch=0,
            values=before,
        )
    ]
    compare._save_outputs(
        model=retrained_model,
        mode="retrain",
        method_name=method_name,
        forget_index=forget_index,
        patient_id=patient_id,
        exp_name=run_name,
        artifact_dir=artifact_dir,
        run_tag=run_tag,
        param_stats=param_stats,
        before=before,
        after=after,
        metrics_history=metrics_history,
        epoch_timing_history=[],
        unlearning_time_s=float(retrain_time_s),
    )

    metadata = {
        **manifest,
        "method": method_name,
        "run_name": run_name,
        "training_script": str(train_script),
        "training_command": cmd,
        "selected_checkpoint": str(checkpoint),
        "retrain_wall_time_s": float(retrain_time_s),
        "note": "Per-epoch retrain timing is not synthesized because train2_fixed.py is executed unchanged.",
    }
    metadata_path = Path(artifact_dir) / f"{run_name}_{run_tag}_retrain_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"[Saved] retrain_metadata -> {metadata_path}", flush=True)


if __name__ == "__main__":
    main()

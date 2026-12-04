#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SCRUB-Full baseline for patient-level unlearning.

This script intentionally does NOT use NIR components:
  - no LoRA
  - no Natural Impair / SpecAugment
  - no Uniform-KL target
  - no Repair branch
  - no PCGrad
  - no Fisher-Anchor
  - no representation constraints

SCRUB training logic:
  Max step on forget set:  minimize -KL(teacher || student), i.e. maximize the
                           divergence between frozen teacher and student.
  Min step on retain set:  minimize alpha*KL(teacher || student) + gamma*CE.

The script imports only dataset/model/evaluation utilities from the existing
unlearning2_ablation_nonv2.py, but the optimization logic here is standalone.
"""

import os
import copy
import time
import sys
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from unlearning2_ablation_nonv2 import (
    BASE_MODEL_PATH,
    TRAIN_SPLIT_DIR,
    VAL_DIR,
    TEST_DIR,
    env_int,
    env_float,
    env_bool,
    setup_seed,
    load_base_model_for_unlearning,
    dataset_for_dir,
    train_all_dataset_for_root,
    train_dataset_for_patient,
    maybe_cap_dataset,
    collate_fn,
    get_balanced_sampler,
    _to_padded_batch,
    convert_labels,
    evaluate,
    mia_auc,
    collect_max_conf,
    confidence_table,
    print_conf_table,
    matric_s,
    new_run_tag,
    make_artifact_dir,
    unique_path,
    count_student_parameters,
    sync_cuda_if_needed,
    summarize_epoch_timing,
    save_epoch_timing_csv,
    save_paper_metrics_summary,
    print_paper_metrics_summary,
    append_paper_metrics_summary,
    save_acc_compare_table,
    save_metrics_history_csv,
    plot_metrics_curves,
)


def scrub_kl_teacher_student(student_logits: torch.Tensor,
                             teacher_logits: torch.Tensor,
                             T: float = 4.0) -> torch.Tensor:
    """KL(p_teacher || p_student) with temperature scaling.

    PyTorch F.kl_div(input=log_q, target=p) computes KL(target || q).
    Here q is student distribution and target is teacher distribution.
    """
    return F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction="batchmean",
    ) * (T * T)


def _next_valid_batch(loader_iter, loader):
    """Fetch one batch. If the iterator is exhausted, restart it."""
    try:
        batch = next(loader_iter)
    except StopIteration:
        loader_iter = iter(loader)
        batch = next(loader_iter)
    return batch, loader_iter


def scrub_full_unlearner(
    model,
    teacher_model,
    train_forget_loader,
    train_retain_loader,
    forget_loader,
    retain_loader,
    test_loader,
    epochs: int,
    optimizer,
    weights,
    class_num: int,
    bestsavename: str,
    lastname: str,
    device,
    method_name: str,
    forget_index: int,
    forget_patient: str,
    T: float = 4.0,
    alpha_kl: float = 1.0,
    gamma_ce: float = 1.0,
    lam_forget: float = 1.0,
    eval_every: int = 2,
    mia_max_samples: int = 1000,
    conf_max_samples: int = 1000,
    retain_floor: float = 0.80,
    retain_batches_per_epoch: int = 0,
):
    """Official-style SCRUB training: separate max and min phases per epoch."""
    metrics_history = []
    epoch_timing_history = []
    cumulative_epoch_time_s = 0.0

    metrics_csv_internal = bestsavename.replace('.pth', '_metrics.csv')
    metrics_png_internal = bestsavename.replace('.pth', '_metrics.png')

    best_s = -1e9
    best_mia_gap = 1e9
    bestmia_savename = bestsavename.replace('.pth', '_bestmia.pth')
    bestmia_epoch = -1

    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False

    # Before evaluation
    _, acc_retain, f1_retain = evaluate(model, retain_loader, weights, class_num, device)
    _, acc_forget, f1_forget = evaluate(model, forget_loader, weights, class_num, device)
    _, acc_test, f1_test = evaluate(model, test_loader, weights, class_num, device)
    mia_before = mia_auc(model, forget_loader, test_loader, class_num, device,
                         score_type='neg_loss', max_samples=mia_max_samples, balance=True)

    retain_conf_b = collect_max_conf(model, retain_loader, class_num, device, max_samples=conf_max_samples)
    forget_conf_b = collect_max_conf(model, forget_loader, class_num, device, max_samples=conf_max_samples)
    test_conf_b = collect_max_conf(model, test_loader, class_num, device, max_samples=conf_max_samples)
    tab_b = confidence_table(retain_conf_b, forget_conf_b, test_conf_b)
    print_conf_table("Before-Metrics", tab_b)

    metrics_history.append({
        "method": method_name,
        "forget_index": int(forget_index),
        "forget_patient": str(forget_patient),
        "epoch": 0,
        "retain_acc": float(acc_retain),
        "retain_f1": float(f1_retain),
        "forget_acc": float(acc_forget),
        "forget_f1": float(f1_forget),
        "test_acc": float(acc_test),
        "test_f1": float(f1_test),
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
          f"test_acc={acc_test:.4f}, test_f1={f1_test:.4f}, mia_auc={mia_before:.4f}", flush=True)

    before_retain = float(acc_retain)
    before_forget = float(acc_forget)

    # Number of retain batches: 0 means match forget batches; -1 means use full retain loader.
    n_forget_batches = max(1, len(train_forget_loader))
    if int(retain_batches_per_epoch) == 0:
        n_retain_batches = n_forget_batches
    elif int(retain_batches_per_epoch) < 0:
        n_retain_batches = len(train_retain_loader)
    else:
        n_retain_batches = int(retain_batches_per_epoch)
    n_retain_batches = max(1, n_retain_batches)
    print(f"[SCRUB schedule] max forget batches/epoch={n_forget_batches}, "
          f"min retain batches/epoch={n_retain_batches}", flush=True)

    for epoch in range(epochs):
        sync_cuda_if_needed(device)
        epoch_start_time = time.perf_counter()
        model.train()

        max_loss_values = []
        min_loss_values = []

        # ------------------------------------------------------------
        # 1) Maximize discrepancy on forget set.
        #    Implemented by minimizing negative KL(teacher || student).
        # ------------------------------------------------------------
        for wavs_f, labels_f, _, _ in train_forget_loader:
            feat_f, len_f = _to_padded_batch(wavs_f, device)
            with torch.no_grad():
                teacher_logits_f = teacher_model(feat_f, len_f)
            student_logits_f = model(feat_f, len_f)
            loss_div_f = scrub_kl_teacher_student(student_logits_f, teacher_logits_f, T=T)
            loss_max = -float(lam_forget) * loss_div_f

            if not torch.isfinite(loss_max):
                print(f"[Warn] non-finite max loss at epoch {epoch + 1}; skip batch", flush=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            loss_max.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            max_loss_values.append(float(loss_max.detach().cpu()))

        # ------------------------------------------------------------
        # 2) Minimize discrepancy and CE on retain set.
        # ------------------------------------------------------------
        retain_iter = iter(train_retain_loader)
        for _ in range(n_retain_batches):
            batch_r, retain_iter = _next_valid_batch(retain_iter, train_retain_loader)
            wavs_r, labels_r, _, _ = batch_r
            labels_r = convert_labels(labels_r, class_num)
            labels_r = torch.LongTensor(labels_r).to(device)
            feat_r, len_r = _to_padded_batch(wavs_r, device)

            with torch.no_grad():
                teacher_logits_r = teacher_model(feat_r, len_r)
            student_logits_r = model(feat_r, len_r)
            loss_div_r = scrub_kl_teacher_student(student_logits_r, teacher_logits_r, T=T)
            loss_ce_r = F.cross_entropy(student_logits_r, labels_r)
            loss_min = float(alpha_kl) * loss_div_r + float(gamma_ce) * loss_ce_r

            if not torch.isfinite(loss_min):
                print(f"[Warn] non-finite min loss at epoch {epoch + 1}; skip batch", flush=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            loss_min.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            min_loss_values.append(float(loss_min.detach().cpu()))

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
            print(f"[Epoch {epoch + 1}/{epochs}] train done; skip full eval | "
                  f"max_loss={np.mean(max_loss_values) if max_loss_values else float('nan'):.4f}, "
                  f"min_loss={np.mean(min_loss_values) if min_loss_values else float('nan'):.4f}, "
                  f"train_time={epoch_train_time_s:.4f}s", flush=True)
            continue

        # Full evaluation
        sync_cuda_if_needed(device)
        epoch_eval_start = time.perf_counter()
        _, acc_retain, f1_retain = evaluate(model, retain_loader, weights, class_num, device)
        _, acc_forget, f1_forget = evaluate(model, forget_loader, weights, class_num, device)
        _, acc_test, f1_test = evaluate(model, test_loader, weights, class_num, device)
        mia_now = mia_auc(model, forget_loader, test_loader, class_num, device,
                          score_type='neg_loss', max_samples=mia_max_samples, balance=True)
        s = matric_s(before_retain, acc_retain, before_forget, acc_forget)

        retain_conf = collect_max_conf(model, retain_loader, class_num, device, max_samples=conf_max_samples)
        forget_conf = collect_max_conf(model, forget_loader, class_num, device, max_samples=conf_max_samples)
        test_conf = collect_max_conf(model, test_loader, class_num, device, max_samples=conf_max_samples)
        tab_now = confidence_table(retain_conf, forget_conf, test_conf)

        sync_cuda_if_needed(device)
        epoch_eval_time_s = time.perf_counter() - epoch_eval_start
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
            "method": method_name,
            "forget_index": int(forget_index),
            "forget_patient": str(forget_patient),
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
              f"max_loss={np.mean(max_loss_values) if max_loss_values else float('nan'):.4f}, "
              f"min_loss={np.mean(min_loss_values) if min_loss_values else float('nan'):.4f}, "
              f"train_time={epoch_train_time_s:.4f}s, eval_time={epoch_eval_time_s:.4f}s", flush=True)

        if s > best_s:
            best_s = s
            torch.save(model.state_dict(), bestsavename)
            print(f"    [Save Best-S] epoch={epoch + 1}, s={best_s:.4f} -> {bestsavename}", flush=True)

        mia_gap_now = abs(float(mia_now) - 0.5) if np.isfinite(mia_now) else 1e9
        if acc_retain >= retain_floor and mia_gap_now < best_mia_gap:
            best_mia_gap = mia_gap_now
            bestmia_epoch = epoch + 1
            torch.save(model.state_dict(), bestmia_savename)
            print(f"    [Save Best-MIA-Gap] epoch={bestmia_epoch}, gap={best_mia_gap:.4f} -> {bestmia_savename}", flush=True)

    torch.save(model.state_dict(), lastname)
    print(f"[Saved] last checkpoint -> {lastname}", flush=True)
    return metrics_history, epoch_timing_history


def main():
    epochs = env_int("UNLEARN_EPOCHS", env_int("SCRUB_EPOCHS", 20))
    data = env_int("UNLEARN_FORGET_INDEX", 0)
    method_name = os.environ.get("UNLEARN_METHOD", "SCRUB-Full").strip() or "SCRUB-Full"
    seed_value = env_int("UNLEARN_SEED", 42)
    setup_seed(seed_value)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device, flush=True)

    num_lays = 6
    class_num = 2
    weights = torch.FloatTensor([0.50, 0.50])

    train_path = TRAIN_SPLIT_DIR
    val_path = VAL_DIR
    test_path = TEST_DIR

    _ = dataset_for_dir(val_path)  # kept for parity with existing scripts
    test_dataset = dataset_for_dir(test_path)
    train_dataset = train_all_dataset_for_root(train_path)

    patients_np = np.array(sorted(d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))))
    if len(patients_np) == 0:
        raise RuntimeError(f"No patients found in {train_path}")
    specified_idx = patients_np[data % len(patients_np)]
    print("forget patient:", specified_idx, flush=True)

    train_batch_size = env_int("UNLEARN_BATCH_SIZE", 2)
    eval_batch_size = env_int("UNLEARN_EVAL_BATCH_SIZE", 16)
    num_workers = env_int("UNLEARN_NUM_WORKERS", 0)
    pin_memory = env_bool("UNLEARN_PIN_MEMORY", False)
    eval_sample_cap = env_int("UNLEARN_EVAL_SAMPLE_CAP", 1000)
    lr_all = env_float("UNLEARN_LR", 2e-5)

    test_dataloader = DataLoader(
        maybe_cap_dataset(test_dataset, eval_sample_cap),
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    # Student and teacher both start from the original model. No LoRA, no extra head.
    amodel = load_base_model_for_unlearning(BASE_MODEL_PATH, class_num, num_lays, device)
    for p in amodel.parameters():
        p.requires_grad = True

    teacher_model = copy.deepcopy(amodel).to(device)
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False

    unlearn_run_name = os.environ.get("UNLEARN_RUN_NAME", "").strip()
    exp_name = unlearn_run_name or f"idx{data}_scrub_full_official_lr{lr_all}"
    bestsavename = f"./log1/{exp_name}_best.pth"
    lastname = f"./log1/{exp_name}_last.pth"
    print(f"[Unlearn Run Name] {exp_name}", flush=True)

    run_tag = new_run_tag()
    artifact_dir = make_artifact_dir(bestsavename, subdir="artifacts")
    print(f"[Artifacts] {artifact_dir} (run_tag={run_tag})", flush=True)

    param_stats = count_student_parameters(amodel)
    print("[Parameter Efficiency] "
          f"trainable={param_stats['trainable_params']:,} / total={param_stats['total_params']:,} | "
          f"ratio={param_stats['trainable_params_ratio_pct']:.4f}%", flush=True)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, amodel.parameters()), lr=lr_all)

    forget_path = os.path.join(train_path, specified_idx)
    forget_dataset = dataset_for_dir(forget_path)
    forget_eval_dataset = maybe_cap_dataset(forget_dataset, eval_sample_cap)
    sampler = get_balanced_sampler(forget_dataset)
    train_forget_loader = DataLoader(
        forget_dataset,
        batch_size=train_batch_size,
        sampler=sampler,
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

    retain_dataset = train_dataset_for_patient(train_path, specified_idx, include=False)
    retain_eval_dataset = maybe_cap_dataset(retain_dataset, eval_sample_cap)
    retain_loader = DataLoader(
        retain_eval_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    train_retain_loader = DataLoader(
        retain_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    retain_floor = env_float("UNLEARN_RETAIN_FLOOR", 0.80)
    eval_every = max(1, env_int("UNLEARN_EVAL_EVERY", 2))
    mia_max_samples = env_int("UNLEARN_MIA_MAX_SAMPLES", 1000)
    conf_max_samples = env_int("UNLEARN_CONF_MAX_SAMPLES", 1000)

    scrub_T = env_float("SCRUB_T", 4.0)
    scrub_alpha = env_float("SCRUB_ALPHA_KL", 1.0)
    scrub_gamma = env_float("SCRUB_GAMMA_CE", 1.0)
    scrub_lam_forget = env_float("SCRUB_LAM_FORGET", 1.0)
    retain_batches_per_epoch = env_int("SCRUB_RETAIN_BATCHES_PER_EPOCH", 0)
    select_mode = os.environ.get("SCRUB_SELECT", "last").strip().lower()

    print("[SCRUB Config] "
          f"method={method_name}, forget_index={data}, forget_patient={specified_idx}, "
          f"epochs={epochs}, batch={train_batch_size}, eval_batch={eval_batch_size}, eval_cap={eval_sample_cap}, "
          f"lr={lr_all}, T={scrub_T}, alpha_kl={scrub_alpha}, gamma_ce={scrub_gamma}, "
          f"lam_forget={scrub_lam_forget}, retain_batches_per_epoch={retain_batches_per_epoch}, "
          f"eval_every={eval_every}, select={select_mode}, no_lora=True, no_nir=True", flush=True)

    if env_bool("UNLEARN_PRECHECK_ONLY", False):
        from unlearning2_ablation_nonv2 import precheck_forward_once
        precheck_forward_once(amodel, forget_loader, class_num, device, "forget")
        precheck_forward_once(amodel, retain_loader, class_num, device, "retain")
        precheck_forward_once(amodel, test_dataloader, class_num, device, "test")
        print("[Precheck] all forward checks passed; exit because UNLEARN_PRECHECK_ONLY=1", flush=True)
        sys.exit(0)

    _, before_retain_acc, _ = evaluate(amodel, retain_loader, weights, class_num, device)
    _, before_forget_acc, _ = evaluate(amodel, forget_loader, weights, class_num, device)
    _, before_test_acc, _ = evaluate(amodel, test_dataloader, weights, class_num, device)
    before_acc = {
        "retain_acc": float(before_retain_acc),
        "forget_acc": float(before_forget_acc),
        "test_acc": float(before_test_acc),
    }

    sync_cuda_if_needed(device)
    unlearn_start_time = time.perf_counter()
    metrics_history, epoch_timing_history = scrub_full_unlearner(
        amodel,
        teacher_model,
        train_forget_loader,
        train_retain_loader,
        forget_loader,
        retain_loader,
        test_dataloader,
        epochs,
        optimizer,
        weights,
        class_num,
        bestsavename,
        lastname,
        device,
        method_name=method_name,
        forget_index=int(data),
        forget_patient=str(specified_idx),
        T=scrub_T,
        alpha_kl=scrub_alpha,
        gamma_ce=scrub_gamma,
        lam_forget=scrub_lam_forget,
        eval_every=eval_every,
        mia_max_samples=mia_max_samples,
        conf_max_samples=conf_max_samples,
        retain_floor=retain_floor,
        retain_batches_per_epoch=retain_batches_per_epoch,
    )
    sync_cuda_if_needed(device)
    unlearning_time_s = time.perf_counter() - unlearn_start_time
    print(f"[Efficiency] unlearning_time_s={unlearning_time_s:.4f}", flush=True)

    epoch_timing_summary = summarize_epoch_timing(epoch_timing_history)
    epoch_timing_csv = unique_path(os.path.join(artifact_dir, f"{exp_name}_{run_tag}_epoch_timing.csv"))
    save_epoch_timing_csv(epoch_timing_csv, epoch_timing_history,
                          method=method_name, forget_index=int(data), forget_patient=str(specified_idx))
    print(f"[Saved] epoch_timing_csv -> {epoch_timing_csv}", flush=True)

    bestmia_savename = bestsavename.replace('.pth', '_bestmia.pth')
    selected_ckpt = lastname
    selected_name = "last"
    if select_mode in ("bestmia", "best_mia", "mia") and os.path.exists(bestmia_savename):
        selected_ckpt = bestmia_savename
        selected_name = "bestmia"
    elif select_mode in ("best", "bests") and os.path.exists(bestsavename):
        selected_ckpt = bestsavename
        selected_name = "best_s"
    elif not os.path.exists(selected_ckpt):
        if os.path.exists(bestsavename):
            selected_ckpt = bestsavename
            selected_name = "best_s_fallback"
        elif os.path.exists(bestmia_savename):
            selected_ckpt = bestmia_savename
            selected_name = "bestmia_fallback"
    print(f"[Load] selected={selected_name}, ckpt={selected_ckpt}", flush=True)
    amodel.load_state_dict(torch.load(selected_ckpt, map_location=device))

    mia_final = mia_auc(amodel, forget_loader, test_dataloader, class_num, device,
                        score_type='neg_loss', max_samples=mia_max_samples, balance=True)
    retain_conf_f = collect_max_conf(amodel, retain_loader, class_num, device, max_samples=conf_max_samples)
    forget_conf_f = collect_max_conf(amodel, forget_loader, class_num, device, max_samples=conf_max_samples)
    test_conf_f = collect_max_conf(amodel, test_dataloader, class_num, device, max_samples=conf_max_samples)
    tab_f = confidence_table(retain_conf_f, forget_conf_f, test_conf_f)
    print_conf_table("Final-Selected-Metrics", tab_f)
    print(f"[Final-Selected] mia_auc={mia_final:.4f}  selected={selected_name}", flush=True)

    _, final_retain_acc, final_retain_f1 = evaluate(amodel, retain_loader, weights, class_num, device)
    _, final_forget_acc, final_forget_f1 = evaluate(amodel, forget_loader, weights, class_num, device)
    _, final_test_acc, final_test_f1 = evaluate(amodel, test_dataloader, weights, class_num, device)

    before_mia_auc = float(metrics_history[0]["mia_auc"])
    delta_mia_auc = float(mia_final - before_mia_auc)
    delta_retain_acc = float(final_retain_acc - before_retain_acc)
    mia_gap_before = float(abs(before_mia_auc - 0.5))
    mia_gap_after = float(abs(mia_final - 0.5))
    delta_mia_gap = float(mia_gap_after - mia_gap_before)

    paper_metrics = {
        "method": method_name,
        "forget_index": int(data),
        "run_name": exp_name,
        "forget_patient": str(specified_idx),
        "selected_checkpoint": selected_name,
        "retain_acc": float(final_retain_acc),
        "retain_f1": float(final_retain_f1),
        "forget_acc": float(final_forget_acc),
        "forget_f1": float(final_forget_f1),
        "test_acc": float(final_test_acc),
        "test_f1": float(final_test_f1),
        "mia_auc_before": float(before_mia_auc),
        "mia_auc_after": float(mia_final),
        "delta_mia_auc": float(delta_mia_auc),
        "mia_gap_before": float(mia_gap_before),
        "mia_gap_after": float(mia_gap_after),
        "delta_mia_gap": float(delta_mia_gap),
        "unlearning_time_s": float(unlearning_time_s),
        "executed_epochs": int(epoch_timing_summary["executed_epochs"]),
        "avg_epoch_time_s": float(epoch_timing_summary["avg_epoch_time_s"]),
        "avg_epoch_train_time_s": float(epoch_timing_summary["avg_epoch_train_time_s"]),
        "avg_epoch_eval_time_s": float(epoch_timing_summary["avg_epoch_eval_time_s"]),
        "trainable_params": int(param_stats["trainable_params"]),
        "total_params": int(param_stats["total_params"]),
        "trainable_params_ratio": float(param_stats["trainable_params_ratio"]),
        "trainable_params_ratio_pct": float(param_stats["trainable_params_ratio_pct"]),
        "retain_acc_before": float(before_retain_acc),
        "retain_acc_after": float(final_retain_acc),
        "delta_retain_acc": float(delta_retain_acc),
    }

    paper_metrics_csv = unique_path(os.path.join(artifact_dir, f"{exp_name}_{run_tag}_paper_metrics_summary.csv"))
    save_paper_metrics_summary(paper_metrics_csv, paper_metrics)
    print(f"[Saved] paper_metrics_summary -> {paper_metrics_csv}", flush=True)
    print_paper_metrics_summary(paper_metrics)

    summary_csv = os.environ.get("UNLEARN_SUMMARY_CSV", "").strip()
    if summary_csv:
        append_paper_metrics_summary(summary_csv, paper_metrics)
        print(f"[Saved] summary_csv_append -> {summary_csv}", flush=True)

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
            print(f"[Saved] acc_compare_csv -> {acc_csv}", flush=True)
            print(f"[Saved] acc_compare_png -> {acc_png}", flush=True)
        except Exception as e:
            print(f"[Warn] acc compare failed: {e}", flush=True)

    metrics_history.append({
        "method": method_name,
        "forget_index": int(data),
        "forget_patient": str(specified_idx),
        "epoch": f"final_{selected_name}",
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

    metrics_prefix = os.path.basename(selected_ckpt).replace('.pth', '')
    metrics_csv = unique_path(os.path.join(artifact_dir, f"{metrics_prefix}_{run_tag}_metrics.csv"))
    metrics_png = unique_path(os.path.join(artifact_dir, f"{metrics_prefix}_{run_tag}_metrics.png"))
    save_metrics_history_csv(metrics_csv, metrics_history)
    plot_metrics_curves(metrics_png, metrics_history)
    print(f"[Saved] metrics_csv -> {metrics_csv}", flush=True)
    print(f"[Saved] metrics_png -> {metrics_png}", flush=True)


if __name__ == "__main__":
    main()

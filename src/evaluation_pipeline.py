"""Orquestación de CV B1-B5, reentrenamiento B1-B5 completo y evaluación única en Test oficial."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import resolve_data_dirs, resolve_output_folders, seed_for
from .data_loader import load_dev_subject, load_test_subject
from .losses_metrics import compute_trajectory_metrics, overlap_add
from .models_pixelshuffle import count_parameters
from .preprocessing_p1 import (
    build_filter_bank_p1,
    compute_p1_fold,
    load_p1_cache,
    prepare_p1_test_segment,
    resolve_device,
    save_p1_cache,
)
from .training_2phase import (
    predict_windows,
    save_checkpoint,
    train_fixed_two_phase_full,
    train_two_phase_fold,
)


def get_or_compute_p1_fold(
    subject: str, fold_name: str | None, cfg: dict[str, Any],
    cache_dir: Path, comp_dir: Path, bank=None, device: torch.device | None = None,
):
    fold_label = "FULL_B1_B5" if fold_name is None else fold_name
    if (cache_dir / f"{subject}_{fold_label}_P1_meta.json").exists():
        return load_p1_cache(cache_dir, subject, fold_label, verify_sha256=True)
    dev = load_dev_subject(comp_dir, subject, cfg)
    fold_data = compute_p1_fold(dev["ecog"], dev["dg"], subject, fold_name, cfg, bank=bank, device=device)
    save_p1_cache(fold_data, cache_dir)
    return fold_data


def run_cv_for_subject(
    subject: str, cfg: dict[str, Any], drive_root: str | Path | None = None, seed_base: int | None = None,
) -> dict[str, Any]:
    folders = resolve_output_folders(cfg, drive_root)
    cv_summary_drive = folders["metrics_csv"] / f"cv_summary_{subject}.json"
    if cv_summary_drive.exists():
        print(f"[{subject}] CV ya completada en Drive, cargando resumen.", flush=True)
        return json.loads(cv_summary_drive.read_text(encoding="utf-8"))

    comp_dir, _ = resolve_data_dirs(cfg)
    device = resolve_device(cfg["preprocessing_p1"]["device"])
    bank = build_filter_bank_p1(cfg)
    ref_base = cfg["evaluation"]["reference_seed_base"] if seed_base is None else seed_base

    fold_summaries, all_history_rows, p1_epochs, p2_epochs = [], [], [], []
    for fold_name in cfg["folds"]["names"]:
        fold_data = get_or_compute_p1_fold(subject, fold_name, cfg, folders["preprocessed_p1"], comp_dir, bank, device)
        seed = seed_for(cfg, subject, fold_name, ref_base)
        res = train_two_phase_fold(fold_data, cfg, seed=seed, device=device)
        p1_epochs.append(res["phase1_best_epoch"])
        p2_epochs.append(res["phase2_best_epoch"])

        for row in res["history"]:
            all_history_rows.append({**row, "subject": subject, "fold": fold_name, "seed": seed})

        val_m = res["final_val_metrics"]
        fold_summaries.append({
            "subject": subject, "fold": fold_name, "seed": seed,
            "phase1_best_epoch": res["phase1_best_epoch"], "phase1_best_pearson": res["phase1_best_pearson"],
            "phase2_best_epoch": res["phase2_best_epoch"], "phase2_best_pearson": res["phase2_best_pearson"],
            "final_val_pearson_5": val_m["pearson_macro"], "final_val_pearson_bci4": val_m["pearson_bci4_4fingers"],
            "final_val_ccc": val_m["ccc_macro"], "final_val_mse": val_m["mse_macro"],
        })

    for out_dir in (folders["metrics_csv"], folders["resultados_pc"]):
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_history_rows).to_csv(out_dir / f"cv_epoch_history_{subject}.csv", index=False)

    summary = {
        "subject": subject,
        "median_epochs_phase1": int(np.median(p1_epochs)),
        "median_epochs_phase2": int(np.median(p2_epochs)),
        "folds": fold_summaries,
    }
    for out_dir in (folders["metrics_csv"], folders["resultados_pc"]):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"cv_summary_{subject}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_final_test_for_subject(
    subject: str, epochs_p1: int, epochs_p2: int, cfg: dict[str, Any], drive_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    folders = resolve_output_folders(cfg, drive_root)
    comp_dir, labels_dir = resolve_data_dirs(cfg)
    device = resolve_device(cfg["preprocessing_p1"]["device"])
    bank = build_filter_bank_p1(cfg)

    full_fold = get_or_compute_p1_fold(subject, None, cfg, folders["preprocessed_p1"], comp_dir, bank, device)
    test_raw = load_test_subject(comp_dir, labels_dir, subject, cfg)
    test_seg = prepare_p1_test_segment(test_raw["ecog"], test_raw["glove"], full_fold, cfg, bank=bank, device=device)

    X_test_t = torch.as_tensor(test_seg.X, dtype=torch.float32, device=device)
    from .training_2phase import configure_a100_runtime
    amp_dtype = configure_a100_runtime(cfg, device)["amp_dtype"]

    results, pruning_entries = [], []
    for seed_base in cfg["evaluation"]["seed_bases"]:
        seed = seed_for(cfg, subject, 4, seed_base)
        is_ref = (seed_base == cfg["evaluation"]["reference_seed_base"])
        tr_res = train_fixed_two_phase_full(full_fold, cfg, seed=seed, epochs_p1=epochs_p1, epochs_p2=epochs_p2, device=device)
        model = tr_res["model"]

        win_preds = predict_windows(model, X_test_t, test_seg.starts, full_fold.window, cfg["training"]["batch_size"], amp_dtype)
        y_pred_orig = full_fold.inverse_y(overlap_add(win_preds, test_seg.starts, test_seg.lo, test_seg.hi))
        m = compute_trajectory_metrics(test_seg.y_true, y_pred_orig, cfg["data"]["fingers"], cfg["data"]["bci4_official_fingers"])

        ckpt_path = folders["checkpoints_orig"] / subject / f"seed_{seed_base}" / "model.pt"
        save_checkpoint(model, ckpt_path, {"subject": subject, "seed_base": seed_base, "seed": seed, "test_metrics": m})
        size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
        n_params = count_parameters(model)

        pred_path = folders["checkpoints_orig"] / subject / f"seed_{seed_base}" / "test_predictions.npz"
        np.savez_compressed(pred_path, y_true=test_seg.y_true, y_pred=y_pred_orig)

        results.append({
            "subject": subject, "seed_base": seed_base, "seed": seed, "is_reference_seed": is_ref,
            "epochs_phase1": epochs_p1, "epochs_phase2": epochs_p2,
            "n_parameters": n_params, "model_size_mb": round(size_mb, 3),
            "test_pearson_macro": m["pearson_macro"], "test_pearson_bci4_4fingers": m["pearson_bci4_4fingers"],
            "test_ccc_macro": m["ccc_macro"], "test_mse_macro": m["mse_macro"],
            "pearson_per_finger": m["pearson"], "ccc_per_finger": m["ccc"], "mse_per_finger": m["mse"],
        })
        pruning_entries.append({
            "subject": subject, "seed_base": seed_base, "original_checkpoint": str(ckpt_path),
            "original_size_mb": round(size_mb, 3), "original_n_parameters": n_params,
            "original_test_pearson_5": m["pearson_macro"], "original_test_pearson_bci4": m["pearson_bci4_4fingers"],
            "original_test_ccc": m["ccc_macro"], "original_test_mse": m["mse_macro"],
            "pruned_checkpoint": None, "pruned_size_mb": None, "pruned_n_parameters": None,
            "pruned_test_pearson_5": None, "pruned_test_ccc": None, "pruned_test_mse": None,
        })

    for p_dir in (folders["pruned_models"], folders["resultados_pc"]):
        p_dir.mkdir(parents=True, exist_ok=True)
        (p_dir / f"{subject}_pruning_registry.json").write_text(json.dumps(pruning_entries, indent=2), encoding="utf-8")
    return results

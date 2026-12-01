"""Generación de CSVs y gráficas a 300 DPI directamente en resultados_pc/ y Google Drive."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import resolve_output_folders


def build_required_csvs(
    cv_history_df: pd.DataFrame,
    test_results: list[dict[str, Any]],
    cfg: dict[str, Any],
    drive_root: str | Path | None = None,
) -> dict[str, Path]:
    folders = resolve_output_folders(cfg, drive_root)
    pc_dir = folders["resultados_pc"]
    drive_csv_dir = folders["metrics_csv"]
    pc_dir.mkdir(parents=True, exist_ok=True)
    drive_csv_dir.mkdir(parents=True, exist_ok=True)

    fingers = cfg["data"]["fingers"]
    finger_rows = []
    for res in test_results:
        for f in fingers:
            finger_rows.append({
                "subject": res["subject"],
                "seed_base": res["seed_base"],
                "seed": res["seed"],
                "is_reference_seed": res["is_reference_seed"],
                "finger": f,
                "pearson": res["pearson_per_finger"][f],
                "ccc": res["ccc_per_finger"][f],
                "mse": res["mse_per_finger"][f],
                "pearson_macro_5_dedos": res["test_pearson_macro"],
                "pearson_bci4_4_dedos": res["test_pearson_bci4_4fingers"],
                "ccc_macro": res["test_ccc_macro"],
                "mse_macro": res["test_mse_macro"],
            })
    finger_df = pd.DataFrame(finger_rows)

    test_df = pd.DataFrame(test_results)
    ref_base = cfg["evaluation"]["reference_seed_base"]
    ref_df = test_df[test_df["seed_base"] == ref_base]
    baseline = cfg["thesis_baseline_p0_a5"]

    comp_df = pd.DataFrame([
        {
            "model": baseline["label"],
            "scope": "Bibliográfico (Tesis)",
            "pearson_macro_5_dedos": baseline["pearson_macro"],
            "pearson_bci4_4_dedos": None,
            "ccc_macro": baseline["ccc_macro"],
            "mse_macro": baseline["mse_macro"],
        },
        {
            "model": f"P1 + A5-PixelShuffle (Semilla ref {ref_base})",
            "scope": "Nuevo experimento (Test oficial)",
            "pearson_macro_5_dedos": float(ref_df["test_pearson_macro"].mean()),
            "pearson_bci4_4_dedos": float(ref_df["test_pearson_bci4_4fingers"].mean()),
            "ccc_macro": float(ref_df["test_ccc_macro"].mean()),
            "mse_macro": float(ref_df["test_mse_macro"].mean()),
        },
        {
            "model": "P1 + A5-PixelShuffle (Promedio 3 semillas)",
            "scope": "Nuevo experimento (Test oficial)",
            "pearson_macro_5_dedos": float(test_df["test_pearson_macro"].mean()),
            "pearson_bci4_4_dedos": float(test_df["test_pearson_bci4_4fingers"].mean()),
            "ccc_macro": float(test_df["test_ccc_macro"].mean()),
            "mse_macro": float(test_df["test_mse_macro"].mean()),
        },
    ])

    outputs = {}
    for target_dir in (pc_dir, drive_csv_dir):
        p_hist = target_dir / "epoch_history_phases_cv.csv"
        p_fing = target_dir / "results_by_subject_finger_seed.csv"
        p_comp = target_dir / "comparison_vs_thesis_p0_a5.csv"
        cv_history_df.to_csv(p_hist, index=False)
        finger_df.to_csv(p_fing, index=False)
        comp_df.to_csv(p_comp, index=False)
        if target_dir == pc_dir:
            outputs = {"epoch_history": p_hist, "by_finger_seed": p_fing, "comparison": p_comp}
    return outputs


def plot_2phase_training_curves(
    cv_history_df: pd.DataFrame, out_path: str | Path, subject: str = "S1", fold: str = "B1",
) -> Path:
    df = cv_history_df[(cv_history_df["subject"] == subject) & (cv_history_df["fold"] == fold)].copy()
    if df.empty:
        raise ValueError(f"Sin datos para {subject}/{fold}")
    df = df.reset_index(drop=True)
    df["global_epoch"] = np.arange(1, len(df) + 1)

    p1 = df[df["phase"] == 1]
    p2 = df[df["phase"] == 2]
    transition_x = float(p1["global_epoch"].max()) + 0.5 if not p2.empty else None
    best_p1 = p1[p1["is_best_in_phase"] == True]["global_epoch"].max() if not p1.empty else None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
    for ax, (tr_c, va_c, title) in zip(axes, [
        ("train_loss", "val_loss", "Pérdida Híbrida (0.5·MSE + 0.5·(1-cos))"),
        ("train_pearson", "val_pearson", "Pearson Macro (5 dedos)"),
        ("train_ccc", "val_ccc", "CCC de Lin Macro"),
    ]):
        ax.plot(df["global_epoch"], df[tr_c], label="Train", linewidth=1.8, color="#1f77b4")
        ax.plot(df["global_epoch"], df[va_c], label="Validación", linewidth=1.8, color="#d62728")
        if transition_x is not None:
            ax.axvline(transition_x, color="#2ca02c", linestyle="--", linewidth=1.4, label="Corte ES / Caída LR")
        if best_p1 is not None:
            ax.axvline(best_p1, color="#ff7f0e", linestyle=":", linewidth=1.2, label="Mejor ckpt Fase 1")
        ax.set_title(title)
        ax.set_xlabel("Época acumulada (Fase 1 -> Fase 2)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"Entrenamiento en 2 Fases (P1 + A5-PixelShuffle) — {subject} {fold}", fontweight="bold")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_finger_comparison_bars(
    by_finger_df: pd.DataFrame, cfg: dict[str, Any], out_path: str | Path,
    p0_a5_per_finger: dict[str, float] | None = None,
) -> Path:
    fingers, labels_es = cfg["data"]["fingers"], cfg["data"]["fingers_es"]
    means = [float(by_finger_df[by_finger_df["finger"] == f]["pearson"].mean()) for f in fingers]
    stds = [float(by_finger_df[by_finger_df["finger"] == f]["pearson"].std()) for f in fingers]
    macro_ref = cfg["thesis_baseline_p0_a5"]["pearson_macro"]
    ref_vals = [macro_ref] * len(fingers) if p0_a5_per_finger is None else [p0_a5_per_finger[f] for f in fingers]

    x = np.arange(len(fingers))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    ax.bar(x - width / 2, ref_vals, width, label=f"P0 + A5 Tesis (Macro {macro_ref:.4f})", color="#7f7f7f", alpha=0.85)
    ax.bar(x + width / 2, means, width, yerr=stds, capsize=4, label="P1 + A5-PixelShuffle", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_es)
    ax.set_ylabel("Correlación de Pearson")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Promedio por Dedo en Test Oficial: P1 + A5-PixelShuffle vs. P0 + A5", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_test_trajectories_overlap_add(
    predictions_npz_by_subject: dict[str, Path], out_path: str | Path,
    finger_idx: int = 0, finger_name: str = "Pulgar", seconds_to_show: float = 40.0, fs_features: int = 100,
) -> Path:
    subjects = sorted(predictions_npz_by_subject.keys())
    fig, axes = plt.subplots(len(subjects), 1, figsize=(13, 3.2 * len(subjects)), dpi=300, sharex=True)
    if len(subjects) == 1:
        axes = [axes]

    n_cols = int(seconds_to_show * fs_features)
    t_sec = np.arange(n_cols) / fs_features
    for ax, subj in zip(axes, subjects):
        z = np.load(predictions_npz_by_subject[subj])
        y_true, y_pred = z["y_true"][finger_idx, :n_cols], z["y_pred"][finger_idx, :n_cols]
        r = float(np.corrcoef(z["y_true"][finger_idx], z["y_pred"][finger_idx])[0, 1])
        ax.plot(t_sec, y_true, label="Real (test_dg)", color="#222222", linewidth=1.2)
        ax.plot(t_sec, y_pred, label=f"Predicción Overlap-Add (r={r:.3f})", color="#1f77b4", linewidth=1.1, alpha=0.9)
        ax.set_ylabel(f"{subj} ({finger_name})")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Tiempo en segmento de Test oficial (s)")
    fig.suptitle(f"Trayectorias Continuas Reales vs. Predichas — {finger_name} (Overlap-Add)", fontweight="bold")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out

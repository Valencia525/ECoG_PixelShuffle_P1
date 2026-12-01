"""Función de pérdida híbrida (0.5*MSE + 0.5*(1-cos)), Overlap-Add, Pearson (5 y 4 dedos), CCC y MSE."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def mse_cosine_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mse_weight: float = 0.5,
    cosine_weight: float = 0.5,
    cosine_eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pérdida híbrida exacta de TPE_ECoG: 0.5*MSE + 0.5*(1 - coseno temporal por dedo y ventana)."""
    mse = F.mse_loss(pred, target)
    cos = F.cosine_similarity(pred, target, dim=-1, eps=cosine_eps).mean()
    loss = mse_weight * mse + cosine_weight * (1.0 - cos)
    return loss, mse, cos


def overlap_add(window_preds: np.ndarray, starts: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Reconstruye predicciones solapadas (N, canales, W) en una trayectoria continua sobre [lo, hi)."""
    if window_preds.ndim != 3:
        raise ValueError(f"window_preds debe tener 3 dimensiones, recibido {window_preds.shape}")
    n_out, width = window_preds.shape[1], window_preds.shape[2]
    total_len = hi - lo
    acc = np.zeros((n_out, total_len), dtype=np.float64)
    count = np.zeros(total_len, dtype=np.float64)

    for pred, start in zip(window_preds, starts):
        a = int(start) - lo
        if a < 0 or a + width > total_len:
            raise ValueError(f"Ventana [{start}, {start + width}) fuera del rango [{lo}, {hi})")
        acc[:, a:a + width] += pred
        count[a:a + width] += 1.0

    if np.any(count == 0):
        raise ValueError("Existen instantes sin cobertura de ventana en Overlap-Add")
    return acc / count


def inverse_minmax(y_scaled: np.ndarray, y_min: np.ndarray, y_scale: np.ndarray) -> np.ndarray:
    """Transformación inversa de MinMaxScaler a unidades originales del guante."""
    return (y_scaled - y_min[:, None]) / y_scale[:, None]


def pearson_per_channel(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-10,
) -> np.ndarray:
    """Pearson por dedo con protección numérica (eps) contra varianza cero o valores no finitos."""
    r = np.full(y_true.shape[0], np.nan, dtype=np.float64)
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(p))):
            continue
        t_thr = eps * max(1.0, float(np.max(np.abs(t))))
        p_thr = eps * max(1.0, float(np.max(np.abs(p))))
        if np.std(t) <= t_thr or np.std(p) <= p_thr:
            continue
        r[i] = float(np.corrcoef(t, p)[0, 1])
    return r


def concordance_ccc(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    """Coeficiente de Correlación de Concordancia (CCC) de Lin con varianzas poblacionales."""
    mt, mp = float(np.mean(y_true)), float(np.mean(y_pred))
    vt, vp = float(np.var(y_true)), float(np.var(y_pred))
    cov = float(np.mean((y_true - mt) * (y_pred - mp)))
    denom = vt + vp + (mt - mp) ** 2
    if denom <= eps:
        return 0.0
    return float((2.0 * cov) / denom)


def compute_trajectory_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fingers: list[str],
    bci4_official_fingers: list[str] | None = None,
) -> dict[str, Any]:
    """Calcula Pearson (5 dedos, 4 dedos BCI IV-4 y por dedo), CCC, MSE y RMSE."""
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Formas incompatibles: y_true={y_true.shape}, y_pred={y_pred.shape}")

    r = pearson_per_channel(y_true, y_pred)
    valid = bool(np.all(np.isfinite(r)))
    official_set = bci4_official_fingers or [f for f in fingers if f != "ring"]

    out: dict[str, Any] = {
        "valid": valid,
        "pearson": {f: (float(v) if np.isfinite(v) else None) for f, v in zip(fingers, r)},
        "ccc": {},
        "mse": {},
        "rmse": {},
    }
    for f, t, p in zip(fingers, y_true, y_pred):
        finite = bool(np.all(np.isfinite(p)) and np.all(np.isfinite(t)))
        mse_val = float(np.mean((t - p) ** 2)) if finite else np.nan
        out["mse"][f] = float(mse_val) if np.isfinite(mse_val) else None
        out["rmse"][f] = float(np.sqrt(mse_val)) if np.isfinite(mse_val) else None
        out["ccc"][f] = concordance_ccc(t, p) if finite else None

    out["pearson_macro"] = float(np.mean(r)) if valid else None
    bci4_vals = [out["pearson"][f] for f in official_set]
    out["pearson_bci4_4fingers"] = (
        float(np.mean(bci4_vals)) if all(v is not None for v in bci4_vals) else None
    )
    for metric in ("ccc", "mse", "rmse"):
        vals = [out[metric][f] for f in fingers]
        out[f"{metric}_macro"] = float(np.mean(vals)) if all(v is not None for v in vals) else None
    return out

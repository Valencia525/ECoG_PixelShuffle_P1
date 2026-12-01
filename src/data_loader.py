"""Lectura de BCI Competition IV Dataset 4 e interpolación CubicSpline del guante."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import loadmat


def comp_file_path(comp_dir: str | Path, subject: str, cfg: dict[str, Any]) -> Path:
    n = cfg["data"]["subjects"][subject]["file_index"]
    return Path(comp_dir) / cfg["data"]["comp_pattern"].format(n=n)


def labels_file_path(labels_dir: str | Path, subject: str, cfg: dict[str, Any]) -> Path:
    n = cfg["data"]["subjects"][subject]["file_index"]
    return Path(labels_dir) / cfg["data"]["labels_pattern"].format(n=n)


def load_dev_subject(comp_dir: str | Path, subject: str, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    path = comp_file_path(comp_dir, subject, cfg)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró archivo de desarrollo: {path}")
    mat = loadmat(path, variable_names=["train_data", "train_dg"])
    ecog = np.asarray(mat["train_data"], dtype=np.float64)
    dg = np.asarray(mat["train_dg"], dtype=np.float64)

    spec = cfg["data"]["subjects"][subject]
    n_samples = cfg["data"]["n_samples_dev"]
    n_fingers = len(cfg["data"]["fingers"])
    if ecog.shape != (n_samples, spec["n_channels_raw"]):
        raise ValueError(f"{subject}: train_data tiene forma {ecog.shape}")
    if dg.shape != (n_samples, n_fingers):
        raise ValueError(f"{subject}: train_dg tiene forma {dg.shape}")
    if not (np.isfinite(ecog).all() and np.isfinite(dg).all()):
        raise ValueError(f"{subject}: valores no finitos en desarrollo")
    return {"ecog": ecog, "dg": dg}


def load_test_subject(
    comp_dir: str | Path, labels_dir: str | Path, subject: str, cfg: dict[str, Any]
) -> dict[str, np.ndarray]:
    c_path = comp_file_path(comp_dir, subject, cfg)
    l_path = labels_file_path(labels_dir, subject, cfg)
    for p in (c_path, l_path):
        if not p.exists():
            raise FileNotFoundError(f"No se encontró archivo de test: {p}")

    ecog = np.asarray(loadmat(c_path, variable_names=["test_data"])["test_data"], dtype=np.float64)
    dg = np.asarray(loadmat(l_path, variable_names=["test_dg"])["test_dg"], dtype=np.float64)

    spec = cfg["data"]["subjects"][subject]
    n_samples = cfg["data"]["n_samples_test"]
    n_fingers = len(cfg["data"]["fingers"])
    if ecog.shape != (n_samples, spec["n_channels_raw"]):
        raise ValueError(f"{subject}: test_data tiene forma {ecog.shape}")
    if dg.shape != (n_samples, n_fingers):
        raise ValueError(f"{subject}: test_dg tiene forma {dg.shape}")
    if not (np.isfinite(ecog).all() and np.isfinite(dg).all()):
        raise ValueError(f"{subject}: valores no finitos en test")

    decim = cfg["_derived"]["decim"]
    return {"ecog": ecog, "glove": np.ascontiguousarray(dg[::decim].T)}


def check_glove_zero_order_hold(dg: np.ndarray, hold_rows: int = 40) -> dict[str, float]:
    changed = np.any(np.diff(dg, axis=0) != 0, axis=1)
    change_indices = np.flatnonzero(changed) + 1
    aligned = float(np.mean(change_indices % hold_rows == 0)) if change_indices.size else 1.0
    return {"n_changes": int(change_indices.size), "aligned_fraction": aligned}


def split_blocks(arr: np.ndarray, n_blocks: int) -> list[np.ndarray]:
    if arr.shape[0] % n_blocks != 0:
        raise ValueError(f"Longitud {arr.shape[0]} no es divisible entre {n_blocks} bloques")
    size = arr.shape[0] // n_blocks
    return [arr[i * size:(i + 1) * size] for i in range(n_blocks)]


def fold_blocks(fold_name: str, cfg: dict[str, Any]) -> tuple[int, list[int]]:
    names = cfg["folds"]["names"]
    val_idx = names.index(fold_name)
    return val_idx, [i for i in range(len(names)) if i != val_idx]


def interpolate_glove_cubic_spline(dg_block: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    hold = cfg["data"]["glove_hold_rows"]
    fs_ecog = cfg["data"]["fs_ecog"]
    fs_feat = cfg["preprocessing_p1"]["fs_features"]
    n_cols = cfg["_derived"]["block_columns"]

    samples_25hz = dg_block[::hold]
    t_knots = np.arange(samples_25hz.shape[0], dtype=np.float64) * hold / fs_ecog
    t_cols = np.arange(n_cols, dtype=np.float64) / fs_feat
    return CubicSpline(t_knots, samples_25hz, axis=0)(t_cols).T

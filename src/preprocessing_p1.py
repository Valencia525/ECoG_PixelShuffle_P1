"""Preprocesamiento P1 (sin CMR): limpieza MAD, FIR pasabanda + Notch, CWT Morlet (40 bandas), purga 256 y caché SHA-256."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import mne
import numpy as np
import torch
from scipy import signal
from scipy.fft import next_fast_len
from sklearn.preprocessing import MinMaxScaler, RobustScaler

from .data_loader import fold_blocks, interpolate_glove_cubic_spline, split_blocks


def resolve_device(name: str | None = "auto") -> torch.device:
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def exclude_channels(ecog: np.ndarray, excluded: list[int]) -> tuple[np.ndarray, np.ndarray]:
    kept = np.setdiff1d(np.arange(ecog.shape[1]), np.asarray(excluded, dtype=int))
    return np.ascontiguousarray(ecog[:, kept]), kept


def fit_mad_clip(
    train_blocks: list[np.ndarray],
    clip_k: float = 25.0,
    mad_scale: float = 1.4826,
    mad_floor: float = 1.0e-6,
) -> dict[str, np.ndarray]:
    x = np.concatenate(train_blocks, axis=0)
    median = np.median(x, axis=0)
    mad = mad_scale * np.median(np.abs(x - median), axis=0)
    scale = np.where(mad < mad_floor, mad_floor, mad)
    return {
        "median": median,
        "mad_scaled": mad,
        "lower": median - clip_k * scale,
        "upper": median + clip_k * scale,
    }


def apply_mad_clip(
    block: np.ndarray, clip_params: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lower, upper = clip_params["lower"], clip_params["upper"]
    n_low = (block < lower).sum(axis=0)
    n_high = (block > upper).sum(axis=0)
    return np.clip(block, lower, upper), n_low, n_high


@dataclass
class FilterBankP1:
    bandpass: np.ndarray
    notch: np.ndarray
    antialias: np.ndarray
    wavelets: list[np.ndarray]
    freqs: np.ndarray
    decim: int
    edge_samples: int
    _cache: dict = field(default_factory=dict, repr=False)

    def fir_tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        key = ("fir", str(device))
        if key not in self._cache:
            self._cache[key] = {
                name: torch.as_tensor(getattr(self, name), dtype=torch.float64, device=device)
                for name in ("bandpass", "notch", "antialias")
            }
        return self._cache[key]

    def wavelet_ffts(self, device: torch.device, n_fft: int) -> list[tuple[torch.Tensor, int]]:
        key = ("morlet", str(device), n_fft)
        if key not in self._cache:
            self._cache[key] = [
                (torch.fft.fft(torch.as_tensor(w, dtype=torch.complex128, device=device), n=n_fft), (w.size - 1) // 2)
                for w in self.wavelets
            ]
        return self._cache[key]


def build_filter_bank_p1(cfg: dict[str, Any]) -> FilterBankP1:
    prep = cfg["preprocessing_p1"]
    fs = cfg["data"]["fs_ecog"]
    decim = cfg["_derived"]["decim"]
    fir_kw = dict(filter_length="auto", method="fir", phase="zero", fir_window="hamming", fir_design="firwin", verbose=False)

    bp = prep["bandpass"]
    bandpass = mne.filter.create_filter(
        None, fs, l_freq=bp["l_freq"], h_freq=bp["h_freq"],
        l_trans_bandwidth=bp["l_trans_bandwidth"], h_trans_bandwidth=bp["h_trans_bandwidth"], **fir_kw,
    )

    nt = prep["notch"]
    centers = np.asarray(nt["freqs"], dtype=float)
    tb = nt["trans_bandwidth_per_side"]
    half = centers / nt["width_divisor"] / 2.0 + tb
    notch = mne.filter.create_filter(
        None, fs, l_freq=centers + half, h_freq=centers - half,
        l_trans_bandwidth=tb, h_trans_bandwidth=tb, **fir_kw,
    )

    aa = prep["antialias"]
    n_taps, beta = signal.kaiserord(aa["attenuation_db"], (aa["stop_hz"] - aa["pass_hz"]) / (fs / 2.0))
    n_taps += 1 - n_taps % 2
    antialias = signal.firwin(n_taps, (aa["pass_hz"] + aa["stop_hz"]) / 2.0, window=("kaiser", beta), fs=fs)

    mo = prep["morlet"]
    freqs = np.logspace(np.log10(mo["f_min"]), np.log10(mo["f_max"]), mo["n_freqs"])
    wavelets = mne.time_frequency.morlet(fs, freqs, n_cycles=mo["n_cycles"], zero_mean=mo["zero_mean"])

    for name, kernel, expected in (
        ("bandpass", bandpass, bp["n_taps"]),
        ("notch", notch, nt["n_taps"]),
        ("antialias", antialias, aa["n_taps"]),
    ):
        if kernel.size != expected:
            raise ValueError(f"FIR {name}: {kernel.size} taps, esperados {expected}")

    edge_samples = sum((k.size - 1) // 2 for k in (notch, bandpass, antialias)) + max((w.size - 1) // 2 for w in wavelets)
    return FilterBankP1(bandpass, notch, antialias, list(wavelets), freqs, decim, edge_samples)


def fft_conv_same(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    length, k = x.shape[-1], h.shape[-1]
    n = next_fast_len(length + k - 1, real=True)
    y = torch.fft.irfft(torch.fft.rfft(x, n=n) * torch.fft.rfft(h, n=n), n=n)
    start = (k - 1) // 2
    return y[..., start:start + length]


def _morlet_power(x: torch.Tensor, bank: FilterBankP1) -> Iterator[torch.Tensor]:
    length = x.shape[-1]
    n = next_fast_len(length + max(w.size for w in bank.wavelets) - 1)
    xf = torch.fft.fft(x, n=n)
    for wf, start in bank.wavelet_ffts(x.device, n):
        y = torch.fft.ifft(xf * wf)[..., start:start + length]
        yield y.real.square() + y.imag.square()


def block_features_p1(x_block: np.ndarray, bank: FilterBankP1, device: torch.device) -> np.ndarray:
    """P1 sin CMR: (muestras, canales) -> (canales, 40, columnas_100Hz) en float32."""
    fir = bank.fir_tensors(device)
    x = torch.as_tensor(np.ascontiguousarray(x_block.T), dtype=torch.float64, device=device)
    x = fft_conv_same(fft_conv_same(x, fir["bandpass"]), fir["notch"])
    aa = fir["antialias"]
    out = torch.empty((x.shape[0], len(bank.wavelets), x.shape[1] // bank.decim), dtype=torch.float32, device=device)
    for i, power in enumerate(_morlet_power(x, bank)):
        out[:, i] = fft_conv_same(power, aa)[..., ::bank.decim].to(torch.float32)
    return out.cpu().numpy()


def train_column_ranges(val_block: int | None, train_blocks: list[int], cfg: dict[str, Any]) -> dict[int, tuple[int, int]]:
    d = cfg["_derived"]
    purge = cfg["preprocessing_p1"]["purge_columns"]
    ranges: dict[int, tuple[int, int]] = {}
    for b in train_blocks:
        lo = d["valid_lo"] + (purge if (val_block is not None and b == val_block + 1) else 0)
        hi = d["valid_hi"] - (purge if (val_block is not None and b == val_block - 1) else 0)
        ranges[b] = (lo, hi)
    return ranges


def train_window_indices(train_ranges: dict[int, tuple[int, int]], window: int, stride: int) -> np.ndarray:
    rows = []
    for b, (lo, hi) in sorted(train_ranges.items()):
        starts = np.arange(lo, hi - window + 1, stride, dtype=np.int64)
        rows.append(np.stack([np.full_like(starts, b), starts], axis=1))
    return np.concatenate(rows, axis=0)


def eval_window_starts(lo: int, hi: int, window: int, stride: int) -> np.ndarray:
    starts = list(range(lo, hi - window + 1, stride))
    if starts[-1] != hi - window:
        starts.append(hi - window)
    return np.asarray(starts, dtype=np.int64)


@dataclass
class P1FoldData:
    subject: str
    fold: str
    X: np.ndarray
    Y: np.ndarray
    y_min: np.ndarray
    y_scale: np.ndarray
    x_center: np.ndarray
    x_scale: np.ndarray
    clip_lower: np.ndarray
    clip_upper: np.ndarray
    kept_channels: np.ndarray
    train_index: np.ndarray
    val_block: int | None
    val_starts: np.ndarray | None
    valid_lo: int
    valid_hi: int
    delay: int
    window: int
    n_channels: int
    n_freqs: int

    def inverse_y(self, y_scaled: np.ndarray) -> np.ndarray:
        return (y_scaled - self.y_min[:, None]) / self.y_scale[:, None]

    def val_target_slice(self) -> slice:
        return slice(self.valid_lo + self.delay, self.valid_hi + self.delay)


@dataclass
class P1TestSegment:
    X: np.ndarray
    y_true: np.ndarray
    starts: np.ndarray
    lo: int
    hi: int
    clipped_fraction: float


def compute_p1_fold(
    ecog_raw: np.ndarray,
    dg_raw: np.ndarray,
    subject: str,
    fold_name: str | None,
    cfg: dict[str, Any],
    bank: FilterBankP1 | None = None,
    device: torch.device | None = None,
) -> P1FoldData:
    device = resolve_device(cfg["preprocessing_p1"]["device"]) if device is None else device
    bank = build_filter_bank_p1(cfg) if bank is None else bank
    prep, d = cfg["preprocessing_p1"], cfg["_derived"]
    n_blocks = d["n_blocks"]

    excluded = cfg["data"]["subjects"][subject]["excluded"]
    ecog_clean, kept = exclude_channels(ecog_raw, excluded)

    if fold_name is None:
        val_block = None
        train_blocks = list(range(n_blocks))
        fold_label = "FULL_B1_B5"
    else:
        val_block, train_blocks = fold_blocks(fold_name, cfg)
        fold_label = fold_name

    raw_blocks = split_blocks(ecog_clean, n_blocks)
    cl = cfg["cleaning"]
    clip_params = fit_mad_clip([raw_blocks[b] for b in train_blocks], cl["clip_k"], cl["mad_scale"], cl["mad_floor"])
    clipped_blocks = [apply_mad_clip(blk, clip_params)[0] for blk in raw_blocks]

    glove_blocks = np.stack([interpolate_glove_cubic_spline(g, cfg) for g in split_blocks(dg_raw, n_blocks)])

    n_freqs = len(bank.wavelets)
    n_ch = len(kept)
    n_feat = n_ch * n_freqs
    X = np.empty((n_blocks, n_feat, d["block_columns"]), dtype=np.float32)
    for b, blk in enumerate(clipped_blocks):
        X[b] = block_features_p1(blk, bank, device).reshape(n_feat, -1)

    tr_ranges = train_column_ranges(val_block, train_blocks, cfg)
    x_train = np.concatenate([X[b][:, lo:hi] for b, (lo, hi) in tr_ranges.items()], axis=1).T
    robust = RobustScaler(quantile_range=tuple(prep["robust_quantile_range"]), unit_variance=True).fit(x_train)
    del x_train

    center = robust.center_.astype(np.float32)[:, None]
    scale = robust.scale_.astype(np.float32)[:, None]
    for b in range(n_blocks):
        X[b] -= center
        X[b] /= scale

    delay = d["delay_columns"]
    y_train = np.concatenate([glove_blocks[b][:, lo + delay:hi + delay] for b, (lo, hi) in tr_ranges.items()], axis=1).T
    minmax = MinMaxScaler().fit(y_train)
    Y = (glove_blocks * minmax.scale_[None, :, None] + minmax.min_[None, :, None]).astype(np.float32)

    tr_index = train_window_indices(tr_ranges, prep["window"], prep["train_stride"])
    val_starts = eval_window_starts(d["valid_lo"], d["valid_hi"], prep["window"], prep["val_stride"]) if val_block is not None else None

    return P1FoldData(
        subject=subject,
        fold=fold_label,
        X=X,
        Y=Y,
        y_min=minmax.min_.astype(np.float64),
        y_scale=minmax.scale_.astype(np.float64),
        x_center=robust.center_.astype(np.float64),
        x_scale=robust.scale_.astype(np.float64),
        clip_lower=clip_params["lower"].astype(np.float64),
        clip_upper=clip_params["upper"].astype(np.float64),
        kept_channels=kept,
        train_index=tr_index,
        val_block=val_block,
        val_starts=val_starts,
        valid_lo=d["valid_lo"],
        valid_hi=d["valid_hi"],
        delay=delay,
        window=prep["window"],
        n_channels=n_ch,
        n_freqs=n_freqs,
    )


def prepare_p1_test_segment(
    test_ecog_raw: np.ndarray,
    test_glove: np.ndarray,
    fold_data: P1FoldData,
    cfg: dict[str, Any],
    bank: FilterBankP1 | None = None,
    device: torch.device | None = None,
) -> P1TestSegment:
    device = resolve_device(cfg["preprocessing_p1"]["device"]) if device is None else device
    bank = build_filter_bank_p1(cfg) if bank is None else bank
    prep, d = cfg["preprocessing_p1"], cfg["_derived"]

    excluded = cfg["data"]["subjects"][fold_data.subject]["excluded"]
    ecog_clean, kept = exclude_channels(test_ecog_raw, excluded)
    if not np.array_equal(kept, fold_data.kept_channels):
        raise ValueError("Canales conservados en test no coinciden con train")

    clip_params = {"lower": fold_data.clip_lower, "upper": fold_data.clip_upper}
    clipped, n_low, n_high = apply_mad_clip(ecog_clean, clip_params)
    clipped_fraction = float((n_low.sum() + n_high.sum()) / ecog_clean.size)

    X = block_features_p1(clipped, bank, device).reshape(fold_data.n_channels * fold_data.n_freqs, -1)
    X -= fold_data.x_center.astype(np.float32)[:, None]
    X /= fold_data.x_scale.astype(np.float32)[:, None]

    lo = prep["edge_columns"]
    hi = X.shape[1] - prep["edge_columns"]
    delay = d["delay_columns"]
    if hi + delay > test_glove.shape[1]:
        raise ValueError("Segmento de test insuficiente para el retardo")

    y_true = np.ascontiguousarray(test_glove[:, lo + delay:hi + delay], dtype=np.float64)
    starts = eval_window_starts(lo, hi, prep["window"], prep["val_stride"])
    return P1TestSegment(X=X, y_true=y_true, starts=starts, lo=lo, hi=hi, clipped_fraction=clipped_fraction)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_p1_cache(fold_data: P1FoldData, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{fold_data.subject}_{fold_data.fold}_P1"
    npz_path = out / f"{stem}.npz"
    meta_path = out / f"{stem}_meta.json"

    np.savez_compressed(
        npz_path,
        X=fold_data.X,
        Y=fold_data.Y,
        y_min=fold_data.y_min,
        y_scale=fold_data.y_scale,
        x_center=fold_data.x_center,
        x_scale=fold_data.x_scale,
        clip_lower=fold_data.clip_lower,
        clip_upper=fold_data.clip_upper,
        kept_channels=fold_data.kept_channels,
        train_index=fold_data.train_index,
        val_starts=fold_data.val_starts if fold_data.val_starts is not None else np.array([], dtype=np.int64),
    )
    meta = {
        "subject": fold_data.subject,
        "fold": fold_data.fold,
        "preprocessing": "P1_no_CMR",
        "val_block": fold_data.val_block,
        "valid_lo": fold_data.valid_lo,
        "valid_hi": fold_data.valid_hi,
        "delay": fold_data.delay,
        "window": fold_data.window,
        "n_channels": fold_data.n_channels,
        "n_freqs": fold_data.n_freqs,
        "X_shape": list(fold_data.X.shape),
        "Y_shape": list(fold_data.Y.shape),
        "n_train_windows": int(len(fold_data.train_index)),
        "npz_file": npz_path.name,
        "sha256": _sha256_file(npz_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path, meta_path


def load_p1_cache(cache_dir: str | Path, subject: str, fold_label: str, verify_sha256: bool = True) -> P1FoldData:
    base = Path(cache_dir)
    stem = f"{subject}_{fold_label}_P1"
    npz_path = base / f"{stem}.npz"
    meta_path = base / f"{stem}_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if verify_sha256 and _sha256_file(npz_path) != meta["sha256"]:
        raise ValueError(f"Corrupción detectada en {npz_path}: SHA-256 no coincide")
    z = np.load(npz_path)
    val_starts = z["val_starts"]
    return P1FoldData(
        subject=meta["subject"],
        fold=meta["fold"],
        X=z["X"],
        Y=z["Y"],
        y_min=z["y_min"],
        y_scale=z["y_scale"],
        x_center=z["x_center"],
        x_scale=z["x_scale"],
        clip_lower=z["clip_lower"],
        clip_upper=z["clip_upper"],
        kept_channels=z["kept_channels"],
        train_index=z["train_index"],
        val_block=meta["val_block"],
        val_starts=val_starts if val_starts.size > 0 else None,
        valid_lo=meta["valid_lo"],
        valid_hi=meta["valid_hi"],
        delay=meta["delay"],
        window=meta["window"],
        n_channels=meta["n_channels"],
        n_freqs=meta["n_freqs"],
    )

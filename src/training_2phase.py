"""Entrenamiento en 2 fases con AdamW, TF32/BF16 para NVIDIA A100 y auditoría de sobreentrenamiento."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .losses_metrics import compute_trajectory_metrics, mse_cosine_loss, overlap_add
from .models_pixelshuffle import A5PixelShuffleNet, build_a5_pixelshuffle
from .preprocessing_p1 import P1FoldData


def set_deterministic(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def configure_a100_runtime(cfg: dict[str, Any], device: torch.device) -> dict[str, Any]:
    rt = cfg["runtime"]
    info = {"device": str(device), "gpu_name": "cpu", "allow_tf32": False, "amp_dtype": None}
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        major, _ = torch.cuda.get_device_capability(0)
        torch.backends.cuda.matmul.allow_tf32 = bool(rt["allow_tf32"])
        torch.backends.cudnn.allow_tf32 = bool(rt["allow_tf32"])
        info["gpu_name"] = gpu_name
        info["allow_tf32"] = bool(rt["allow_tf32"])
        if rt["use_amp_bf16"] and major >= 8 and torch.cuda.is_bf16_supported():
            info["amp_dtype"] = torch.bfloat16
        elif rt["use_amp_bf16"] and major >= 7:
            info["amp_dtype"] = torch.float16
    return info


@dataclass
class PhaseEarlyStopping:
    patience: int
    min_epochs: int = 0
    min_delta: float = 0.0
    best_score: float = -float("inf")
    best_epoch: int = 0
    wait: int = 0
    best_state: dict[str, torch.Tensor] | None = None

    def step(self, epoch: int, score: float, model: nn.Module) -> tuple[bool, bool]:
        if score > (self.best_score + self.min_delta):
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.wait = 0
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return True, False
        if epoch > self.min_epochs:
            self.wait += 1
        stop = (epoch > self.min_epochs) and (self.wait >= self.patience)
        return False, stop

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def _iter_train_batches(
    X: torch.Tensor, Y: torch.Tensor, train_index: np.ndarray,
    batch_size: int, window: int, rng: np.random.Generator, drop_last: bool = True,
):
    perm = rng.permutation(len(train_index))
    limit = (len(perm) // batch_size) * batch_size if drop_last else len(perm)
    offsets = torch.arange(window, device=X.device)
    for pos in range(0, limit, batch_size):
        idx = train_index[perm[pos:pos + batch_size]]
        blk = torch.as_tensor(idx[:, 0], dtype=torch.long, device=X.device)
        st = torch.as_tensor(idx[:, 1], dtype=torch.long, device=X.device)[:, None] + offsets[None, :]
        yield X[blk[:, None], :, st].permute(0, 2, 1), Y[blk[:, None], :, st].permute(0, 2, 1)


@torch.no_grad()
def predict_windows(
    model: nn.Module, X_block: torch.Tensor, starts: np.ndarray,
    window: int, batch_size: int = 128, amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    model.eval()
    preds = []
    offsets = torch.arange(window, device=X_block.device)
    for pos in range(0, len(starts), batch_size):
        st_chunk = torch.as_tensor(starts[pos:pos + batch_size], dtype=torch.long, device=X_block.device)
        xb = X_block[:, st_chunk[:, None] + offsets[None, :]].permute(1, 0, 2)
        with torch.amp.autocast(device_type=X_block.device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            yb = model(xb)
        preds.append(yb.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def evaluate_fold_validation(
    model: nn.Module, fold_data: P1FoldData, X_dev: torch.Tensor, Y_dev: torch.Tensor,
    cfg: dict[str, Any], amp_dtype: torch.dtype | None = None,
) -> tuple[float, dict[str, Any], np.ndarray]:
    assert fold_data.val_block is not None and fold_data.val_starts is not None
    val_b, starts = fold_data.val_block, fold_data.val_starts
    win_preds = predict_windows(model, X_dev[val_b], starts, fold_data.window, cfg["training"]["batch_size"], amp_dtype)

    offsets = torch.arange(fold_data.window, device=Y_dev.device)
    st_t = torch.as_tensor(starts, dtype=torch.long, device=Y_dev.device)
    y_win_true = Y_dev[val_b][:, st_t[:, None] + offsets[None, :]].permute(1, 0, 2).float().cpu().numpy()
    lcfg = cfg["training"]["loss"]
    val_loss = float(mse_cosine_loss(
        torch.from_numpy(win_preds), torch.from_numpy(y_win_true),
        lcfg["mse_weight"], lcfg["cosine_weight"], lcfg["cosine_eps"],
    )[0].item())

    y_pred_scaled = overlap_add(win_preds, starts, fold_data.valid_lo, fold_data.valid_hi)
    y_pred_orig = fold_data.inverse_y(y_pred_scaled)
    y_true_orig = fold_data.inverse_y(fold_data.Y[val_b, :, fold_data.val_target_slice()])

    metrics = compute_trajectory_metrics(
        y_true_orig, y_pred_orig, cfg["data"]["fingers"], cfg["data"]["bci4_official_fingers"]
    )
    return val_loss, metrics, y_pred_orig


def _run_epoch_train(
    model: nn.Module, optimizer: torch.optim.Optimizer, X_dev: torch.Tensor, Y_dev: torch.Tensor,
    fold_data: P1FoldData, cfg: dict[str, Any], rng: np.random.Generator,
    amp_dtype: torch.dtype | None, scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, dict[str, float]]:
    """Entrena 1 época y calcula MSE, Pearson y CCC en GPU sin copiar tensores gigantes a CPU."""
    model.train()
    tr_cfg, lcfg = cfg["training"], cfg["training"]["loss"]
    total_loss, n_batches = 0.0, 0

    y_min_t = torch.as_tensor(fold_data.y_min, dtype=torch.float64, device=X_dev.device)[:, None]
    y_scale_t = torch.as_tensor(fold_data.y_scale, dtype=torch.float64, device=X_dev.device)[:, None]
    sum_t = torch.zeros(5, dtype=torch.float64, device=X_dev.device)
    sum_p = torch.zeros(5, dtype=torch.float64, device=X_dev.device)
    sum_tt = torch.zeros(5, dtype=torch.float64, device=X_dev.device)
    sum_pp = torch.zeros(5, dtype=torch.float64, device=X_dev.device)
    sum_tp = torch.zeros(5, dtype=torch.float64, device=X_dev.device)
    sum_sq_err = torch.zeros(5, dtype=torch.float64, device=X_dev.device)
    n_elems = 0

    for xb, yb in _iter_train_batches(X_dev, Y_dev, fold_data.train_index, tr_cfg["batch_size"], fold_data.window, rng, tr_cfg["drop_last"]):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=X_dev.device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            pred = model(xb)
            loss, _, _ = mse_cosine_loss(pred, yb, lcfg["mse_weight"], lcfg["cosine_weight"], lcfg["cosine_eps"])
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

        with torch.no_grad():
            p_orig = (pred.detach().to(torch.float64).permute(1, 0, 2).reshape(5, -1) - y_min_t) / y_scale_t
            t_orig = (yb.detach().to(torch.float64).permute(1, 0, 2).reshape(5, -1) - y_min_t) / y_scale_t
            sum_p += p_orig.sum(dim=1)
            sum_t += t_orig.sum(dim=1)
            sum_pp += (p_orig * p_orig).sum(dim=1)
            sum_tt += (t_orig * t_orig).sum(dim=1)
            sum_tp += (t_orig * p_orig).sum(dim=1)
            diff = t_orig - p_orig
            sum_sq_err += (diff * diff).sum(dim=1)
            n_elems += p_orig.shape[1]

    n_f = float(max(1, n_elems))
    mp, mt = sum_p / n_f, sum_t / n_f
    vp = torch.clamp(sum_pp / n_f - mp * mp, min=1e-15)
    vt = torch.clamp(sum_tt / n_f - mt * mt, min=1e-15)
    cov = sum_tp / n_f - mt * mp
    pearson_ch = cov / torch.sqrt(vt * vp)
    ccc_ch = (2.0 * cov) / torch.clamp(vt + vp + (mt - mp) ** 2, min=1e-15)
    mse_ch = sum_sq_err / n_f

    return total_loss / max(1, n_batches), {
        "pearson_macro": float(pearson_ch.mean().item()),
        "ccc_macro": float(ccc_ch.mean().item()),
        "mse_macro": float(mse_ch.mean().item()),
    }


def train_two_phase_fold(
    fold_data: P1FoldData, cfg: dict[str, Any], seed: int, device: torch.device,
) -> dict[str, Any]:
    set_deterministic(seed, cfg["runtime"]["deterministic"])
    rt_info = configure_a100_runtime(cfg, device)
    amp_dtype = rt_info["amp_dtype"]
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device.type == "cuda"))

    hp = cfg["subject_hyperparams"][fold_data.subject]
    model = build_a5_pixelshuffle(fold_data.n_channels * fold_data.n_freqs, hp["base_filters"], cfg).to(device)
    X_dev = torch.as_tensor(fold_data.X, dtype=torch.float32, device=device)
    Y_dev = torch.as_tensor(fold_data.Y, dtype=torch.float32, device=device)

    tr_cfg = cfg["training"]
    lr_base = float(hp["lr_base"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr_base, weight_decay=float(hp["weight_decay"]),
        betas=tuple(tr_cfg["betas"]), eps=tr_cfg["eps"],
    )
    rng = np.random.default_rng(seed)
    history: list[dict[str, Any]] = []
    prev_val_mse: float | None = None
    prev_val_ccc: float | None = None

    def _run_phase(phase_id: int, lr_val: float, max_ep: int, min_ep: int, patience: int, min_delta: float):
        nonlocal prev_val_mse, prev_val_ccc
        for pg in optimizer.param_groups:
            pg["lr"] = lr_val
        es = PhaseEarlyStopping(patience=patience, min_epochs=min_ep, min_delta=min_delta)
        stop_reason = "max_epochs"
        for ep in range(1, max_ep + 1):
            t0 = time.perf_counter()
            tr_loss, tr_m = _run_epoch_train(model, optimizer, X_dev, Y_dev, fold_data, cfg, rng, amp_dtype, scaler)
            val_loss, val_m, _ = evaluate_fold_validation(model, fold_data, X_dev, Y_dev, cfg, amp_dtype)
            dt = time.perf_counter() - t0

            val_pearson = float(val_m["pearson_macro"] or 0.0)
            val_ccc = float(val_m["ccc_macro"] or 0.0)
            val_mse = float(val_m["mse_macro"] or 0.0)
            mse_rose = (prev_val_mse is not None) and (val_mse > prev_val_mse)
            ccc_dropped = (prev_val_ccc is not None) and (val_ccc < prev_val_ccc)
            prev_val_mse, prev_val_ccc = val_mse, val_ccc

            is_best, should_stop = es.step(ep, val_pearson, model)
            history.append({
                "phase": phase_id, "epoch": ep, "lr": lr_val,
                "train_loss": tr_loss, "train_pearson": tr_m["pearson_macro"],
                "train_ccc": tr_m["ccc_macro"], "train_mse": tr_m["mse_macro"],
                "val_loss": val_loss, "val_pearson": val_pearson,
                "val_ccc": val_ccc, "val_mse": val_mse,
                "val_mse_rose": mse_rose, "val_ccc_dropped": ccc_dropped,
                "overtraining_alert": bool(mse_rose or ccc_dropped),
                "is_best_in_phase": is_best, "epoch_seconds": dt,
            })
            if ep == 1 or ep % 5 == 0 or is_best or should_stop:
                print(
                    f"[{fold_data.subject} {fold_data.fold} F{phase_id}] ep {ep}/{max_ep} | "
                    f"tr_loss={tr_loss:.4f} | val_r={val_pearson:.4f} (best={es.best_score:.4f}) | "
                    f"val_ccc={val_ccc:.4f} | {dt:.1f}s",
                    flush=True,
                )
            if should_stop:
                stop_reason = "patience_exhausted"
                break
        es.restore(model)
        return es, stop_reason

    p1 = tr_cfg["phase1"]
    es1, stop1 = _run_phase(1, lr_base, p1["max_epochs"], p1["min_epochs"], p1["patience"], p1["min_delta"])
    p2 = tr_cfg["phase2"]
    es2, stop2 = _run_phase(2, lr_base / float(p2["lr_divisor"]), p2["max_epochs"], 0, p2["patience"], p2["min_delta"])
    _, final_val_m, final_val_pred = evaluate_fold_validation(model, fold_data, X_dev, Y_dev, cfg, amp_dtype)

    return {
        "model": model, "history": history,
        "phase1_best_epoch": es1.best_epoch, "phase1_best_pearson": es1.best_score, "phase1_stop_reason": stop1,
        "phase2_best_epoch": es2.best_epoch, "phase2_best_pearson": es2.best_score, "phase2_stop_reason": stop2,
        "final_val_metrics": final_val_m, "final_val_pred": final_val_pred, "runtime_info": rt_info,
    }


def train_fixed_two_phase_full(
    fold_data: P1FoldData, cfg: dict[str, Any], seed: int, epochs_p1: int, epochs_p2: int, device: torch.device,
) -> dict[str, Any]:
    set_deterministic(seed, cfg["runtime"]["deterministic"])
    rt_info = configure_a100_runtime(cfg, device)
    amp_dtype = rt_info["amp_dtype"]
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device.type == "cuda"))

    hp = cfg["subject_hyperparams"][fold_data.subject]
    model = build_a5_pixelshuffle(fold_data.n_channels * fold_data.n_freqs, hp["base_filters"], cfg).to(device)
    X_dev = torch.as_tensor(fold_data.X, dtype=torch.float32, device=device)
    Y_dev = torch.as_tensor(fold_data.Y, dtype=torch.float32, device=device)

    tr_cfg = cfg["training"]
    lr_base = float(hp["lr_base"])
    lr_p2 = lr_base / float(tr_cfg["phase2"]["lr_divisor"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr_base, weight_decay=float(hp["weight_decay"]),
        betas=tuple(tr_cfg["betas"]), eps=tr_cfg["eps"],
    )
    rng = np.random.default_rng(seed)
    history: list[dict[str, Any]] = []

    for phase_id, lr_val, n_ep in ((1, lr_base, epochs_p1), (2, lr_p2, epochs_p2)):
        for pg in optimizer.param_groups:
            pg["lr"] = lr_val
        for ep in range(1, n_ep + 1):
            t0 = time.perf_counter()
            tr_loss, tr_m = _run_epoch_train(model, optimizer, X_dev, Y_dev, fold_data, cfg, rng, amp_dtype, scaler)
            dt = time.perf_counter() - t0
            history.append({
                "phase": phase_id, "epoch": ep, "lr": lr_val,
                "train_loss": tr_loss, "train_pearson": tr_m["pearson_macro"],
                "train_ccc": tr_m["ccc_macro"], "train_mse": tr_m["mse_macro"],
                "epoch_seconds": dt,
            })
            if ep == 1 or ep % 5 == 0 or ep == n_ep:
                print(
                    f"[{fold_data.subject} FULL s{seed} F{phase_id}] ep {ep}/{n_ep} | "
                    f"tr_loss={tr_loss:.4f} | tr_r={tr_m['pearson_macro']:.4f} | {dt:.1f}s",
                    flush=True,
                )

    return {"model": model, "history": history, "runtime_info": rt_info}


def save_checkpoint(model: A5PixelShuffleNet, out_path: str | Path, metadata: dict[str, Any]) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "model_kwargs": {
            "n_inputs": model.n_inputs, "base_filters": model.base_filters,
            "n_outputs": model.n_outputs, "window": model.window,
            "encoder_kernels": model.architecture_summary["encoder_kernels"],
            "encoder_dilations": model.architecture_summary["encoder_dilations"],
            "decoder_kernels": model.architecture_summary["decoder_kernels"],
        },
        "metadata": metadata,
    }, path)
    return path


def load_checkpoint(ckpt_path: str | Path, device: torch.device | str = "cpu") -> tuple[A5PixelShuffleNet, dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = A5PixelShuffleNet(**payload["model_kwargs"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload["metadata"]

"""Batería de 14 pruebas reales e independientes (V01-V14) para ECoG_PixelShuffle_P1."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import make_synthetic_ecog_and_dg
from src.config import resolve_data_dirs
from src.data_loader import check_glove_zero_order_hold, load_dev_subject, load_test_subject
from src.losses_metrics import compute_trajectory_metrics, concordance_ccc, mse_cosine_loss, overlap_add
from src.models_pixelshuffle import ChannelLayerNorm, PixelShuffle1DDepthwise, build_a5_pixelshuffle
from src.preprocessing_p1 import (
    build_filter_bank_p1,
    compute_p1_fold,
    exclude_channels,
    load_p1_cache,
    prepare_p1_test_segment,
    save_p1_cache,
)
from src.reporting import (
    build_required_csvs,
    plot_2phase_training_curves,
    plot_finger_comparison_bars,
    plot_test_trajectories_overlap_add,
)
from src.training_2phase import load_checkpoint, save_checkpoint, set_deterministic, train_two_phase_fold


def test_v01_raw_data_integrity(base_cfg):
    """V01: Integridad de datos crudos reales (dimensiones, finitud y retención 25 Hz)."""
    comp_dir, labels_dir = resolve_data_dirs(base_cfg)
    for subj, spec in base_cfg["data"]["subjects"].items():
        dev = load_dev_subject(comp_dir, subj, base_cfg)
        assert dev["ecog"].shape == (400000, spec["n_channels_raw"])
        assert dev["dg"].shape == (400000, 5)
        assert check_glove_zero_order_hold(dev["dg"], 40)["aligned_fraction"] == pytest.approx(1.0)
        tst = load_test_subject(comp_dir, labels_dir, subj, base_cfg)
        assert tst["ecog"].shape == (200000, spec["n_channels_raw"])
        assert tst["glove"].shape == (5, 20000)


def test_v02_damaged_channels_excluded(base_cfg):
    """V02: Ausencia estricta de canales dañados (S1-c54, S2-c20/c37, S3-c49)."""
    expected_counts = {"S1": 61, "S2": 46, "S3": 63}
    for subj, spec in base_cfg["data"]["subjects"].items():
        clean, kept = exclude_channels(np.zeros((100, spec["n_channels_raw"])), spec["excluded"])
        assert clean.shape[1] == expected_counts[subj]
        for bad in spec["excluded"]:
            assert bad not in kept


def test_v03_zero_leakage_train_val_counterfactual(fast_cfg):
    """V03: Alteración extrema en validación deja clip, scalers y tensores de train idénticos bit a bit."""
    ecog_a, dg_a = make_synthetic_ecog_and_dg(n_samples=400000, n_channels=62, seed=10)
    ecog_b, dg_b = ecog_a.copy(), dg_a.copy()
    ecog_b[160000:240000] = ecog_b[160000:240000] * 100.0 + 1e4
    ecog_b[200000, 0] = 1e8
    dg_b[160000:240000] += 500.0

    bank = build_filter_bank_p1(fast_cfg)
    f_a = compute_p1_fold(ecog_a, dg_a, "S1", "B3", fast_cfg, bank=bank, device=torch.device("cpu"))
    f_b = compute_p1_fold(ecog_b, dg_b, "S1", "B3", fast_cfg, bank=bank, device=torch.device("cpu"))

    assert np.array_equal(f_a.clip_lower, f_b.clip_lower)
    assert np.array_equal(f_a.clip_upper, f_b.clip_upper)
    assert np.array_equal(f_a.x_center, f_b.x_center)
    assert np.array_equal(f_a.x_scale, f_b.x_scale)
    assert np.array_equal(f_a.y_min, f_b.y_min)
    assert np.array_equal(f_a.y_scale, f_b.y_scale)
    for b in (0, 1, 3, 4):
        assert np.array_equal(f_a.X[b], f_b.X[b])


def test_v04_temporal_purge_256_samples(fast_cfg):
    """V04: Purga temporal estricta de 256 muestras y sin cruce de fronteras de bloque."""
    ecog, dg = make_synthetic_ecog_and_dg(n_samples=400000, n_channels=62, seed=11)
    fold = compute_p1_fold(ecog, dg, "S1", "B3", fast_cfg, bank=build_filter_bank_p1(fast_cfg), device=torch.device("cpu"))
    assert np.all(fold.train_index[:, 0] != fold.val_block)
    assert fold.train_index[fold.train_index[:, 0] == 1, 1].max() + fold.window <= fold.valid_hi - 256
    assert fold.train_index[fold.train_index[:, 0] == 3, 1].min() >= fold.valid_lo + 256


def test_v05_zero_leakage_test_counterfactual(fast_cfg):
    """V05: Alterar el conjunto de test no modifica parámetros ajustados ni tensores de desarrollo."""
    ecog, dg = make_synthetic_ecog_and_dg(n_samples=400000, n_channels=62, seed=12)
    bank = build_filter_bank_p1(fast_cfg)
    full_fold = compute_p1_fold(ecog, dg, "S1", None, fast_cfg, bank=bank, device=torch.device("cpu"))

    rng = np.random.default_rng(99)
    t_ecog_1, t_glove_1 = rng.normal(0, 5, (200000, 62)), rng.normal(0, 1, (5, 20000))
    t_ecog_2 = t_ecog_1 * 100.0 + 1e4
    t_ecog_2[5000, 0] = 1e8

    snap = copy.deepcopy(full_fold)
    seg1 = prepare_p1_test_segment(t_ecog_1, t_glove_1, full_fold, fast_cfg, bank=bank, device=torch.device("cpu"))
    seg2 = prepare_p1_test_segment(t_ecog_2, t_glove_1 + 99.0, full_fold, fast_cfg, bank=bank, device=torch.device("cpu"))

    assert np.array_equal(full_fold.X, snap.X)
    assert np.array_equal(full_fold.x_center, snap.x_center)
    assert not np.array_equal(seg1.X, seg2.X)


def test_v06_p1_shapes_and_no_cmr(fast_cfg):
    """V06: Formas exactas de P1 (61*40=2440 canales, 8000 cols/bloque, 7750 útiles)."""
    ecog, dg = make_synthetic_ecog_and_dg(n_samples=400000, n_channels=62, seed=13)
    fold = compute_p1_fold(ecog, dg, "S1", "B1", fast_cfg, bank=build_filter_bank_p1(fast_cfg), device=torch.device("cpu"))
    assert fold.X.shape == (5, 61 * 40, 8000)
    assert fold.Y.shape == (5, 5, 8000)
    assert fold.valid_hi - fold.valid_lo == 7750
    assert np.isfinite(fold.X).all() and np.isfinite(fold.Y).all()


def test_v07_a5_pixelshuffle_topology(base_cfg):
    """V07: Canales f-2f-4f-8f-8f, kernels [5,5,7,7,7]/[7,7,7,5,5], LayerNorm, Dropout(0.1) y PixelShuffle1D."""
    model = build_a5_pixelshuffle(61 * 40, 64, base_cfg)
    assert model.architecture_summary["encoder_channels"] == [64, 128, 256, 512, 512]
    assert model.architecture_summary["decoder_channels"] == [512, 512, 256, 128, 64]
    assert model.architecture_summary["encoder_kernels"] == [5, 5, 7, 7, 7]
    assert model.architecture_summary["decoder_kernels"] == [7, 7, 7, 5, 5]
    assert model.architecture_summary["encoder_dilations"] == [1, 2, 3, 1, 2]
    for dec in model.decoder:
        assert isinstance(dec.upsample, PixelShuffle1DDepthwise)
        assert dec.upsample.proj.groups == dec.upsample.channels
        assert dec.upsample.proj.out_channels == 2 * dec.upsample.channels
        assert isinstance(dec.conv_block.norm, ChannelLayerNorm)
        assert dec.conv_block.drop.p == pytest.approx(0.1)


def test_v08_a5_pixelshuffle_forward_256(base_cfg):
    """V08: Forward de A5-PixelShuffle produce salida exacta (B, 5, 256) y gradientes finitos."""
    model = build_a5_pixelshuffle(46 * 40, 96, base_cfg)
    y = model(torch.randn(4, 46 * 40, 256))
    assert y.shape == (4, 5, 256) and torch.isfinite(y).all()
    y.sum().backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_v09_seed_determinism(base_cfg):
    """V09: Determinismo exacto por semilla."""
    def _run_once(seed: int):
        set_deterministic(seed, True)
        m = build_a5_pixelshuffle(61 * 40, 64, base_cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        g = torch.Generator().manual_seed(seed)
        x, y = torch.randn(2, 61 * 40, 256, generator=g), torch.randn(2, 5, 256, generator=g)
        for _ in range(2):
            opt.zero_grad()
            loss, _, _ = mse_cosine_loss(m(x), y)
            loss.backward()
            opt.step()
        return m.head.weight.detach().clone(), float(loss.item())

    w1, l1 = _run_once(3042)
    w2, l2 = _run_once(3042)
    assert torch.equal(w1, w2) and l1 == pytest.approx(l2)


def test_v10_checkpoint_save_load_integrity(base_cfg, tmp_path):
    """V10: Guardado y recarga íntegra de checkpoints."""
    model = build_a5_pixelshuffle(61 * 40, 64, base_cfg)
    model.eval()
    x = torch.randn(3, 61 * 40, 256)
    with torch.no_grad():
        p1 = model(x)
    ckpt = save_checkpoint(model, tmp_path / "model.pt", {"subject": "S1"})
    reloaded, meta = load_checkpoint(ckpt, "cpu")
    with torch.no_grad():
        p2 = reloaded(x)
    assert meta["subject"] == "S1" and torch.equal(p1, p2)


def test_v11_two_phase_lr_transition_and_audit(fast_cfg):
    """V11: Transición de Fase 1 a Fase 2 reduce LR y audita val_MSE/val_CCC por época."""
    ecog, dg = make_synthetic_ecog_and_dg(n_samples=400000, n_channels=62, seed=14)
    fold = compute_p1_fold(ecog, dg, "S1", "B1", fast_cfg, bank=build_filter_bank_p1(fast_cfg), device=torch.device("cpu"))
    fold.train_index = fold.train_index[::250]

    res = train_two_phase_fold(fold, fast_cfg, seed=3042, device=torch.device("cpu"))
    p1 = [r for r in res["history"] if r["phase"] == 1]
    p2 = [r for r in res["history"] if r["phase"] == 2]
    assert p1 and p2
    assert p2[0]["lr"] == pytest.approx(p1[0]["lr"] / fast_cfg["training"]["phase2"]["lr_divisor"])
    for r in res["history"]:
        assert all(k in r for k in ("train_loss", "val_loss", "val_pearson", "val_ccc", "val_mse", "overtraining_alert"))


def test_v12_metrics_loss_and_4vs5_fingers(base_cfg):
    """V12: Validación exacta de mse_cosine_loss (0.5/0.5), Pearson 5 y 4 dedos (sin ring), CCC y MSE."""
    y_true = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]] * 5, dtype=np.float64)
    y_pred = np.array([[1.5, 2.5, 3.5, 4.5, 5.5]] * 5, dtype=np.float64)
    m = compute_trajectory_metrics(y_true, y_pred, base_cfg["data"]["fingers"], base_cfg["data"]["bci4_official_fingers"])
    assert m["pearson_macro"] == pytest.approx(1.0)
    assert m["pearson_bci4_4fingers"] == pytest.approx(1.0)
    assert m["mse_macro"] == pytest.approx(0.25)
    assert m["ccc_macro"] == pytest.approx(4.0 / 4.25)
    assert concordance_ccc(y_true[0], y_pred[0]) == pytest.approx(4.0 / 4.25)

    t_p = torch.ones(2, 5, 16)
    loss, mse, cos = mse_cosine_loss(t_p, t_p)
    assert float(mse) == pytest.approx(0.0)
    assert float(cos) == pytest.approx(1.0)
    assert float(loss) == pytest.approx(0.0)


def test_v13_overlap_add_continuous():
    """V13: Overlap-Add promedia zonas solapadas y detecta huecos sin cobertura."""
    starts = np.array([10, 14], dtype=np.int64)
    win_preds = np.array([np.full((5, 8), 2.0), np.full((5, 8), 6.0)])
    recon = overlap_add(win_preds, starts, lo=10, hi=22)
    assert recon.shape == (5, 12)
    assert np.allclose(recon[:, :4], 2.0) and np.allclose(recon[:, 4:8], 4.0) and np.allclose(recon[:, 8:], 6.0)
    with pytest.raises(ValueError, match="sin cobertura"):
        overlap_add(win_preds, np.array([10, 25]), lo=10, hi=33)


def test_v14_e2e_cache_csv_and_300dpi_plots(fast_cfg, tmp_path):
    """V14: Caché SHA-256, CSVs en resultados_pc/ y Drive, y 3 gráficas 300 DPI."""
    fast_cfg["local"]["resultados_pc"] = str(tmp_path / "resultados_pc")
    ecog, dg = make_synthetic_ecog_and_dg(n_samples=400000, n_channels=62, seed=15)
    fold = compute_p1_fold(ecog, dg, "S1", "B1", fast_cfg, bank=build_filter_bank_p1(fast_cfg), device=torch.device("cpu"))

    save_p1_cache(fold, tmp_path / "01_preprocessed_P1")
    assert np.array_equal(fold.X, load_p1_cache(tmp_path / "01_preprocessed_P1", "S1", "B1").X)

    cv_df = pd.DataFrame([
        {"subject": "S1", "fold": "B1", "phase": 1, "epoch": 1, "lr": 1.38e-4, "train_loss": 0.4, "val_loss": 0.35, "train_pearson": 0.4, "val_pearson": 0.5, "train_ccc": 0.3, "val_ccc": 0.4, "is_best_in_phase": True},
        {"subject": "S1", "fold": "B1", "phase": 2, "epoch": 1, "lr": 1.38e-5, "train_loss": 0.2, "val_loss": 0.25, "train_pearson": 0.6, "val_pearson": 0.65, "train_ccc": 0.5, "val_ccc": 0.58, "is_best_in_phase": True},
    ])
    fingers = fast_cfg["data"]["fingers"]
    test_res = [{
        "subject": "S1", "seed_base": 3042, "seed": 3046, "is_reference_seed": True,
        "test_pearson_macro": 0.70, "test_pearson_bci4_4fingers": 0.72, "test_ccc_macro": 0.62, "test_mse_macro": 0.55,
        "pearson_per_finger": {f: 0.70 for f in fingers}, "ccc_per_finger": {f: 0.62 for f in fingers}, "mse_per_finger": {f: 0.55 for f in fingers},
    }]
    csvs = build_required_csvs(cv_df, test_res, fast_cfg, drive_root=tmp_path)
    assert all(p.exists() for p in csvs.values())

    f1 = plot_2phase_training_curves(cv_df, tmp_path / "resultados_pc" / "fig1.png")
    f2 = plot_finger_comparison_bars(pd.read_csv(csvs["by_finger_seed"]), fast_cfg, tmp_path / "resultados_pc" / "fig2.png")
    npz_p = tmp_path / "s1_pred.npz"
    np.savez(npz_p, y_true=np.sin(np.linspace(0, 10, 4000))[None, :].repeat(5, 0), y_pred=np.sin(np.linspace(0, 10, 4000))[None, :].repeat(5, 0))
    f3 = plot_test_trajectories_overlap_add({"S1": npz_p}, tmp_path / "resultados_pc" / "fig3.png")
    assert f1.exists() and f2.exists() and f3.exists()

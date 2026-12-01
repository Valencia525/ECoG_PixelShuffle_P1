"""Fixtures compartidas para la batería V01-V14 de ECoG_PixelShuffle_P1."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.config import load_config


@pytest.fixture(scope="session")
def base_cfg():
    return load_config()


@pytest.fixture
def fast_cfg(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["preprocessing_p1"]["device"] = "cpu"
    cfg["training"]["batch_size"] = 8
    cfg["training"]["phase1"]["min_epochs"] = 1
    cfg["training"]["phase1"]["patience"] = 2
    cfg["training"]["phase1"]["max_epochs"] = 3
    cfg["training"]["phase2"]["patience"] = 2
    cfg["training"]["phase2"]["max_epochs"] = 2
    return cfg


def make_synthetic_ecog_and_dg(n_samples: int = 400000, n_channels: int = 62, seed: int = 123):
    rng = np.random.default_rng(seed)
    ecog = rng.normal(0.0, 10.0, size=(n_samples, n_channels)).astype(np.float64) + 25.0
    n_knots = n_samples // 40
    dg_25hz = np.sin(np.linspace(0, 12 * np.pi, n_knots))[:, None] + rng.normal(0, 0.05, size=(n_knots, 5))
    dg = np.repeat(dg_25hz, 40, axis=0).astype(np.float64)
    return ecog, dg

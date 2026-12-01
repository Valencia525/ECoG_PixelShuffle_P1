"""Carga, validación y resolución de rutas PC / Google Drive."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    _populate_derived(cfg, cfg_path.parent.parent)
    validate_config(cfg)
    return cfg


def _populate_derived(cfg: dict[str, Any], project_root: Path) -> None:
    data = cfg["data"]
    prep = cfg["preprocessing_p1"]
    n_blocks = len(cfg["folds"]["names"])
    block_samples = data["n_samples_dev"] // n_blocks
    decim = data["fs_ecog"] // prep["fs_features"]
    block_columns = block_samples // decim
    edge = prep["edge_columns"]
    delay_columns = int(round(prep["delay_ms"] * prep["fs_features"] / 1000.0))

    cfg["_derived"] = {
        "project_root": str(project_root),
        "n_blocks": n_blocks,
        "block_samples": block_samples,
        "decim": decim,
        "block_columns": block_columns,
        "valid_lo": edge,
        "valid_hi": block_columns - edge,
        "delay_columns": delay_columns,
    }


def validate_config(cfg: dict[str, Any]) -> None:
    prep = cfg["preprocessing_p1"]
    if prep.get("use_cmr", True) is not False:
        raise ValueError("P1 debe tener use_cmr=false (sin Referencia Común a la Mediana).")
    if prep["purge_columns"] != 256:
        raise ValueError(f"purge_columns debe ser 256, recibido {prep['purge_columns']}")

    arch = cfg["architecture"]
    if arch["channel_multipliers"] != [1, 2, 4, 8, 8]:
        raise ValueError("channel_multipliers debe ser [1, 2, 4, 8, 8]")
    if arch["encoder_kernels"] != [5, 5, 7, 7, 7]:
        raise ValueError("encoder_kernels debe ser [5, 5, 7, 7, 7]")
    if arch["decoder_kernels"] != [7, 7, 7, 5, 5]:
        raise ValueError("decoder_kernels debe ser [7, 7, 7, 5, 5]")
    if arch["encoder_dilations"] != [1, 2, 3, 1, 2]:
        raise ValueError("encoder_dilations debe seguir patrón serrucho [1, 2, 3, 1, 2]")

    for subj, spec in cfg["data"]["subjects"].items():
        if spec["n_channels_raw"] - len(spec["excluded"]) != spec["n_channels_used"]:
            raise ValueError(f"{subj}: n_channels_used inconsistente con excluded")
        if subj not in cfg["subject_hyperparams"]:
            raise ValueError(f"Faltan hiperparámetros para {subj}")


def resolve_data_dirs(
    cfg: dict[str, Any],
    comp_dir: str | Path | None = None,
    labels_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    env_comp = os.environ.get("ECOG_COMP_DIR")
    env_labels = os.environ.get("ECOG_LABELS_DIR")
    project_root = Path(cfg["_derived"]["project_root"])
    drive_raw = Path(cfg["cloud"]["drive_root"]) / cfg["cloud"]["folders"]["raw_data"]
    mydrive = Path("/content/drive/MyDrive")

    def _find_in_mydrive(filename: str) -> Path | None:
        if not mydrive.exists():
            return None
        for depth_pattern in (f"*/{filename}", f"*/*/{filename}", f"*/*/*/{filename}", f"*/*/*/*/{filename}"):
            matches = sorted(mydrive.glob(depth_pattern))
            if matches:
                return matches[0].parent
        return None

    if comp_dir is not None:
        c_dir = Path(comp_dir)
    elif env_comp:
        c_dir = Path(env_comp)
    elif (drive_raw / "BCICIV_4_mat").exists():
        c_dir = drive_raw / "BCICIV_4_mat"
    elif drive_raw.exists() and (drive_raw / "sub1_comp.mat").exists():
        c_dir = drive_raw
    elif (found_c := _find_in_mydrive("sub1_comp.mat")) is not None:
        c_dir = found_c
    else:
        c_dir = (project_root / cfg["data"]["local_comp_dir"]).resolve()

    if labels_dir is not None:
        l_dir = Path(labels_dir)
    elif env_labels:
        l_dir = Path(env_labels)
    elif (drive_raw / "true_labels").exists():
        l_dir = drive_raw / "true_labels"
    elif drive_raw.exists() and (drive_raw / "sub1_testlabels.mat").exists():
        l_dir = drive_raw
    elif (found_l := _find_in_mydrive("sub1_testlabels.mat")) is not None:
        l_dir = found_l
    else:
        l_dir = (project_root / cfg["data"]["local_labels_dir"]).resolve()

    return c_dir, l_dir


def resolve_output_folders(cfg: dict[str, Any], drive_root: str | Path | None = None) -> dict[str, Path]:
    """Devuelve rutas en Drive (si está montado en Colab) o directamente en resultados_pc/ en local."""
    project_root = Path(cfg["_derived"]["project_root"])
    resultados_pc = project_root / cfg["local"]["resultados_pc"]
    if drive_root is not None:
        base = Path(drive_root)
    elif Path("/content/drive/MyDrive").exists():
        base = Path(cfg["cloud"]["drive_root"])
    else:
        base = resultados_pc
    folders = {key: base / rel for key, rel in cfg["cloud"]["folders"].items()}
    folders["resultados_pc"] = resultados_pc
    return folders


def seed_for(cfg: dict[str, Any], subject: str, fold_or_idx: str | int, base: int) -> int:
    subj_idx = list(cfg["data"]["subjects"]).index(subject)
    fold_idx = cfg["folds"]["names"].index(fold_or_idx) if isinstance(fold_or_idx, str) else int(fold_or_idx)
    return int(base + 5 * subj_idx + fold_idx)

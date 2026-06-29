import argparse
import importlib
import json
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


DATASETS = {
    "aqi": {
        "adj_file": "AQI36",
        "config": "base.yaml",
        "target_dim": 36,
        "seq_len": 36,
        "targetstrategy": "block",
        "missing_pattern": "point",
        "ddpm_entry": "exe_aqi36.py",
        "model_module": "main_model_aqi36",
        "model_class": "Score_aqi36",
        "dataset_module": "dataset_aqi36",
        "datamaker_pkg": "aqi_datamaker",
        "datamaker_module": "aqi_lightningmodule",
        "datamaker_class": "AQI36LightningModule",
        "datamodule_module": "aqi_datamodule",
        "datamodule_class": "AQI36DataModule",
        "student_pkg": "aqi_student",
        "student_module": "aqi_student_lightningmodule",
        "student_class": "AQI36StudentLightningModule",
        "student_datamodule_module": "aqi_student_datamodule",
        "student_datamodule_class": "AQI36DataModule",
        "path": [99, 85, 83, 47, 44, 40, 13],
        "steps": 100,
        "ddpm_samples": 20,
        "s1_samples": 5,
        "s2_samples": 329,
        "huber_q": 0.9,
        "max_steps": 329 * 28 * 30,
        "checkpoint": "save/aqi36_point_20251208_174030/model.pth",
        "ddpm_pattern": "sample_AQI_DDPM/sample_{}.pt",
        "cm_pattern": "sample_AQI_CM/sample_{}.pt",
    },
    "pems04": {
        "adj_file": "PEMS04",
        "config": "traffic.yaml",
        "target_dim": 307,
        "seq_len": 24,
        "targetstrategy": "block",
        "missing_pattern": "point",
        "ddpm_entry": "exe_pems04.py",
        "model_module": "main_model_pems04",
        "model_class": "Score_Pems04",
        "dataset_module": "dataset_pems04",
        "datamaker_pkg": "pems04_datamaker",
        "datamaker_module": "pems04_lightningmodule",
        "datamaker_class": "PEMS04LightningModule",
        "datamodule_module": "pems04_datamodule",
        "datamodule_class": "PeMS04DataModule",
        "student_pkg": "pems04_student",
        "student_module": "pems04_student_lightningmodule",
        "student_class": "Pems04StudentLightningModule",
        "student_datamodule_module": "pems04_student_datamodule",
        "student_datamodule_class": "PeMS04DataModule",
        "path": [49, 42, 41, 10],
        "steps": 50,
        "ddpm_samples": 20,
        "s1_samples": 5,
        "s2_samples": 780,
        "huber_q": 0.9,
        "max_steps": 780 * 28 * 30,
        "checkpoint": "save/pems04_point_20251211_013958/model.pth",
        "ddpm_pattern": "sample_pems04_DDPM/sample_{}.pt",
        "cm_pattern": "sample_pems04_CM/sample_{}.pt",
    },
    "pems08": {
        "adj_file": "PEMS08",
        "config": "traffic1.yaml",
        "target_dim": 170,
        "seq_len": 24,
        "targetstrategy": "block",
        "missing_pattern": "point",
        "ddpm_entry": "exe_pems08.py",
        "model_module": "main_model_pems08",
        "model_class": "Score_Pems08",
        "dataset_module": "dataset_pems08",
        "datamaker_pkg": "pems08_datamaker",
        "datamaker_module": "pems08_lightningmodule",
        "datamaker_class": "PEMS08LightningModule",
        "datamodule_module": "pems08_datamodule",
        "datamodule_class": "PeMS08DataModule",
        "student_pkg": "pems08_student",
        "student_module": "pems08_student_lightningmodule",
        "student_class": "Pems08StudentLightningModule",
        "student_datamodule_module": "pems08_student_datamodule",
        "student_datamodule_class": "PeMS08DataModule",
        "path": [49, 42, 41, 10],
        "steps": 50,
        "ddpm_samples": 20,
        "s1_samples": 5,
        "s2_samples": 780,
        "huber_q": 0.9,
        "max_steps": 780 * 28 * 30,
        "checkpoint": "save/pems08_point_20251226_044202/model.pth",
        "ddpm_pattern": "sample_pems08_DDPM/sample_{}.pt",
        "cm_pattern": "sample_pems08_CM/sample_{}.pt",
    },
}


BACKBONE_ROOTS = {
    "csdi": ROOT,
    "score_cdm": ROOT / "ScoreCDM-TurboDTI",
}


def add_dataset_arg(parser):
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="aqi")


def add_backbone_arg(parser, default="csdi"):
    parser.add_argument("--backbone", choices=sorted(BACKBONE_ROOTS), default=default)


def parse_path(value):
    if value is None or value == "":
        return None
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def uniform_descending_list(length, max_step):
    if length <= 1:
        return [max_step]
    return [round(x) for x in reversed([i * (max_step / (length - 1)) for i in range(length)])]


def device_num(device):
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    return 0


def resolve_repo(backbone):
    repo = BACKBONE_ROOTS[backbone]
    if not repo.exists():
        raise FileNotFoundError(f"Missing backbone root: {repo}")
    return repo


@contextmanager
def repo_context(repo):
    old_cwd = Path.cwd()
    old_path = list(sys.path)
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    try:
        yield
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path


def load_yaml(path):
    import yaml

    with open(path, "r") as f:
        return yaml.safe_load(f)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)


def build_config(args, meta):
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path("config") / config_path
    config = load_yaml(config_path)
    config["model"]["is_unconditional"] = getattr(args, "unconditional", False)
    config["model"]["target_strategy"] = args.targetstrategy
    config["diffusion"]["adj_file"] = meta["adj_file"]
    config["seed"] = args.seed
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["train"]["lr"] = args.lr
    if args.num_steps is not None:
        config["diffusion"]["num_steps"] = args.num_steps
    if args.beta_start is not None:
        config["diffusion"]["beta_start"] = args.beta_start
    if args.beta_end is not None:
        config["diffusion"]["beta_end"] = args.beta_end
    return config


def import_from(module_name, class_name=None):
    module = importlib.import_module(module_name)
    if class_name is None:
        return module
    return getattr(module, class_name)


def seed_everything(seed):
    random.seed(seed)
    try:
        import numpy as np
        import torch
        import pytorch_lightning as pl

        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        pl.seed_everything(seed, workers=True)
    except Exception:
        pass


def patch_sample_patterns(data_module, ddpm_pattern=None, cm_pattern=None, data_type=None, ddpm_ratio=None):
    dataset = getattr(data_module, "train_dataset", None)
    if dataset is None:
        return
    num_samples = getattr(dataset, "num_samples", len(getattr(dataset, "paths", [])))
    old_paths = list(getattr(dataset, "paths", []))
    ddpm_pattern = ddpm_pattern or None
    cm_pattern = cm_pattern or None
    if not ddpm_pattern and not cm_pattern:
        return
    ddpm_pattern = ddpm_pattern or (old_paths[0] if old_paths else None)
    cm_pattern = cm_pattern or ddpm_pattern
    paths = []
    mode = (data_type or "DDPM").upper()
    ratio = 1.0 if ddpm_ratio is None else ddpm_ratio
    for i in range(num_samples):
        if mode == "DDPM":
            paths.append(ddpm_pattern.format(i))
        elif mode == "CM":
            paths.append(cm_pattern.format(i))
        else:
            paths.append(ddpm_pattern.format(i) if random.random() < ratio else cm_pattern.format(i))
    dataset.paths = paths


def load_state(module, attr_name, checkpoint):
    if not checkpoint:
        return
    import torch

    target = getattr(module, attr_name)
    target.load_state_dict(torch.load(checkpoint, map_location=module.device))


def result_payload(model, args, config, extra=None):
    payload = {
        "args": vars(args),
        "config": config,
        "mae": str(getattr(model, "MAE", "")),
        "mse": str(getattr(model, "MSE", "")),
        "mre": str(getattr(model, "MRE", "")),
    }
    if extra:
        payload.update(extra)
    return payload

"""Configuration loading for the BabyAI grounded-language study.

All paths are resolved relative to the repository root (`babyai/`), never
relative to the current working directory, so the scripts behave the same
whether they are called from the repo root or elsewhere.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "run": {
        "id": "main-v1",
        "out_root": "runs",
        "train_device": "cuda",
        "eval_device": "cpu",
    },
    "data": {
        "dir": "data/main-v1",
        "env_id": "BabyAI-GoToLocalS6N3-v0",
        "train_episodes": 4200,
        "val_episodes": 500,
        "test_expert_episodes": 300,
        "budget_total": 5000,
        "split_seed": 12345,
        "subset_seed": 2026,
        "test_seed_start": 1000000,
    },
    "model": {"emb": 32, "vis": 64, "hidden": 128},
    "train": {
        "epochs": 30,
        "batch_size": 64,
        "lr": 0.002,
        "patience": 5,
        "weight_decay": 0.0,
        "optimizer": "adam",
        "seeds": [0, 1, 2],
        "fractions": [1.0, 0.5, 0.2],
        "variants": ["concat", "film"],
    },
    "eval": {
        "s6n3": "BabyAI-GoToLocalS6N3-v0",
        "s7n4": "BabyAI-GoToLocalS7N4-v0",
        "n_seeds": 300,
    },
    "holdout": {"combos": ["red_key", "green_box", "yellow_ball"]},
}


def deep_update(base, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path=None):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as fh:
            user = yaml.safe_load(fh) or {}
        deep_update(cfg, user)
    cfg["_root"] = str(ROOT)
    cfg["_config_path"] = str(path or "")
    return cfg


def resolve_path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p

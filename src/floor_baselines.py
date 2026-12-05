"""Chance-floor policies on the 300 unseen evaluation seeds.

Saved to `runs/<run-id>/floors.json` so the Success numbers can always be read
against the random baseline (the pilot showed random over the three expert
actions already succeeds ~48% of the time).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import minigrid  # noqa: F401

import bc_lib
import config as cfg_lib
import provenance

ROOT = Path(__file__).resolve().parents[1]


def run(policy, seeds, env_id):
    env = gym.make(env_id)
    succ, steps = [], []
    for seed in seeds:
        with contextlib.redirect_stdout(io.StringIO()):
            obs, _ = env.reset(seed=int(seed))
        done, k = False, 0
        while not done:
            action = policy(obs, k)
            obs, _r, term, trunc, _ = env.step(action)
            k += 1
            if term:
                succ.append(True)
                done = True
            elif trunc:
                succ.append(False)
                done = True
        steps.append(k)
    env.close()
    return {
        "success": float(np.mean(succ)),
        "mean_steps": float(np.mean(steps)),
        "n": len(succ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    cfg = cfg_lib.load_config(config_path)
    run_id = args.run_id or cfg["run"]["id"]
    out = Path(args.out) if args.out else ROOT / "runs" / run_id / "floors.json"

    # Pull the exact evaluation seeds from the frozen split.
    data_dir = cfg_lib.resolve_path(cfg["data"]["dir"])
    with open(data_dir / "splits.json") as fh:
        split = json.load(fh)
    seeds = split["test_seeds_s6n3"]
    env_id = cfg["eval"]["s6n3"]

    rng = np.random.default_rng(0)
    policies = {
        "always_forward": lambda o, k: 2,
        "always_left": lambda o, k: 0,
        "always_right": lambda o, k: 1,
        "random7": lambda o, k: int(rng.integers(0, 7)),
        "random3": lambda o, k: int(rng.integers(0, 3)),
    }
    results = {}
    for name, policy in policies.items():
        results[name] = run(policy, seeds, env_id)
        print(f"{name:16s} success={results[name]['success']:.3f} "
              f"mean_steps={results[name]['mean_steps']:.1f}", flush=True)

    report = {
        "created_utc": provenance.now_utc(),
        "command": provenance.command_line(),
        "git": provenance.git_info(ROOT),
        "env_id": env_id,
        "n_seeds": len(seeds),
        "seeds_sha256": bc_lib.seeds_sha256(seeds),
        "rng_seed": 0,
        "policies": results,
        "note": "random7/random3 use one shared np.random.default_rng(0) stream in this order.",
    }
    provenance.write_json(out, report)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

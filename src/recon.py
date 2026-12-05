"""Reconnaissance measurements saved as a record, not printed prose.

Produces `runs/<run-id>/recon.json` with:
  * environment facts (grid, max_steps, view size, action set),
  * mission/vocabulary/colour-shape counts over 2,000 resets per env,
  * target visibility at t=0 (2,000 S6N3 seeds),
  * reset determinism,
  * a 100-episode expert sample (success, length, speed).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import io
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import minigrid  # noqa: F401

import bc_lib
import config as cfg_lib
import provenance

ROOT = Path(__file__).resolve().parents[1]


def _reset(env, seed):
    with contextlib.redirect_stdout(io.StringIO()):
        return env.reset(seed=int(seed))


def env_facts(env_id):
    env = gym.make(env_id)
    obs, _ = _reset(env, 0)
    u = env.unwrapped
    facts = {
        "env_id": env_id,
        "width": int(u.width),
        "height": int(u.height),
        "max_steps": int(u.max_steps),
        "agent_view_size": int(u.agent_view_size),
        "image_shape": list(obs["image"].shape),
        "actions": list(bc_lib.ACTION_NAMES),
    }
    # Determinism: same seed -> same mission and same encoded grid.
    a_obs, _ = _reset(env, 7)
    a_grid = u.grid.encode().tolist()
    b_obs, _ = _reset(env, 7)
    b_grid = u.grid.encode().tolist()
    facts["deterministic_reset_seed7"] = bool(
        a_obs["mission"] == b_obs["mission"] and a_grid == b_grid
    )
    # Mission / vocabulary / combo counts.
    missions = collections.Counter()
    vocab = collections.Counter()
    combos = collections.Counter()
    articles = collections.Counter()
    for seed in range(2000):
        obs, _ = _reset(env, seed)
        m = obs["mission"]
        missions[m] += 1
        vocab.update(m.split())
        parts = m.split()
        if len(parts) == 5:
            articles[parts[2]] += 1
            combos[(parts[3], parts[4])] += 1
    facts["n_missions"] = len(missions)
    facts["missions"] = sorted(missions)
    facts["vocab"] = dict(sorted(vocab.items()))
    facts["vocab_size"] = len(vocab)
    facts["n_combos"] = len(combos)
    facts["combos"] = {f"{c}_{o}": n for (c, o), n in sorted(combos.items())}
    facts["article_counts"] = dict(articles)
    env.close()
    return facts


def target_visibility(env_id, n_seeds=2000):
    env = gym.make(env_id)
    visible = 0
    for seed in range(n_seeds):
        obs, _ = _reset(env, seed)
        u = env.unwrapped
        poss = {tuple(int(x) for x in p) for p in u.instrs.desc.obj_poss}
        if poss & bc_lib.visible_cells(env):
            visible += 1
    env.close()
    return {
        "env_id": env_id,
        "n_seeds": n_seeds,
        "visible": visible,
        "rate": visible / n_seeds,
    }


def expert_sample(env_id, n_episodes=100):
    env = gym.make(env_id)
    t0 = time.perf_counter()
    oks, lengths = [], []
    for seed in range(n_episodes):
        samples, ok = bc_lib.rollout_expert(env, seed)
        oks.append(ok)
        if ok:
            lengths.append(len(samples))
    elapsed = time.perf_counter() - t0
    env.close()
    return {
        "env_id": env_id,
        "n_episodes": n_episodes,
        "success_rate": float(np.mean(oks)) if oks else 0.0,
        "mean_steps_success": float(np.mean(lengths)) if lengths else None,
        "median_steps_success": float(np.median(lengths)) if lengths else None,
        "seconds": round(elapsed, 3),
        "episodes_per_second": round(n_episodes / elapsed, 1),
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
    out = Path(args.out) if args.out else ROOT / "runs" / run_id / "recon.json"

    s6 = cfg["eval"]["s6n3"]
    s7 = cfg["eval"]["s7n4"]
    report = {
        "created_utc": provenance.now_utc(),
        "command": provenance.command_line(),
        "git": provenance.git_info(ROOT),
        "versions": provenance.versions(),
        "hardware": provenance.hardware(),
        "envs": {
            s6: env_facts(s6),
            s7: env_facts(s7),
        },
        "target_visible_at_t0": target_visibility(s6, n_seeds=2000),
        "expert_sample": {
            s6: expert_sample(s6, n_episodes=100),
            s7: expert_sample(s7, n_episodes=100),
        },
    }
    provenance.write_json(out, report)
    print(f"wrote {out}")
    print(f"{s6}: max_steps={report['envs'][s6]['max_steps']} "
          f"missions={report['envs'][s6]['n_missions']} "
          f"vocab={report['envs'][s6]['vocab_size']} "
          f"visible_at_t0={report['target_visible_at_t0']['rate']:.3f}")
    print(f"{s7}: max_steps={report['envs'][s7]['max_steps']} "
          f"missions={report['envs'][s7]['n_missions']} "
          f"vocab={report['envs'][s7]['vocab_size']}")


if __name__ == "__main__":
    main()

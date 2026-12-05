"""Generate the fixed demonstration set for the main study.

Budget (hard cap): 5,000 successful expert episodes, allocated once:

    4,700 episodes from seeds 0..4699  -> split by environment seed
        4,200 train  (84%)
          500 validation (10%)
      300 episodes on the 300 test seeds (1,000,000..1,000,299)
          -> test-expert action accuracy only; never trained on, never used
             for checkpoint selection

    total = 4,700 + 300 = 5,000 expert episodes.

The training/validation split is by environment seed and is frozen in
`splits.json`.  The 20% / 50% / 100% data-efficiency arms are nested prefixes
of a *random permutation* of the 4,200 training seeds (`train_order`), not of
the seed-sorted list; this removes the pilot's "first N seeds" confound.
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


def _resolve(path):
    return cfg_lib.resolve_path(path)


def _mission_tokens(episodes):
    return {w for ep in episodes for w in str(ep["mission"]).split()}


def _expert_stats(demos):
    acts = demos["acts"]
    counts = np.bincount(acts, minlength=len(bc_lib.ACTION_NAMES))
    steps = demos["ep_steps"]
    return {
        "episodes": int(len(demos["ep_seeds"])),
        "transitions": int(len(acts)),
        "steps_mean": round(float(np.mean(steps)), 3),
        "steps_median": float(np.median(steps)),
        "steps_min": int(np.min(steps)),
        "steps_max": int(np.max(steps)),
        "action_counts": {
            name: int(counts[i]) for i, name in enumerate(bc_lib.ACTION_NAMES)
        },
        "action_fractions": {
            name: round(float(counts[i] / len(acts)), 4)
            for i, name in enumerate(bc_lib.ACTION_NAMES)
        },
    }


def _s7_test_missions(env_id, seeds):
    env = gym.make(env_id)
    missions = []
    for seed in seeds:
        with contextlib.redirect_stdout(io.StringIO()):
            obs, _ = env.reset(seed=int(seed))
        missions.append(obs["mission"])
    env.close()
    return missions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing data directory")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    cfg = cfg_lib.load_config(config_path)
    dcfg = cfg["data"]
    if args.out_dir:
        dcfg["dir"] = args.out_dir

    out_dir = _resolve(dcfg["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("demos_s6n3_pool4700.npz", "test_expert_s6n3_300.npz",
                 "splits.json", "data_manifest.json"):
        if (out_dir / name).exists() and not args.force:
            raise SystemExit(
                f"{out_dir / name} exists; pass --force to overwrite "
                f"(this regenerates the frozen dataset)"
            )

    n_train = int(dcfg["train_episodes"])
    n_val = int(dcfg["val_episodes"])
    n_test = int(dcfg["test_expert_episodes"])
    n_pool = n_train + n_val
    budget_total = int(dcfg["budget_total"])
    if n_pool + n_test != budget_total:
        raise SystemExit(
            f"budget mismatch: {n_pool} pool + {n_test} test = "
            f"{n_pool + n_test}, expected {budget_total}"
        )

    env_id = dcfg["env_id"]
    pool_seeds = list(range(n_pool))
    test_start = int(dcfg["test_seed_start"])
    test_seeds = list(range(test_start, test_start + int(cfg["eval"]["n_seeds"])))

    print(f"[gen] {env_id}: {n_pool} pool episodes (seeds 0..{n_pool - 1})", flush=True)
    pool_samples, pool_episodes = bc_lib.generate_demos(env_id, pool_seeds, log_every=1000)
    if len(pool_episodes) != n_pool:
        raise SystemExit(
            f"expected {n_pool} successful pool episodes, got {len(pool_episodes)}"
        )

    print(f"[gen] test-expert: {n_test} episodes on seeds {test_seeds[0]}..{test_seeds[-1]}",
          flush=True)
    test_samples, test_episodes = bc_lib.generate_demos(env_id, test_seeds, log_every=0)
    if len(test_episodes) != n_test:
        raise SystemExit(
            f"expected {n_test} successful test-expert episodes, got {len(test_episodes)}"
        )

    # Split the pool by environment seed (the unit that defines the task).
    rng_split = np.random.default_rng(int(dcfg["split_seed"]))
    perm = rng_split.permutation(len(pool_episodes))
    val_idx = np.sort(perm[:n_val])
    train_idx = np.sort(perm[n_val:])
    train_seeds_sorted = sorted(int(pool_episodes[i]["seed"]) for i in train_idx)
    val_seeds = sorted(int(pool_episodes[i]["seed"]) for i in val_idx)
    # Random (but nested) order for 20% / 50% / 100% subsets.
    rng_subset = np.random.default_rng(int(dcfg["subset_seed"]))
    train_order = [int(x) for x in rng_subset.permutation(train_seeds_sorted)]
    if len(train_seeds_sorted) != n_train or len(val_seeds) != n_val:
        raise SystemExit("split size mismatch")

    demos_path = out_dir / "demos_s6n3_pool4700.npz"
    test_path = out_dir / "test_expert_s6n3_300.npz"
    bc_lib.save_demos(demos_path, pool_samples, pool_episodes, env_id)
    bc_lib.save_demos(test_path, test_samples, test_episodes, env_id)

    demos = bc_lib.load_demos(demos_path)
    test_demos = bc_lib.load_demos(test_path)

    # Vocabulary from the training split only.
    train_rows = bc_lib.episode_index_range(demos, train_seeds_sorted)
    vocab = bc_lib.build_vocab(demos["missions"][train_rows])
    vocab_words = sorted(vocab, key=vocab.get)

    # OOV check on the test-expert missions and on the S7N4 test missions.
    test_tokens = _mission_tokens(test_episodes)
    s7_missions = _s7_test_missions(cfg["eval"]["s7n4"], test_seeds)
    s7_tokens = {w for m in s7_missions for w in str(m).split()}
    oov = {
        "test_expert": sorted(test_tokens - set(vocab)),
        "s7n4_test": sorted(s7_tokens - set(vocab)),
    }

    split = {
        "env_id": env_id,
        "n_pool_episodes": len(pool_episodes),
        "n_pool_transitions": int(len(pool_samples)),
        "train_seeds": train_seeds_sorted,
        "val_seeds": val_seeds,
        "train_order": train_order,
        "subset_seed": int(dcfg["subset_seed"]),
        "split_seed": int(dcfg["split_seed"]),
        "test_seeds_s6n3": test_seeds,
        "test_seeds_s7n4": list(test_seeds),
        "budget": {
            "expert_episodes_total": budget_total,
            "train": n_train,
            "validation": n_val,
            "test_expert": n_test,
            "test_closed_loop": int(cfg["eval"]["n_seeds"]),
            "holdout": "subset of the training split; no extra expert episodes",
            "note": (
                "4,700 pool episodes are split by environment seed into 4,200 "
                "train + 500 validation; the 300 test-expert episodes are "
                "generated on the 300 closed-loop test seeds and are used only "
                "for off-policy action accuracy (never training or selection)."
            ),
        },
    }
    provenance.write_json(out_dir / "splits.json", split)

    # Vocabulary/word counts over the whole pool.
    manifest = {
        "created_utc": provenance.now_utc(),
        "command": provenance.command_line(),
        "cwd": str(Path.cwd()),
        "git": provenance.git_info(root),
        "versions": provenance.versions(),
        "hardware": provenance.hardware(),
        "config": {
            "env_id": env_id,
            "n_train": n_train,
            "n_val": n_val,
            "n_test_expert": n_test,
            "budget_total": budget_total,
            "split_seed": int(dcfg["split_seed"]),
            "subset_seed": int(dcfg["subset_seed"]),
            "test_seed_start": test_start,
        },
        "budget": split["budget"],
        "files": {
            "demos_pool": {**provenance.file_record(demos_path),
                           "episodes": len(pool_episodes),
                           "transitions": len(pool_samples)},
            "test_expert": {**provenance.file_record(test_path),
                            "episodes": len(test_episodes),
                            "transitions": len(test_samples)},
            "splits": provenance.file_record(out_dir / "splits.json"),
        },
        "splits": {
            "train": len(train_seeds_sorted),
            "val": len(val_seeds),
            "test_s6n3": len(test_seeds),
            "test_s7n4": len(test_seeds),
            "train_seed_range": [min(train_seeds_sorted), max(train_seeds_sorted)],
            "val_seed_range": [min(val_seeds), max(val_seeds)],
            "test_seed_range": [test_seeds[0], test_seeds[-1]],
            "train_order_sha256": bc_lib.seeds_sha256(train_order),
        },
        "expert": {
            "pool": _expert_stats(demos),
            "test_expert": _expert_stats(test_demos),
        },
        "vocab": {"size": len(vocab), "words": vocab_words},
        "oov": oov,
    }
    provenance.write_json(out_dir / "data_manifest.json", manifest)

    print(json.dumps({
        "out_dir": str(out_dir),
        "train": len(train_seeds_sorted),
        "val": len(val_seeds),
        "test_expert": len(test_episodes),
        "pool_transitions": len(pool_samples),
        "test_expert_transitions": len(test_samples),
        "total_expert_episodes": len(pool_episodes) + len(test_episodes),
        "vocab": len(vocab),
        "oov": oov,
    }, indent=2))


if __name__ == "__main__":
    main()

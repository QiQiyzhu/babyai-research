"""Run the behaviour-cloning experiment matrix with complete provenance.

One invocation can run:

  * the main matrix: variants x fractions x model seeds, and
  * optionally the compositional hold-out ablation (`--with-holdout`).

Every arm writes one line to `runs/<run-id>/raw.jsonl` and one closed-loop
trajectory file to `runs/<run-id>/trajs/`.  `runs/<run-id>/manifest.json` is
written before the first arm and records the commit, environment, hardware,
data hashes, evaluation seed hashes and the exact command.

Fixed protocol (see docs/PROTOCOL.md):
  data   5,000 expert episodes total = 4,200 train + 500 val + 300 test-expert
  model  CNN + mean 32-d word embeddings + one-hot direction -> 128 -> 7
  train  Adam, lr 2e-3, batch 64, <=30 epochs, early stopping on val accuracy
  eval   300 unseen S6N3 seeds + 300 unseen S7N4 seeds per model, greedy
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import bc_lib
import config as cfg_lib
import provenance

ROOT = Path(__file__).resolve().parents[1]


def resolve_device(name, requested=None):
    if name in (None, "auto"):
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        print(f"[device] requested {requested or 'cuda'} but CUDA is unavailable; using cpu",
              flush=True)
        return "cpu"
    return name


def tag_for(variant, frac, seed, holdout):
    tag = f"{variant}_f{frac:g}_s{seed}"
    return tag + ("_holdout" if holdout else "")


def load_data(data_dir):
    demos_path = data_dir / "demos_s6n3_pool4700.npz"
    test_path = data_dir / "test_expert_s6n3_300.npz"
    splits_path = data_dir / "splits.json"
    manifest_path = data_dir / "data_manifest.json"
    for path in (demos_path, test_path, splits_path, manifest_path):
        if not path.exists():
            raise SystemExit(f"missing data file: {path}")
    demos = bc_lib.load_demos(demos_path)
    test_expert = bc_lib.load_demos(test_path)
    with open(splits_path) as fh:
        split = json.load(fh)
    return demos, test_expert, split, {
        "demos": demos_path, "test_expert": test_path,
        "splits": splits_path, "data_manifest": manifest_path,
    }


def check_budget(split):
    b = split["budget"]
    total = int(b["train"]) + int(b["validation"]) + int(b["test_expert"])
    expected = int(b["expert_episodes_total"])
    if total != expected:
        raise SystemExit(
            f"budget violation: train {b['train']} + val {b['validation']} + "
            f"test-expert {b['test_expert']} = {total}, cap {expected}"
        )
    return total


def arm_indices(demos, split, frac, holdout=()):
    """Nested random subsets of the training split, split by episode seed."""
    seeds = list(split["train_order"])
    if holdout:
        seed_to_mission = dict(zip(demos["ep_seeds"].tolist(),
                                   demos["ep_mission"].tolist()))
        seeds = [s for s in seeds
                 if bc_lib.parse_mission(seed_to_mission[s])[1:] not in holdout]
    k = max(1, int(round(frac * len(seeds))))
    seeds = seeds[:k]
    return bc_lib.episode_index_range(demos, seeds), seeds


def build_manifest(args, cfg, split, data_paths, demos, test_expert,
                   train_device, eval_device, s6_seeds, s7_seeds):
    data_records = {
        "dir": str(cfg_lib.resolve_path(cfg["data"]["dir"])),
        "demos": {**provenance.file_record(data_paths["demos"]),
                  "episodes": int(len(demos["ep_seeds"])),
                  "transitions": int(len(demos["acts"]))},
        "test_expert": {**provenance.file_record(data_paths["test_expert"]),
                        "episodes": int(len(test_expert["ep_seeds"])),
                        "transitions": int(len(test_expert["acts"]))},
        "splits": {**provenance.file_record(data_paths["splits"]),
                   "train": len(split["train_seeds"]),
                   "validation": len(split["val_seeds"]),
                   "test_expert": len(split["test_seeds_s6n3"])},
        "data_manifest": provenance.file_record(data_paths["data_manifest"]),
    }
    return {
        "run_id": args.run_id,
        "created_utc": provenance.now_utc(),
        "command": provenance.command_line(),
        "cwd": str(Path.cwd()),
        "git": provenance.git_info(ROOT),
        "versions": provenance.versions(),
        "hardware": provenance.hardware(),
        "devices": {
            "train_requested": args.device,
            "train": train_device,
            "eval_requested": args.eval_device,
            "eval": eval_device,
        },
        "src_sha256": provenance.sha256_tree(ROOT / "src"),
        "config_sha256": provenance.file_record(
            cfg_lib.resolve_path(cfg["_config_path"])
        )["sha256"] if cfg["_config_path"] else None,
        "args": vars(args),
        "config": cfg,
        "data": data_records,
        "budget": split["budget"],
        "evaluation": {
            "n_seeds_per_env": len(s6_seeds),
            "s6n3_seeds": s6_seeds,
            "s6n3_seeds_sha256": bc_lib.seeds_sha256(s6_seeds),
            "s7n4_seeds": s7_seeds,
            "s7n4_seeds_sha256": bc_lib.seeds_sha256(s7_seeds),
            "success_definition": "env terminated (not truncated, not predicted done)",
        },
        "invocations": [],
    }


def merge_manifest(path, manifest):
    if path.exists():
        with open(path) as fh:
            old = json.load(fh)
        # Preserve the original creation-time provenance, append this invocation.
        for key in ("created_utc", "git", "versions", "hardware", "data",
                    "budget", "evaluation", "src_sha256", "config_sha256"):
            if key in old:
                manifest[key] = old[key]
        manifest["invocations"] = old.get("invocations", [])
    return manifest


def run_arm(demos, split, vocab, test_td, variant, frac, seed, holdout,
            run_dir, train_device, eval_device, s6_env, s7_env, args,
            manifest_sha, train_secs_only=False):
    t0 = time.perf_counter()
    train_rows, used_seeds = arm_indices(demos, split, frac, holdout)
    val_seeds = list(split["val_seeds"])
    val_filtered = False
    if holdout:
        seed_to_mission = dict(zip(demos["ep_seeds"].tolist(),
                                   demos["ep_mission"].tolist()))
        val_seeds = [s for s in val_seeds
                     if bc_lib.parse_mission(seed_to_mission[s])[1:] not in holdout]
        val_filtered = True
    val_rows = bc_lib.episode_index_range(demos, val_seeds)

    train_td = bc_lib.TensorData(demos, vocab, train_rows)
    val_td = bc_lib.TensorData(demos, vocab, val_rows)
    train_idx = np.arange(train_td.n)
    val_idx = np.arange(val_td.n)

    cfg = bc_lib.TrainConfig(
        variant=variant, seed=seed, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, patience=args.patience,
        weight_decay=args.weight_decay, optimizer="adam",
        emb=args.emb, vis=args.vis, hidden=args.hidden,
    )
    model, info = bc_lib.train_model(
        cfg, train_td, val_td, train_idx, val_idx,
        n_words=len(vocab) + 1, device=train_device,
    )

    train_acc = bc_lib.accuracy(model, train_td, train_idx)
    test_expert_acc = bc_lib.accuracy(
        model, test_td, np.arange(test_td.n),
    ) if train_device == eval_device else None

    if eval_device != train_device:
        model.to(eval_device)
        test_expert_acc = bc_lib.accuracy(model, test_td, np.arange(test_td.n))
    t_eval = time.perf_counter()
    s6 = bc_lib.evaluate_closed_loop(model, s6_env, split["test_seeds_s6n3"], vocab)
    s7 = bc_lib.evaluate_closed_loop(model, s7_env, split["test_seeds_s7n4"], vocab)
    eval_seconds = time.perf_counter() - t_eval

    tag = tag_for(variant, frac, seed, holdout)
    record = {
        "run_id": args.run_id,
        "tag": tag,
        "variant": variant,
        "frac": frac,
        "model_seed": seed,
        "holdout": sorted(f"{c}_{o}" for c, o in holdout),
        "train_device": train_device,
        "eval_device": eval_device,
        "torch_version": torch.__version__,
        "git_commit": provenance.git_info(ROOT)["commit"],
        "data_sha256": manifest_sha["demos"],
        "splits_sha256": manifest_sha["splits"],
        "n_train_episodes": len(used_seeds),
        "n_train_transitions": int(train_td.n),
        "n_val_episodes": len(val_seeds),
        "n_val_transitions": int(val_td.n),
        "val_filtered_for_holdout": val_filtered,
        "n_test_expert_episodes": int(len(split["test_seeds_s6n3"])),
        "n_test_expert_transitions": int(test_td.n),
        "n_params": bc_lib.n_params(model),
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs_cap": args.epochs,
        "patience": args.patience,
        "weight_decay": args.weight_decay,
        "optimizer": "adam",
        "best_epoch": info["best_epoch"],
        "best_val_acc": info["best_val_acc"],
        "train_acc": train_acc,
        "test_expert_acc": test_expert_acc,
        "train_seconds": info["seconds"],
        "eval_seconds": eval_seconds,
        "wall_seconds": time.perf_counter() - t0,
        "history": info["history"],
        "s6n3": bc_lib.summarize(s6),
        "s7n4": bc_lib.summarize(s7),
        "n_s6n3_timeouts": int(sum(r["timed_out"] for r in s6)),
        "n_s7n4_timeouts": int(sum(r["timed_out"] for r in s7)),
        "s6n3_seeds_sha256": bc_lib.seeds_sha256(split["test_seeds_s6n3"]),
        "s7n4_seeds_sha256": bc_lib.seeds_sha256(split["test_seeds_s7n4"]),
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "trajs").mkdir(exist_ok=True)
    with open(run_dir / "trajs" / f"{tag}_traj.json", "w") as fh:
        json.dump({
            "meta": {
                "tag": tag, "variant": variant, "frac": frac,
                "model_seed": seed, "holdout": record["holdout"],
                "train_device": train_device, "eval_device": eval_device,
                "data_sha256": record["data_sha256"],
                "splits_sha256": record["splits_sha256"],
            },
            "s6n3": s6, "s7n4": s7,
        }, fh)
    with open(run_dir / "raw.jsonl", "a") as fh:
        fh.write(json.dumps(record) + "\n")
    print(
        f"{tag:26s} eps={record['n_train_episodes']:>5d} "
        f"tr={record['n_train_transitions']:>6d} ep={record['best_epoch']:>2d} "
        f"val={record['best_val_acc']:.3f} expacc={record['test_expert_acc']:.3f} "
        f"s6={record['s6n3']['success']:.3f} s7={record['s7n4']['success']:.3f} "
        f"to={record['n_s6n3_timeouts']:>3d} ({record['wall_seconds']:.1f}s)",
        flush=True,
    )
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--fractions", nargs="+", type=float, default=None)
    ap.add_argument("--model-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--emb", type=int, default=None)
    ap.add_argument("--vis", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--device", default=None,
                    help="training device: auto|cpu|cuda (default from config)")
    ap.add_argument("--eval-device", default=None,
                    help="evaluation device: auto|cpu|cuda (default from config)")
    ap.add_argument("--with-holdout", action="store_true",
                    help="also run the 6 compositional hold-out arms")
    ap.add_argument("--holdout-combos", nargs="*", default=None,
                    help="e.g. red_key green_box yellow_ball")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip arms already present in raw.jsonl")
    args = ap.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    cfg = cfg_lib.load_config(config_path)
    run_cfg = cfg["run"]
    data_dir = cfg_lib.resolve_path(args.data_dir or cfg["data"]["dir"])
    out_root = cfg_lib.resolve_path(args.out_root or run_cfg["out_root"])

    # CLI overrides (only when provided).
    for name, value in (("run_id", args.run_id),):
        if value is not None:
            setattr(args, name, value)
    if args.run_id is None:
        args.run_id = run_cfg["id"]
    if args.variants is None:
        args.variants = list(cfg["train"]["variants"])
    if args.fractions is None:
        args.fractions = list(cfg["train"]["fractions"])
    if args.model_seeds is None:
        args.model_seeds = list(cfg["train"]["seeds"])
    if args.epochs is None:
        args.epochs = int(cfg["train"]["epochs"])
    if args.lr is None:
        args.lr = float(cfg["train"]["lr"])
    if args.batch_size is None:
        args.batch_size = int(cfg["train"]["batch_size"])
    if args.patience is None:
        args.patience = int(cfg["train"]["patience"])
    if args.weight_decay is None:
        args.weight_decay = float(cfg["train"]["weight_decay"])
    if args.emb is None:
        args.emb = int(cfg["model"]["emb"])
    if args.vis is None:
        args.vis = int(cfg["model"]["vis"])
    if args.hidden is None:
        args.hidden = int(cfg["model"]["hidden"])
    if args.device is None:
        args.device = run_cfg["train_device"]
    if args.eval_device is None:
        args.eval_device = run_cfg["eval_device"]
    if args.holdout_combos is None:
        args.holdout_combos = list(cfg["holdout"]["combos"])

    train_device = resolve_device(args.device)
    eval_device = resolve_device(args.eval_device)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    demos, test_expert, split, data_paths = load_data(data_dir)
    cfg["data"]["dir"] = str(data_dir)
    budget_total = check_budget(split)
    if budget_total != 5000:
        raise SystemExit(f"expected the 5,000-episode budget, got {budget_total}")

    s6_env = cfg["eval"]["s6n3"]
    s7_env = cfg["eval"]["s7n4"]
    s6_seeds = list(split["test_seeds_s6n3"])
    s7_seeds = list(split["test_seeds_s7n4"])

    # Vocabulary from the training split only.
    train_rows = bc_lib.episode_index_range(demos, split["train_seeds"])
    vocab = bc_lib.build_vocab(demos["missions"][train_rows])
    test_tokens = {w for m in test_expert["missions"] for w in str(m).split()}
    if test_tokens - set(vocab):
        raise SystemExit(f"OOV tokens in test-expert missions: {test_tokens - set(vocab)}")
    test_td = bc_lib.TensorData(test_expert, vocab,
                                np.arange(len(test_expert["acts"])))

    run_dir = out_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    manifest = build_manifest(args, cfg, split, data_paths, demos, test_expert,
                              train_device, eval_device, s6_seeds, s7_seeds)
    manifest = merge_manifest(manifest_path, manifest)
    invocation = {
        "command": provenance.command_line(),
        "started_utc": provenance.now_utc(),
        "train_device": train_device,
        "eval_device": eval_device,
        "variants": args.variants,
        "fractions": args.fractions,
        "model_seeds": args.model_seeds,
        "with_holdout": bool(args.with_holdout),
    }
    manifest["invocations"].append(invocation)
    provenance.write_json(manifest_path, manifest)

    hash_index = {
        "demos": provenance.sha256_file(data_paths["demos"]),
        "splits": provenance.sha256_file(data_paths["splits"]),
    }

    # Build the arm list.
    arms = []
    for variant in args.variants:
        for frac in args.fractions:
            for seed in args.model_seeds:
                arms.append((variant, frac, seed, ()))
    if args.with_holdout:
        holdout = tuple(sorted(tuple(s.split("_")) for s in args.holdout_combos))
        for variant in args.variants:
            for seed in args.model_seeds:
                arms.append((variant, 1.0, seed, holdout))

    done = set()
    if args.skip_existing and (run_dir / "raw.jsonl").exists():
        with open(run_dir / "raw.jsonl") as fh:
            for line in fh:
                if line.strip():
                    done.add(json.loads(line)["tag"])
        print(f"[run] skipping {len(done)} existing arms", flush=True)

    print(f"[run] id={args.run_id} dir={run_dir} arms={len(arms)} "
          f"train={train_device} eval={eval_device} "
          f"data={data_dir} budget={budget_total}", flush=True)
    print(f"[run] train={len(split['train_seeds'])} val={len(split['val_seeds'])} "
          f"test_expert={len(split['test_seeds_s6n3'])} vocab={len(vocab)}", flush=True)

    t0 = time.perf_counter()
    records = []
    try:
        for variant, frac, seed, holdout in arms:
            tag = tag_for(variant, frac, seed, holdout)
            if tag in done:
                continue
            rec = run_arm(demos, split, vocab, test_td, variant, frac, seed,
                          holdout, run_dir, train_device, eval_device,
                          s6_env, s7_env, args, hash_index)
            records.append(rec)
    finally:
        invocation["finished_utc"] = provenance.now_utc()
        invocation["arms_completed"] = len(records)
        invocation["wall_seconds"] = round(time.perf_counter() - t0, 1)
        provenance.write_json(manifest_path, manifest)
        provenance.write_json(run_dir / "run_complete.json", {
            "run_id": args.run_id,
            "finished_utc": provenance.now_utc(),
            "n_records_this_invocation": len(records),
            "arms": [r["tag"] for r in records],
            "wall_seconds": round(time.perf_counter() - t0, 1),
            "devices": {"train": train_device, "eval": eval_device},
        })
    print(f"[run] finished {len(records)} arms in "
          f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

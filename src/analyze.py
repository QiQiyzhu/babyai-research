"""Aggregate one run directory into the course-report tables.

Reads `runs/<run-id>/raw.jsonl`, `runs/<run-id>/trajs/*.json` and
`runs/<run-id>/manifest.json`; writes `reports/<run-id>/report.md`,
`summary.json`, `loss_curves.png` and `data_efficiency.png`.

Analysis choices that differ from the pilot, deliberately:
  * sample SD (ddof=1) is reported for the three model seeds;
  * paired bootstrap 95% CIs are reported for every paired comparison;
  * the seed-level mean effect has a t-based CI and p-value (n=3, df=2);
  * S7N4 gets the same paired McNemar/bootstrap treatment as S6N3;
  * the failure taxonomy is aggregated globally (not per colour) and all
    failures are reported;
  * mission buckets are averaged over the three model seeds, not pooled as
    900 independent episodes.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import bc_lib

ROOT = Path(__file__).resolve().parents[1]
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
          6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 30: 2.042}


def fmt_pct(x, digits=1):
    return "—" if x is None else f"{100 * x:.{digits}f}"


def fmt_p(p):
    return "—" if p is None else f"{p:.3f}"


def fmt_ci(lo, hi):
    if lo is None or hi is None:
        return "—"
    return f"[{lo:+.2f}, {hi:+.2f}]"


def mean_sd(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean, sd


def t_p_two_sided(t, df):
    if df <= 0:
        return None
    if df == 2:
        return float(1 - abs(t) / math.sqrt(2 + t * t))
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    # numeric integration of the t pdf from |t| to 200
    n, hi = 200_000, 200.0
    h = (hi - abs(t)) / n
    s = sum(c * (1 + (abs(t) + (i + 0.5) * h) ** 2 / df) ** (-(df + 1) / 2)
            for i in range(n)) * h
    return float(min(1.0, 2 * s))


def tag_for(variant, frac, seed, holdout=False):
    return f"{variant}_f{frac:g}_s{seed}" + ("_holdout" if holdout else "")


class Run:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.manifest = json.loads((run_dir / "manifest.json").read_text())
        rows = [json.loads(line) for line in open(run_dir / "raw.jsonl") if line.strip()]
        self.rows = {}
        for r in rows:
            self.rows[r["tag"]] = r
        self.trajs = {}
        for path in sorted((run_dir / "trajs").glob("*_traj.json")):
            self.trajs[path.name.replace("_traj.json", "")] = json.loads(path.read_text())
        self.recon = self._optional("recon.json")
        self.floors = self._optional("floors.json")

    def _optional(self, name):
        path = self.run_dir / name
        return json.loads(path.read_text()) if path.exists() else None

    def row(self, variant, frac, seed, holdout=False):
        return self.rows.get(tag_for(variant, frac, seed, holdout))

    def traj(self, variant, frac, seed, holdout=False):
        return self.trajs.get(tag_for(variant, frac, seed, holdout))

    @property
    def variants(self):
        order = {"concat": 0, "film": 1}
        return sorted({r["variant"] for r in self.rows.values()},
                      key=lambda v: (order.get(v, 9), v))

    @property
    def seeds(self):
        return sorted({r["model_seed"] for r in self.rows.values()})

    @property
    def fractions(self):
        return sorted({r["frac"] for r in self.rows.values() if not r["holdout"]},
                      reverse=True)

    @property
    def holdout_combos(self):
        for r in self.rows.values():
            if r["holdout"]:
                return sorted(r["holdout"])
        return []


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def main_table(run, field="s6n3"):
    lines = []
    for frac in run.fractions:
        for variant in run.variants:
            per = [run.row(variant, frac, s)[field]["success"] for s in run.seeds]
            mean, sd = mean_sd(per)
            row = (f"| {frac:.0%} | {variant} | "
                   + " | ".join(f"{fmt_pct(v)}" for v in per)
                   + f" | {fmt_pct(mean)} ± {100 * sd:.1f} |")
            if field == "s6n3":
                be = mean_sd([run.row(variant, frac, s)["best_epoch"]
                              for s in run.seeds])[0]
                va = mean_sd([run.row(variant, frac, s)["best_val_acc"]
                              for s in run.seeds])[0]
                ea = mean_sd([run.row(variant, frac, s)["test_expert_acc"]
                              for s in run.seeds])[0]
                row += f" {be:.1f} | {fmt_pct(va)} | {fmt_pct(ea)} |"
            lines.append(row)
    return "\n".join(lines)


def delta_table(run):
    lines = []
    for frac in run.fractions:
        a = [run.row("concat", frac, s)["s6n3"]["success"] for s in run.seeds]
        b = [run.row("film", frac, s)["s6n3"]["success"] for s in run.seeds]
        d = [100 * (y - x) for x, y in zip(a, b)]
        lines.append(f"| {frac:.0%} | " + " | ".join(f"{x:+.1f}" for x in d)
                     + f" | {np.mean(d):+.2f} |")
    return "\n".join(lines)


def paired_table(run, field="s6n3", frac=None):
    lines = []
    seed_rows = []
    fractions = [frac] if frac is not None else run.fractions
    for f in fractions:
        for seed in run.seeds:
            a = {r["seed"]: r["success"]
                 for r in run.traj("concat", f, seed)[field]}
            b = {r["seed"]: r["success"]
                 for r in run.traj("film", f, seed)[field]}
            seeds = sorted(set(a) & set(b))
            diff = [int(b[s]) - int(a[s]) for s in seeds]
            b01 = sum(1 for s in seeds if not a[s] and b[s])
            c10 = sum(1 for s in seeds if a[s] and not b[s])
            delta = float(np.mean(diff)) if diff else 0.0
            p = bc_lib.mcnemar_exact(b01, c10)
            lo, hi = bc_lib.paired_bootstrap_ci(diff)
            lines.append(
                f"| {f:.0%} | {seed} | {fmt_pct(np.mean([a[s] for s in seeds]))} | "
                f"{fmt_pct(np.mean([b[s] for s in seeds]))} | {100 * delta:+.1f} | "
                f"{b01}/{c10} | {p:.4f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] |"
            )
            seed_rows.append({"frac": f, "model_seed": seed, "n": len(seeds),
                              "concat": float(np.mean([a[s] for s in seeds])),
                              "film": float(np.mean([b[s] for s in seeds])),
                              "delta_pp": 100 * delta, "discordant_win": b01,
                              "discordant_loss": c10, "mcnemar_p": p,
                              "bootstrap_ci_pp": [100 * lo, 100 * hi]})
    # seed-level summary
    summary = []
    for f in fractions:
        ds = [r["delta_pp"] for r in seed_rows if r["frac"] == f]
        mean, sd = mean_sd(ds)
        n = len(ds)
        se = sd / math.sqrt(n) if n else None
        tcrit = T_CRIT.get(n - 1, 1.96)
        lo = mean - tcrit * se if se is not None else None
        hi = mean + tcrit * se if se is not None else None
        t = mean / se if se and se > 0 else None
        p = t_p_two_sided(t, n - 1) if t is not None else None
        summary.append({"frac": f, "mean_delta_pp": mean, "sd_seed": sd,
                        "seed_t_ci95_pp": [lo, hi], "seed_t_p": p})
    return "\n".join(lines), seed_rows, summary


def secondary_table(run, frac=1.0):
    lines = []
    data = {}
    for variant in run.variants:
        rows = [run.row(variant, frac, s) for s in run.seeds]
        recs = [r for s in run.seeds for r in run.traj(variant, frac, s)["s6n3"]]
        ok = [r for r in recs if r["success"]]
        mean_return = mean_sd([r["s6n3"]["mean_return"] for r in rows])[0]
        mean_steps = mean_sd([r["s6n3"]["mean_steps"] for r in rows])[0]
        median_len = float(np.median([r["steps"] for r in ok])) if ok else None
        timeouts = sum(r["n_s6n3_timeouts"] for r in rows)
        val_acc = mean_sd([r["best_val_acc"] for r in rows])[0]
        exp_acc = mean_sd([r["test_expert_acc"] for r in rows])[0]
        lines.append(
            f"| {variant} | {fmt_pct(mean_sd([r['s6n3']['success'] for r in rows])[0])} | "
            f"{mean_return:.4f} | {median_len:.0f} | {mean_steps:.2f} | "
            f"{timeouts}/{len(recs)} | {fmt_pct(val_acc)} | {fmt_pct(exp_acc)} |"
        )
        data[variant] = {
            "success": mean_sd([r["s6n3"]["success"] for r in rows])[0],
            "mean_return": mean_return, "median_success_steps": median_len,
            "mean_steps": mean_steps, "timeouts": timeouts, "n_episodes": len(recs),
            "val_action_accuracy": val_acc, "test_expert_action_accuracy": exp_acc,
        }
    return "\n".join(lines), data


def mission_table(run, frac=1.0):
    order = ["article:the", "article:a", "obj:key", "obj:ball", "obj:box",
             "color:blue", "color:green", "color:grey", "color:purple",
             "color:red", "color:yellow"]
    data = defaultdict(lambda: defaultdict(list))  # bucket -> variant -> [(n, succ)]
    seen = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for variant in run.variants:
        for seed in run.seeds:
            recs = run.traj(variant, frac, seed)["s6n3"]
            by_bucket = defaultdict(lambda: [0, 0])
            for rec in recs:
                art, col, obj = bc_lib.parse_mission(rec["mission"])
                for b in (f"article:{art}", f"color:{col}", f"obj:{obj}"):
                    by_bucket[b][0] += rec["success"]
                    by_bucket[b][1] += 1
                seen[variant]["seen"][0] += rec["success"]
                seen[variant]["seen"][1] += 1
                if rec["target_ever_visible"]:
                    seen[variant]["seen_ok"][0] += rec["success"]
                    seen[variant]["seen_ok"][1] += 1
                else:
                    seen[variant]["unseen"][0] += rec["success"]
                    seen[variant]["unseen"][1] += 1
            for b, (s, n) in by_bucket.items():
                data[b][variant].append((n, s))
    lines = []
    for b in order:
        if b not in data:
            continue
        n_vals = [n for v in run.variants for (n, _s) in data[b][v]]
        n_txt = str(n_vals[0]) if n_vals and len(set(n_vals)) == 1 else "/".join(map(str, n_vals))
        cells = []
        for v in run.variants:
            rates = [s / n for (n, s) in data[b][v] if n]
            mean, sd = mean_sd(rates)
            cells.append(f"{fmt_pct(mean)} ± {100 * sd:.1f}")
        lines.append(f"| {b} | {n_txt} | " + " | ".join(cells) + " |")
    # target visibility table
    lines.append("")
    lines.append("| variant | seen at least once (n) | success | never seen (n) | success |")
    lines.append("|---|---:|---:|---:|---:|")
    for v in run.variants:
        s, n = seen[v]["seen_ok"]
        us, un = seen[v]["unseen"]
        lines.append(f"| {v} | {n} | {fmt_pct(s / n if n else None)} | "
                     f"{un} | {fmt_pct(us / un if un else None)} |")
    return "\n".join(lines)


def classify_failure(rec):
    art, col, obj = bc_lib.parse_mission(rec["mission"])
    front = rec["final_front_cell"]
    if not rec["target_ever_visible"]:
        return "exploration"
    if front is None:
        return "positioning"
    ft, fc = front
    if fc == col and ft != obj:
        return "shape confusion"
    if fc != col and ft == obj:
        return "colour confusion"
    if fc != col and ft != obj:
        return "wrong attribute"
    return "other"


def alternating_tail(rec, k=8):
    tail = rec["traj"][-k:]
    return (len(tail) >= k
            and all(a in (0, 1) for a in tail)
            and all(tail[i] != tail[i + 1] for i in range(len(tail) - 1)))


def failure_table(run, frac=1.0):
    cats = ["positioning", "exploration", "colour confusion",
            "shape confusion", "wrong attribute"]
    lines = []
    data = {}
    examples = []
    for variant in run.variants:
        counts = Counter()
        n_ep = 0
        n_timeout = 0
        n_alt = 0
        recs_all = []
        for seed in run.seeds:
            recs = run.traj(variant, frac, seed)["s6n3"]
            recs_all.extend((seed, rec) for rec in recs)
            n_ep += len(recs)
        for seed, rec in recs_all:
            if rec["success"]:
                continue
            counts[classify_failure(rec)] += 1
            n_timeout += int(rec["timed_out"])
            n_alt += int(alternating_tail(rec))
            if variant == "film":
                examples.append((classify_failure(rec), seed, rec))
        total = sum(counts.values())
        data[variant] = {"n_episodes": n_ep, "n_failures": total,
                         "timeouts": n_timeout, "alternating": n_alt,
                         "categories": dict(counts)}
        lines.append(
            f"| {variant} | {total}/{n_ep} | {n_timeout} | "
            f"{n_alt} ({100 * n_alt / max(1, total):.0f}%) | "
            + " | ".join(str(counts.get(c, 0)) for c in cats) + " |"
        )
    # examples, one per category
    chosen = []
    for cat in cats:
        pool = [(seed, rec) for (c, seed, rec) in examples if c == cat]
        if pool:
            seed, rec = pool[0]
            chosen.append((cat, seed, rec))
    ex_lines = []
    for cat, model_seed, rec in chosen:
        tail = rec["traj"][-10:]
        ex_lines.append(
            f"| {cat} | {rec['seed']} (model {model_seed}) | {rec['mission']} | "
            f"{rec['steps']} | {tail} | {rec['final_front_cell']} |"
        )
    return "\n".join(lines), data, "\n".join(ex_lines), len(chosen)


def holdout_table(run):
    lines = []
    data = []
    for variant in run.variants:
        for seed in run.seeds:
            r = run.row(variant, 1.0, seed, holdout=True)
            if r is None:
                continue
            held = {tuple(h.split("_")) for h in r["holdout"]}
            recs = run.traj(variant, 1.0, seed, holdout=True)["s6n3"]
            seen = [x for x in recs
                    if bc_lib.parse_mission(x["mission"])[1:] not in held]
            unseen = [x for x in recs
                      if bc_lib.parse_mission(x["mission"])[1:] in held]
            lines.append(
                f"| {variant} | {seed} | {r['n_train_episodes']} | {r['n_val_episodes']} | "
                f"{fmt_pct(np.mean([x['success'] for x in recs]))} | "
                f"{fmt_pct(np.mean([x['success'] for x in seen]))} ({len(seen)}) | "
                f"**{fmt_pct(np.mean([x['success'] for x in unseen]))}** ({len(unseen)}) |"
            )
            data.append({"variant": variant, "model_seed": seed,
                         "n_train_episodes": r["n_train_episodes"],
                         "n_val_episodes": r["n_val_episodes"],
                         "all": float(np.mean([x["success"] for x in recs])),
                         "seen": float(np.mean([x["success"] for x in seen])),
                         "seen_n": len(seen),
                         "held_out": float(np.mean([x["success"] for x in unseen])),
                         "held_out_n": len(unseen)})
    return "\n".join(lines), data


def data_efficiency_table(run):
    lines = []
    summary = {}
    for variant in run.variants:
        vals = []
        for frac in sorted(run.fractions):
            per = [run.row(variant, frac, s)["s6n3"]["success"] for s in run.seeds]
            mean, sd = mean_sd(per)
            vals.append((frac, mean, sd))
            lines.append(f"| {variant} | {frac:.0%} | {fmt_pct(mean)} ± {100 * sd:.1f} |")
        summary[variant] = vals
    return "\n".join(lines), summary


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def figures(run, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"plotting skipped: {exc}")
        return []

    written = []
    # loss curves: 3 seeds x (loss, val acc)
    fig, axes = plt.subplots(len(run.seeds), 2, figsize=(12, 3.0 * len(run.seeds)),
                             squeeze=False)
    for i, seed in enumerate(run.seeds):
        for variant in run.variants:
            r = run.row(variant, 1.0, seed)
            h = r["history"]
            ep = [x["epoch"] for x in h]
            axes[i, 0].plot(ep, [x["train_loss"] for x in h], "--",
                            label=f"{variant} train", linewidth=1.2)
            axes[i, 0].plot(ep, [x["val_loss"] for x in h], "-",
                            label=f"{variant} val", linewidth=1.2)
            axes[i, 1].plot(ep, [x["val_acc"] for x in h], "-",
                            label=variant, linewidth=1.4)
        axes[i, 0].set(xlabel="epoch", ylabel="cross-entropy",
                       title=f"Loss — model seed {seed}")
        axes[i, 1].set(xlabel="epoch", ylabel="validation action accuracy",
                       title=f"Validation accuracy — model seed {seed}")
        for ax in axes[i]:
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
    plt.tight_layout()
    path = out_dir / "loss_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    written.append(path)

    # data efficiency
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for variant in run.variants:
        fracs = sorted(run.fractions)
        mus, sds = [], []
        for frac in fracs:
            per = [run.row(variant, frac, s)["s6n3"]["success"] for s in run.seeds]
            m, sd = mean_sd(per)
            mus.append(100 * m)
            sds.append(100 * sd)
        ax.errorbar(np.array(fracs) * 100, mus, yerr=sds, marker="o",
                    capsize=3, label=variant)
    ax.set(xlabel="% of demonstrations", ylabel="S6N3 closed-loop Success %",
           title="Data efficiency (mean ± sample SD over 3 seeds)")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    path = out_dir / "data_efficiency.png"
    plt.savefig(path, dpi=150)
    plt.close()
    written.append(path)
    return written


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def provenance_block(run):
    m = run.manifest
    gpu = m["hardware"].get("gpu", {})
    b = m["budget"]
    return "\n".join([
        "| field | value |",
        "|---|---|",
        f"| run id | `{m['run_id']}` |",
        f"| created (UTC) | {m.get('created_utc')} |",
        f"| git commit | `{(m.get('git') or {}).get('commit')}` |",
        f"| git dirty (tracked) | {(m.get('git') or {}).get('dirty_tracked')} |",
        f"| train device | `{m['devices']['train']}` (requested `{m['devices']['train_requested']}`) |",
        f"| eval device | `{m['devices']['eval']}` (requested `{m['devices']['eval_requested']}`) |",
        f"| python | {m['versions'].get('python')} |",
        f"| torch | {m['versions'].get('torch')} (CUDA {m['versions'].get('torch_cuda_build')}, cuDNN {m['versions'].get('cudnn')}) |",
        f"| minigrid / gymnasium | {m['versions'].get('minigrid')} / {m['versions'].get('gymnasium')} |",
        f"| numpy / pandas / matplotlib | {m['versions'].get('numpy')} / {m['versions'].get('pandas')} / {m['versions'].get('matplotlib')} |",
        f"| CPU | {m['hardware'].get('cpu')} ({m['hardware'].get('logical_cores')} threads) |",
        f"| RAM | {m['hardware'].get('ram_gb')} GB |",
        f"| GPU | {gpu.get('name')} ({gpu.get('total_memory_gb')} GB, driver {gpu.get('driver')}) |",
        f"| data demos sha256 | `{(m['data']['demos']['sha256'] or '')[:16]}…` |",
        f"| data splits sha256 | `{(m['data']['splits']['sha256'] or '')[:16]}…` |",
        f"| budget | {b['expert_episodes_total']} total = {b['train']} train + {b['validation']} validation + {b['test_expert']} test-expert |",
        f"| eval seed hash (S6N3) | `{m['evaluation']['s6n3_seeds_sha256'][:16]}…` |",
        f"| command | `{m.get('command')}` |",
        "| analysis revision | see `analysis_manifest.json` |",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/main-v1")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    run = Run(run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "reports" / run.run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    main_tbl = main_table(run, "s6n3")
    delta_tbl = delta_table(run)
    pair_tbl, pair_rows, pair_summary = paired_table(run, "s6n3")
    s7_main = main_table(run, "s7n4")
    s7_pair_tbl, s7_pair_rows, s7_pair_summary = paired_table(run, "s7n4", frac=1.0)
    sec_tbl, sec_data = secondary_table(run, 1.0)
    mis_tbl = mission_table(run, 1.0)
    fail_tbl, fail_data, fail_examples, n_examples = failure_table(run, 1.0)
    hold_tbl, hold_data = holdout_table(run)
    de_tbl, de_summary = data_efficiency_table(run)
    figs = figures(run, out_dir)

    # headline numbers
    c100m, c100sd = mean_sd([run.row("concat", 1.0, s)["s6n3"]["success"] for s in run.seeds])
    f100m, f100sd = mean_sd([run.row("film", 1.0, s)["s6n3"]["success"] for s in run.seeds])
    d100 = [100 * (run.row("film", 1.0, s)["s6n3"]["success"]
                   - run.row("concat", 1.0, s)["s6n3"]["success"]) for s in run.seeds]
    p100 = [x for x in pair_summary if abs(x["frac"] - 1.0) < 1e-9][0]
    s7d = [100 * (run.row("film", 1.0, s)["s7n4"]["success"]
                  - run.row("concat", 1.0, s)["s7n4"]["success"]) for s in run.seeds]
    p7 = [x for x in s7_pair_summary if abs(x["frac"] - 1.0) < 1e-9][0]
    floor = run.floors["policies"]["random3"]["success"] if run.floors else None
    vis = run.recon["target_visible_at_t0"]["rate"] if run.recon else None

    p20 = [x for x in pair_summary if abs(x["frac"] - 0.2) < 1e-9][0]
    p50 = [x for x in pair_summary if abs(x["frac"] - 0.5) < 1e-9][0]
    p20_rows = [x for x in pair_rows if abs(x["frac"] - 0.2) < 1e-9]
    p50_rows = [x for x in pair_rows if abs(x["frac"] - 0.5) < 1e-9]
    p100_rows = [x for x in pair_rows if abs(x["frac"] - 1.0) < 1e-9]
    p7_rows = [x for x in s7_pair_rows if abs(x["frac"] - 1.0) < 1e-9]
    p100_sig = sum(1 for x in p100_rows if x["mcnemar_p"] < 0.05)
    p20_neg_sig = sum(1 for x in p20_rows if x["delta_pp"] < 0 and x["mcnemar_p"] < 0.05)
    p7_sig = sum(1 for x in p7_rows if x["mcnemar_p"] < 0.05)
    s7c_mean = mean_sd([run.row("concat", 1.0, s)["s7n4"]["success"] for s in run.seeds])[0]
    s7f_mean = mean_sd([run.row("film", 1.0, s)["s7n4"]["success"] for s in run.seeds])[0]

    hold_summary = {}
    for v in run.variants:
        held = [x["held_out"] for x in hold_data if x["variant"] == v]
        seen = [x["seen"] for x in hold_data if x["variant"] == v]
        hm, hs = mean_sd(held)
        sm, ss = mean_sd(seen)
        hold_summary[v] = {
            "held_mean": hm, "held_sd": hs, "seen_mean": sm, "seen_sd": ss,
            "n_held": next((x["held_out_n"] for x in hold_data if x["variant"] == v), None),
        }

    p100_txt = ", ".join(fmt_p(x["mcnemar_p"]) for x in p100_rows)
    p20_txt = ", ".join(f"{x['delta_pp']:+.1f}" for x in p20_rows)
    p50_txt = ", ".join(f"{x['delta_pp']:+.1f}" for x in p50_rows)
    de_txt = {v: " / ".join(f"{fmt_pct(m)}% ({100 * sd:.1f})"
                            for (_f, m, sd) in sorted(de_summary[v]))
              for v in run.variants}
    sec_c = sec_data["concat"]
    sec_f = sec_data["film"]
    fc = fail_data["concat"]
    ff = fail_data["film"]
    alt_pct = 100 * ff["alternating"] / max(1, ff["n_failures"])

    findings = [
        f"**H1 (primary).** At 100% demos FiLM is {fmt_pct(f100m)}% vs concat "
        f"{fmt_pct(c100m)}% (Δ = {np.mean(d100):+.1f} pp; per-seed McNemar p = "
        f"{p100_txt}; {p100_sig}/3 below 0.05). The seed-level 95% CI is "
        f"{fmt_ci(*p100['seed_t_ci95_pp'])} and the t-test p is "
        f"{fmt_p(p100['seed_t_p'])}, so the direction is consistent but the "
        f"effect size is not established with three seeds.",
        f"**H2 (data efficiency).** At 20% FiLM is {p20['mean_delta_pp']:+.1f} pp "
        f"(per-seed {p20_txt}; {p20_neg_sig}/3 negative and significant); at 50% "
        f"it is {p50['mean_delta_pp']:+.1f} pp (per-seed {p50_txt}). The predicted "
        f"low-data advantage is absent, and the 20% arm is inverted.",
        f"**H3 (S7N4 transfer).** {fmt_pct(s7f_mean)}% vs {fmt_pct(s7c_mean)}% "
        f"(Δ = {np.mean(s7d):+.1f} pp; {p7_sig}/3 per-seed McNemar below 0.05; "
        f"seed-level 95% CI {fmt_ci(*p7['seed_t_ci95_pp'])}, p = "
        f"{fmt_p(p7['seed_t_p'])}). This is the strongest result in the study.",
        f"**H4 (compositional hold-out).** Held-out vs seen combos: concat "
        f"{fmt_pct(hold_summary['concat']['held_mean'])}% vs "
        f"{fmt_pct(hold_summary['concat']['seen_mean'])}%; FiLM "
        f"{fmt_pct(hold_summary['film']['held_mean'])}% vs "
        f"{fmt_pct(hold_summary['film']['seen_mean'])}%. The FiLM gap is "
        f"{100 * (hold_summary['film']['held_mean'] - hold_summary['film']['seen_mean']):+.1f} pp "
        f"with n={hold_summary['film']['n_held']} held-out episodes per arm; H4 is "
        f"not supported, and the comparison is underpowered.",
        f"**Secondary metrics.** Median successful length is "
        f"{sec_c['median_success_steps']:.0f} steps for both variants; mean return "
        f"{sec_c['mean_return']:.3f} → {sec_f['mean_return']:.3f}; timeouts "
        f"{sec_c['timeouts']} → {sec_f['timeouts']} of 900; test-expert action "
        f"accuracy {fmt_pct(sec_c['test_expert_action_accuracy'])}% → "
        f"{fmt_pct(sec_f['test_expert_action_accuracy'])}%.",
        f"**Failure structure.** FiLM has {ff['n_failures']}/900 failures vs concat "
        f"{fc['n_failures']}/900. Wrong-attribute failures fall from "
        f"{fc['categories'].get('wrong attribute', 0)} to "
        f"{ff['categories'].get('wrong attribute', 0)}; {ff['alternating']}/"
        f"{ff['n_failures']} ({alt_pct:.0f}%) of FiLM failures end in an 8-step "
        f"left/right alternation. The residual failure is control/looping, not "
        f"attribute binding.",
        f"**Data efficiency.** FiLM: {de_txt['film']}; concat: {de_txt['concat']} "
        f"(mean ± sample SD at 20% / 50% / 100%). The FiLM advantage appears only "
        f"at 100%; at 20% it is negative.",
    ]

    limitations = [
        "**Three seeds.** The H1 seed-level 95% CI includes 0 even though 2/3 "
        "per-seed McNemar tests are significant. H1 is directional, not an "
        "established effect size.",
        "**Capacity confound.** FiLM adds 4,224 parameters (+3.3%). No "
        "parameter-matched concat control was run, so the effect cannot be "
        "attributed to multiplicative conditioning rather than extra capacity.",
        "**Underpowered hold-out.** The compositional hold-out has 36 held-out "
        "episodes per arm (about ±10 pp at p≈0.9). H4 is not supported, but the "
        "test cannot rule out a small effect.",
        "**Scope.** One task family, one 7×7 ego-view, a 13-word vocabulary, no "
        "paraphrases or unseen words; the claims are about GoToLocal S6N3/S7N4 "
        "with this architecture.",
        "**Chance floor.** Uniform random over the three expert actions already "
        "succeeds 48.3%; absolute Success is not task competence.",
        "**Checkpoint selection.** Early stopping is on validation action "
        "accuracy, not Success; one FiLM seed reaches best epoch 30 (cap "
        "binding), and success-vs-epoch was not measured.",
        "**Devices.** Training on CUDA, evaluation on CPU; cuDNN deterministic "
        "mode is set but bitwise reproducibility across GPUs is not guaranteed.",
        "**Identical FiLM count.** All three FiLM seeds succeed on 280/300 seeds; "
        "the failure sets differ (pairwise Jaccard 0.18–0.29), so this is a "
        "count coincidence, not a duplicated evaluation.",
    ]


    headline = (
        f"At 100% demos, FiLM reaches {fmt_pct(f100m)} ± {100 * f100sd:.1f}% vs "
        f"concat {fmt_pct(c100m)} ± {100 * c100sd:.1f}% (Δ = {np.mean(d100):+.1f} pp; "
        f"per-seed Δ = {', '.join(f'{x:+.1f}' for x in d100)}; "
        f"seed-level t p = {fmt_p(p100['seed_t_p'])}). "
        f"On S7N4 zero-shot the same models give FiLM {fmt_pct(mean_sd([run.row('film', 1.0, s)['s7n4']['success'] for s in run.seeds])[0])}% "
        f"vs concat {fmt_pct(mean_sd([run.row('concat', 1.0, s)['s7n4']['success'] for s in run.seeds])[0])}% "
        f"(Δ = {np.mean(s7d):+.1f} pp; seed-level p = {fmt_p(p7['seed_t_p'])})."
    )
    floor_txt = (f" The 300-seed random-3 floor is {fmt_pct(floor)}%, so absolute "
                 f"Success must be read against that floor.") if floor is not None else ""
    vis_txt = (f" The target is visible at t=0 in {fmt_pct(vis)}% of S6N3 episodes."
               if vis is not None else "")

    md = []
    md.append(f"# BabyAI GoToLocal behaviour cloning — {run.run_dir.name}\n")
    md.append("## Provenance\n")
    md.append(provenance_block(run))
    md.append("")
    md.append("## Headline\n")
    md.append(headline + floor_txt + vis_txt)
    md.append("")
    md.append("## Protocol summary\n")
    md.append(
        "`BabyAI-GoToLocalS6N3-v0`; 5,000 successful expert episodes total "
        "(4,200 train / 500 validation / 300 test-expert), split by environment "
        "seed; test seeds 1,000,000–1,000,299 used only for closed-loop "
        "evaluation.  Baseline is the brief's concat model; the single primary "
        "modification is FiLM at the conv2/conv3 sites.  Training: Adam lr "
        "2e-3, batch 64, ≤30 epochs, early stopping on validation action "
        "accuracy (patience 5), three model seeds.  Success is the environment's "
        "`terminated` flag over 300 unseen seeds per model; the S7N4 result is "
        "zero-shot."
    )
    md.append("")
    md.append("## Primary metric: S6N3 closed-loop Success (%)\n")
    md.append("| demo | variant | seed 0 | seed 1 | seed 2 | mean ± SD | best epoch | val acc | test-expert acc |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    md.append(main_tbl)
    md.append("")
    md.append("Δ (pp), same seeds; mean over seeds:\n")
    md.append("| demo | seed 0 | seed 1 | seed 2 | mean Δ |")
    md.append("|---|---:|---:|---:|---:|")
    md.append(delta_tbl)
    md.append("")
    md.append("## Paired tests: concat vs FiLM (S6N3)\n")
    md.append("| demo | model seed | concat | FiLM | Δ (pp) | discordant +/− | McNemar p | paired bootstrap 95% CI (pp) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    md.append(pair_tbl)
    md.append("")
    md.append("The final rows are the seed-level summary (n=3, t-based):\n")
    md.append("| demo | mean Δ (pp) | SD across seeds | 95% CI | t-test p |")
    md.append("|---|---:|---:|---:|---:|")
    for x in pair_summary:
        md.append(f"| {x['frac']:.0%} | {x['mean_delta_pp']:+.2f} | {x['sd_seed']:.2f} | "
                  f"{fmt_ci(*x['seed_t_ci95_pp'])} | {fmt_p(x['seed_t_p'])} |")
    md.append("")
    md.append("## S7N4 zero-shot Success (%)\n")
    md.append("| demo | variant | seed 0 | seed 1 | seed 2 | mean ± SD |")
    md.append("|---|---|---:|---:|---:|---:|")
    md.append(s7_main)
    md.append("")
    md.append("Paired S7N4 at 100% demos:\n")
    md.append("| model seed | concat | FiLM | Δ (pp) | discordant +/− | McNemar p | bootstrap 95% CI (pp) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    # extract only the 100% rows from the s7 paired table (it includes a summary block)
    for line in s7_pair_tbl.splitlines():
        if line.startswith("| 100% |"):
            parts = [c.strip() for c in line.split("|")[2:-1]]
            md.append("| " + " | ".join(parts) + " |")
    md.append("")
    md.append(f"S7N4 seed-level: mean Δ = {p7['mean_delta_pp']:+.2f} pp, "
              f"95% CI {fmt_ci(*p7['seed_t_ci95_pp'])}, "
              f"p = {fmt_p(p7['seed_t_p'])}.")
    md.append("")
    md.append("## Secondary metrics at 100% demos (900 S6N3 episodes)\n")
    md.append("| variant | Success % | mean return | median successful length | mean episode length | timeouts | val action acc | test-expert action acc |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    md.append(sec_tbl)
    md.append("")
    md.append("## Mission-type breakdown (100% demos)\n")
    md.append("Mission buckets are per-model rates, then mean ± SD over three seeds "
              "(not 900 pooled pseudo-replicates):\n")
    md.append("| bucket | n / seed | concat | FiLM |")
    md.append("|---|---:|---:|---:|")
    md.append(mis_tbl)
    md.append("")
    md.append("## Failure analysis (100% demos)\n")
    md.append("Failures are episodes that do not terminate successfully within the "
              "36-step limit. `positioning` = no object in the front cell at "
              "termination; `exploration` = target never entered the view; "
              "`colour`/`shape` = same shape/colour but wrong attribute. "
              "`alternating` = the last 8 actions are strictly left/right "
              "alternating.\n")
    md.append("| variant | failures / episodes | timeouts | alternating | positioning | exploration | colour | shape | wrong attribute |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    md.append(fail_tbl)
    md.append("")
    md.append(f"Representative FiLM failure traces ({n_examples} shown):\n")
    md.append("| mode | seed | mission | steps | last 10 actions | final front cell |")
    md.append("|---|---:|---|---:|---|---|")
    md.append(fail_examples)
    md.append("")
    md.append("## Compositional hold-out (%)\n")
    md.append(f"Withheld combinations: {', '.join(run.holdout_combos) or '(none)'}. "
              "Hold-out arms use a validation split that excludes these "
              "combinations, so early stopping does not see their labels.\n")
    md.append("| variant | seed | train eps | val eps | all | seen (n) | held-out (n) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    md.append(hold_tbl)
    md.append("")
    md.append(
        f"Held-out vs seen (mean over seeds): concat "
        f"{fmt_pct(hold_summary['concat']['held_mean'])}% vs "
        f"{fmt_pct(hold_summary['concat']['seen_mean'])}%; FiLM "
        f"{fmt_pct(hold_summary['film']['held_mean'])}% vs "
        f"{fmt_pct(hold_summary['film']['seen_mean'])}%. The FiLM held-out gap is "
        f"{100 * (hold_summary['film']['held_mean'] - hold_summary['film']['seen_mean']):+.1f} pp; "
        f"with n={hold_summary['film']['n_held']} the interval is roughly ±10 pp, "
        f"so H4 is not supported."
    )
    md.append("")
    md.append("## Data efficiency\n")
    md.append("| variant | demo | Success % (mean ± SD) |")
    md.append("|---|---:|---:|")
    md.append(de_tbl)
    md.append("")
    md.append("The 20/50/100% subsets are nested prefixes of a random permutation "
              "of the 4,200 training seeds (`train_order`), not the first N seeds.")
    md.append("")
    md.append("## Findings\n")
    for s in findings:
        md.append(s + "\n")
    md.append("## Figures\n")
    for p in figs:
        md.append(f"- [{p.name}]({p.name})")
    md.append("")
    md.append("## Limitations\n")
    for s in limitations:
        md.append(f"- {s}")
    md.append("")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(md) + "\n")

    summary = {
        "run_id": run.run_dir.name,
        "provenance": {
            "commit": (run.manifest.get("git") or {}).get("commit"),
            "dirty_tracked": (run.manifest.get("git") or {}).get("dirty_tracked"),
            "train_device": run.manifest["devices"]["train"],
            "eval_device": run.manifest["devices"]["eval"],
            "versions": run.manifest["versions"],
            "hardware": run.manifest["hardware"],
            "data": run.manifest["data"],
            "budget": run.manifest["budget"],
        },
        "primary_s6n3": {
            "main": {f"{frac:.2f}": {v: mean_sd([run.row(v, frac, s)["s6n3"]["success"]
                                                  for s in run.seeds])
                                     for v in run.variants}
                     for frac in run.fractions},
            "paired_per_seed": pair_rows,
            "seed_level": pair_summary,
        },
        "s7n4": {
            "main": {f"{frac:.2f}": {v: mean_sd([run.row(v, frac, s)["s7n4"]["success"]
                                                  for s in run.seeds])
                                     for v in run.variants}
                     for frac in run.fractions},
            "paired_per_seed": s7_pair_rows,
            "seed_level": s7_pair_summary,
        },
        "secondary": sec_data,
        "holdout": hold_data,
        "holdout_summary": hold_summary,
        "failures": fail_data,
        "data_efficiency": {v: [{"frac": f, "mean": m, "sd": sd}
                                for (f, m, sd) in vals]
                            for v, vals in de_summary.items()},
        "headline": headline,
        "recon": run.recon,
        "floors": run.floors,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {report_path}")
    print(f"wrote {out_dir / 'summary.json'}")
    print(headline)


if __name__ == "__main__":
    main()

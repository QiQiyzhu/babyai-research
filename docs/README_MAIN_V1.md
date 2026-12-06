# BabyAI GoToLocal — grounded-language imitation

Course task: *can a language-conditioned imitation policy execute unseen
instructions more reliably, or with fewer demonstrations?*

Platform: MiniGrid / BabyAI + PyTorch behaviour cloning. Required environment
`BabyAI-GoToLocalS6N3-v0`, with `BabyAI-GoToLocalS7N4-v0` as a zero-shot
transfer check. See [context.md](context.md) for the brief.

## Status

| run | what it is | budget | device | report |
|---|---|---|---|---|
| `pilot-v1` | historical 24-arm pilot | 5,300 expert episodes | CPU (recorded) | [pilot report](reports/pilot-v1/pilot_report.md) |
| `main-v1` | budget-compliant 24-arm run | **5,000 expert episodes** | GPU train / CPU eval | [main report](reports/main-v1/report.md) |

`main-v1` supersedes the pilot. The pilot is kept for history, with a
post-hoc provenance note in [runs/pilot-v1/README.md](runs/pilot-v1/README.md).

## Main-v1 result

S6N3 closed-loop Success (%), mean ± sample SD over three model seeds, 300
unseen seeds each:

| demos | concat | FiLM | Δ (pp) |
|---|---:|---:|---:|
| 20% | 78.6 ± 1.7 | 74.8 ± 3.7 | −3.8 |
| 50% | 81.6 ± 2.3 | 81.4 ± 4.3 | −0.1 |
| 100% | 85.8 ± 7.0 | 93.3 ± 0.0 | **+7.6** |

S7N4 zero-shot at 100%: concat 71.4 ± 4.9, FiLM 85.2 ± 3.7 (+13.8 pp).

* **H1 (primary): directional only.** Per-seed McNemar is significant on 2/3
  seeds, but the seed-level 95% CI is [−9.9, +25.0] (p=0.204) with three model
  seeds. Do not read +7.6 pp as an established effect size.
* **H2: rejected/inverted.** FiLM is 3.8 pp worse at 20% (2/3 seeds
  significantly negative) and unchanged at 50%. The advantage needs the full
  demonstration budget.
* **H3: supported.** S7N4 +13.8 pp, 3/3 paired McNemar < 0.05, seed-level
  p=0.042; the strongest result in the study.
* **H4: not supported.** Held-out vs seen colour–shape combos: +0.6 pp for
  concat, −3.7 pp for FiLM, with only 36 held-out episodes per arm.
* The failure rate falls from 128/900 to 60/900; the residual FiLM failures
  are mostly positioning/exploration, and 82% end in a left/right alternation.

Full tables, provenance and limitations:
[reports/main-v1/report.md](reports/main-v1/report.md),
[summary.json](reports/main-v1/summary.json).

## Repository layout

```
babyai/
├── context.md                 course brief
├── requirements.txt          portable pins: Python 3.11, CUDA 12.1, torch 2.5.1
├── configs/base.yaml         frozen config for main-v1
├── data/main-v1/             splits.json, data_manifest.json, 2 npz (234 KB)
├── docs/
│   ├── PROTOCOL.md           authoritative protocol (main-v1)
│   ├── BUDGET.md             every expert episode accounted for
│   ├── RUN_RECORDS.md        what is recorded and how to verify it
│   └── PLAN.md               historical pilot plan (superseded)
├── env/                      exact Linux lock, conda export, versions, hardware
├── runs/
│   ├── main-v1/              manifest.json, raw.jsonl, trajs/, recon.json, floors.json
│   └── pilot-v1/             post-hoc archive of the pilot's raw records
├── reports/
│   ├── main-v1/              report.md, summary.json, figures
│   └── pilot-v1/             historical report
└── src/                      bc_lib, gen_demos, run_experiments, analyze, recon, floor
```

## Budget (hard cap: 5,000 successful expert episodes)

| purpose | seeds | episodes | transitions | used for |
|---|---|---:|---:|---|
| train pool | 0–4699 | 4,700 | 17,327 | split by environment seed |
| … train | subset of pool | 4,200 | 15,446 | training |
| … validation | subset of pool | 500 | 1,881 | early stopping + val action accuracy |
| test-expert | 1,000,000–1,000,299 | 300 | 1,099 | test-seed action accuracy only |
| **total expert** | | **5,000** | **18,426** | |

The 300 test-expert episodes are generated on the 300 closed-loop test seeds,
never used for training or checkpoint selection. The 20%/50% data-efficiency
subsets and the compositional hold-out are subsets of the 4,200 training
episodes; they generate **no** new expert episodes. S7N4 uses the same 300
test seeds and no expert data. Full accounting: [docs/BUDGET.md](docs/BUDGET.md).

## Quickstart

Tested environment: Python 3.11.18, CUDA 12.1, PyTorch 2.5.1, torchvision 0.20.1.
PyTorch wheels are platform-specific; do not copy a venv between Linux and
Windows. Install from [requirements.txt](requirements.txt) on each machine:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

See [env/README.md](env/README.md) for CPU-only installs and the exact Linux
lock. Then, from this directory:

```bash
# Set PY to the interpreter of the environment you created (the recorded run
# used ~/.local/share/miniconda3/envs/babyai-bc/bin/python)
PY=~/.local/share/miniconda3/envs/babyai-bc/bin/python

# data/main-v1 is frozen and tracked (4,700 pool + 300 test-expert = 5,000).
# gen_demos.py documents how it was produced; regeneration is deterministic:
# $PY src/gen_demos.py --force
$PY src/recon.py                     # environment facts -> runs/main-v1/recon.json
$PY src/floor_baselines.py           # chance floors -> runs/main-v1/floors.json
# The archived run is runs/main-v1. For a fresh reproduction, use a NEW id:
$PY src/run_experiments.py --run-id repro-1 --with-holdout \
    --device cuda --eval-device cpu   # 24 arms
$PY src/analyze.py --run-dir runs/repro-1
```

Do not reuse `main-v1` for a new run: `run_experiments.py` appends to an
existing `raw.jsonl`, so a new id keeps the archived run intact.

`run_experiments.py` writes `manifest.json` before the first arm, then one
`raw.jsonl` line and one `trajs/<tag>_traj.json` per arm. `analyze.py` writes
`reports/main-v1/report.md`, `summary.json` and the figures.

## Design in one paragraph

The baseline is the brief's concat model: three 3×3 convolutions
(3→16→32→32), flatten 1568→64, concatenated with a mean 32-d word embedding
and a 4-d one-hot direction, one 128-unit hidden layer, seven action logits.
The single primary modification is FiLM at the conv2 and conv3 sites:
`h ← (1+γ)⊙h + β`, `(γ,β)=W·l`, +4,224 parameters (+3.3%). Training is
cross-entropy, Adam (lr 2e-3, batch 64), at most 30 epochs with early stopping
on validation action accuracy (patience 5), three model seeds. Evaluation is
greedy closed-loop on 300 unseen S6N3 seeds and 300 unseen S7N4 seeds per
model; Success is the environment's `terminated` flag.

## Records

Every main-v1 arm records the code commit, environment versions, CPU/GPU,
device actually used, data sha256, split sha256, evaluation-seed sha256,
`lr`, batch size, patience, parameter count, best epoch, losses, action
accuracy and closed-loop Success. See
[docs/RUN_RECORDS.md](docs/RUN_RECORDS.md) for the field list and verification
commands.

The training-code commit is in `runs/main-v1/manifest.json`. The analysis-code
revision used to produce the report is recorded separately in
`reports/main-v1/analysis_manifest.json`, because `analyze.py` was revised
after the training run (mission-table unpacking fix, report sections and
formatting). `bc_lib.py` and `run_experiments.py` were unchanged.

The chance floor matters: on the 300 test seeds, a uniform-random policy over
the three actions the expert uses already succeeds **48.3%** of the time
(random over seven actions: 33.3%; always forward: 3.7%). Absolute Success
must be read against that floor.

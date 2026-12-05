# BabyAI main-v2 (independent research branch)

**Current status: offline behavior-cloning experiments only.** `main-v1` and its published results are preserved. The new checkpoints were trained with PyTorch 2.10.0+cpu, Python 3.13.5, NumPy 2.3.5. The current execution container lacked Gymnasium and MiniGrid, and dependency installation could not reach the package repository. Therefore no new official environment success rates, simulator replay verification, geometry split, S8N6 rollouts, or sequence success rates are claimed. The original 5,000 expert episodes were reused without generating any new demonstrations. Historical pilot/recon budget issues in `docs/BUDGET.md` remain disclosed.

## Reproduce

Run from the repository root. Use a clean environment with the existing PyTorch version and NumPy for numerical reproducibility. To run simulator tasks, install the original simulator versions recorded in `requirements.txt` and `env/versions.json`. The original requirements are not overwritten. Example CPU setup (network required):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 gymnasium==1.4.0 minigrid==3.3.0 matplotlib
```

Offline reproduction:

```bash
python -m v2.data
python -m v2.train --run main-v2-core-repro --fractions 20 35 50 65 100 --workers 4
python -m v2.audit --runs main-v2-core-repro --out reports/main-v2-core-repro --recompute
```

The core matrix is Concat/FiLM × no augmentation/joint augmentation × five nested fractions × three initialization seeds = 60 conditions. Original train/validation/test expert split is 4200/500/300. Fixed grammar vocabulary (13 nonpadding tokens). Each epoch visits the same number of source transitions as the unaugmented control. Spatial reflection p=0.5, semantic permutation p=0.5 independently; no additional optimizer steps are introduced. Early stopping may change realized updates. Common layers are explicitly initialized identically across architectures; this and the CPU library version differ from historical main-v1. Model selection uses validation action accuracy only. Test labels are never used to tune the configuration. All seven outputs are retained. Results are not directly interchangeable with main-v1 GPU numbers.

## Required next steps (real simulator)

```bash
# 1. Verify actual transformed observations and success of the stored actions.
python -m v2.sim replay --out reports/main-v2-offline/replay-original.json
# 2. Official standard S6N3 and S7N4 plus more difficult S8N6.
for run in main-v2-pilot main-v2-curve; do
  for env in s6n3 s7n4 s8n6; do
    python -m v2.sim eval --run runs/$run --env $env --replay-audit reports/main-v2-offline/replay-original.json --out runs/eval-$run-$env
  done
done
# 3. Freeze an independent geometry-disjoint protocol; no expert calls.
python -m v2.sim prepare --out data/main-v2-geometry.json
python -m v2.sim replay --split data/main-v2-geometry.json --out reports/main-v2-offline/replay-geometry.json
# 4. Train with exactly 500 geometry-group-disjoint seen-target validation demos,
#    and retain all 4200 training source scenes by remapping held-out target pairs.
python -m v2.train --run main-v2-geometry-holdout --protocol preserve --split data/main-v2-geometry.json --fractions 20 35 50 65 100 --workers 4
# 5. Evaluate target holdout and same-scene seen-target comparison.
for mode in ood seen; do
  python -m v2.sim eval --run runs/main-v2-geometry-holdout --mode $mode --split data/main-v2-geometry.json --replay-audit reports/main-v2-offline/replay-geometry.json --out runs/eval-geometry-$mode
done
# 6. Sequential navigation on geometry-disjoint scenes with AB, BA and ABC.
python -m v2.sim eval --run runs/main-v2-geometry-holdout --mode sequence --fractions 20 50 100 --split data/main-v2-geometry.json --replay-audit reports/main-v2-offline/replay-geometry.json --out runs/eval-geometry-sequence
# 7. Paired goals / two language-path interventions. Conflict has NO success label.
for mode in pair branches; do
  python -m v2.sim eval --run runs/main-v2-geometry-holdout --mode $mode --fractions 20 100 --split data/main-v2-geometry.json --replay-audit reports/main-v2-offline/replay-geometry.json --out runs/eval-geometry-$mode
done
```

All commands are intended for actual MiniGrid 3.3.0 and need integration testing before reporting. The geometry split is a proposed model-independent protocol, not yet realized. It groups initial occupancy and start pose under D4 symmetry; actual 300 eligible OOD / sequence maps are not guaranteed, and construction fails rather than silently relaxing if not enough are found. The natural 300-seed course evaluation remains separate from the new screened OOD set. Only the latter has unseen combinations by design. The existing 300 expert-labeled tests are naturally distributed and include 36 held-out missions; no new expert labels for the 300 OOD maps. The initial preserve-mode offline ablation retains 4200 training source episodes by remapping 695 held-out missions; it filters validation to 406 seen-combination episodes. This is NOT the final 500-example geometry split. The remapping applies to the whole observation and instruction, never the test set. Semantic holdout means unseen **target instruction pair**, not that its object cannot appear as a distractor. Array algebra has been checked; full simulator replay must pass before formal use. If the replay fails, stop and repair the transformations instead of interpreting gains.

## Stage 3/4 metrics and cautions

- `s6n4`, `s7n3`, `s8n3`, `s8n6` can be used to isolate size and distractor count; report native horizons separately and use `--horizon 36` for a fixed-horizon sensitivity test. S8N6 uses official registered ID; S7N3 overrides `num_dists` on S7N4. Test these constructors before large runs.
- `sequence` uses an ordered verifier and a fixed parser; navigation sees only local observation and one goal clause. No resetting between goals. This is hierarchical skill composition, **not learned sequence-language reasoning**. Same goal completion semantics for all models. Sequence failure on non-navigation output is recorded. The three orders are separate conditions. Paired scenes use frozen goal pairs; first-facing is a diagnostic, not proof of grounding; report route ambiguity and paired outcomes. For `branches`, AA/BB/AB/BA are interventions, not conventional task success.
- `--intervention cycle` enables exploratory loop detection with local observation history; compare greedy, fixed random interventions (e.g. `--intervention random:0.05`) and matched intervention rate chosen on separate development scenes, not official tests.
- Multi-action Pickup/PutNext/Unlock and auxiliary grounding losses are future work. Current demos contain only navigation labels. Do not report rule-based manipulation as learned policy skill. Confirm teacher's approval for augmentation and any primary modification outside the assignment. Course primary comparison remains Concat vs FiLM, with new variants ablations.

## Artifact / Git

This is a local Git repository assembled from the original ZIP snapshot. Its first commit is a **synthetic local import**, not the actual upstream commit history. Do not merge unrelated histories into the teammate repository. Create a private repository on your own GitHub, review the experiment with your teammate, and only then apply the supplied v2 code patch to a new branch off the latest teammate repository. Do not push to teammate main. The ZIP includes training records, checksums and checkpoint files; keep the repository private because original source/data came from a private team repo. No teammate message was sent and no remote repo was created or modified by this run.

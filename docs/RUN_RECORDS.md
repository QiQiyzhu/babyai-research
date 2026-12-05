# Run records — what is stored and how to verify it

Every main-v1 run directory contains enough provenance to audit the numbers
without rerunning the models.

## Files

| file | contents |
|---|---|
| `manifest.json` | run-level provenance: commit, environment, hardware, devices, data hashes, evaluation seed hashes, budget, resolved config, exact command, invocations |
| `raw.jsonl` | one line per arm: config, counts, parameters, best epoch, losses, action accuracy, closed-loop metrics, device, commit, data hashes |
| `trajs/<tag>_traj.json` | per-episode records for the 300 S6N3 + 300 S7N4 rollouts of that arm (seed, mission, success, return, steps, timeout, target positions, visibility, final pose/front cell, action trace) |
| `recon.json` | environment facts, 2,000-seed target visibility, mission/vocabulary counts, determinism, expert sample |
| `floors.json` | chance-floor policies on the 300 test seeds |
| `run_complete.json` | arms completed in the invocation and wall time |
| `analysis_manifest.json` (in `reports/<run>/`) | analysis-code revision: training commit, analysis commit, source hashes |
| `data/main-v1/data_manifest.json` | data file hashes, episode/transition counts, action distribution, vocabulary, OOV check, budget block |
| `data/main-v1/splits.json` | train/validation/test seed lists, random `train_order`, budget block |

## `manifest.json` fields

```
run_id, created_utc, command, cwd
git: {commit, commit_short, dirty_tracked, status_tracked}
versions: python, torch (+ CUDA build, cuDNN), numpy, gymnasium, minigrid, ...
hardware: os, kernel, arch, cpu, logical_cores, ram_gb, gpu{name, memory, driver, cuda, cudnn}
devices: {train_requested, train, eval_requested, eval}
src_sha256, config_sha256
args, config
data: {demos, test_expert, splits, data_manifest} each with path, sha256, bytes, episodes, transitions
budget: {expert_episodes_total, train, validation, test_expert, ...}
evaluation: {n_seeds_per_env, s6n3_seeds, s6n3_seeds_sha256, s7n4_seeds, s7n4_seeds_sha256, success_definition}
invocations: [{command, started_utc, finished_utc, devices, variants, fractions, model_seeds, with_holdout, arms_completed}]
```

`git.dirty_tracked` is computed with `git status --porcelain
--untracked-files=no`: new results files are expected to be untracked while a
run writes, so they do not count as a dirty code tree.

## `raw.jsonl` fields

```
run_id, tag, variant, frac, model_seed, holdout,
train_device, eval_device, torch_version, git_commit,
data_sha256, splits_sha256,
n_train_episodes, n_train_transitions,
n_val_episodes, n_val_transitions, val_filtered_for_holdout,
n_test_expert_episodes, n_test_expert_transitions,
n_params, lr, batch_size, epochs_cap, patience, weight_decay, optimizer,
best_epoch, best_val_acc, train_acc, test_expert_acc,
train_seconds, eval_seconds, wall_seconds,
history: [{epoch, train_loss, val_loss, val_acc, seconds}],
s6n3: {n, success, success_ci, mean_return, median_success_steps, mean_steps},
s7n4: {...},
n_s6n3_timeouts, n_s7n4_timeouts,
s6n3_seeds_sha256, s7n4_seeds_sha256
```

## Verification

From the repository root:

```bash
python - <<'PY'
import json, hashlib, subprocess
m = json.load(open("runs/main-v1/manifest.json"))
print("manifest commit:", m["git"]["commit"])
print("HEAD:           ", subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
for key in ("demos", "test_expert", "splits"):
    path = m["data"][key]["path"]
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(key, "hash matches:", h == m["data"][key]["sha256"])
print("budget:", m["budget"])
print("eval seed hash:", m["evaluation"]["s6n3_seeds_sha256"])
print("device:", m["devices"])
PY
```

Other checks:

```bash
# Every arm should have one raw record and one trajectory file.
wc -l runs/main-v1/raw.jsonl
ls runs/main-v1/trajs/*_traj.json | wc -l

# The five budget fields must sum to 5,000.
python - <<'PY'
import json
b = json.load(open("runs/main-v1/manifest.json"))["budget"]
print(b["train"] + b["validation"] + b["test_expert"], "==", b["expert_episodes_total"])
PY
```

## Code commit vs results commit

`manifest.json` is written **before** the first training arm runs. It records
the commit of the code, config and data manifest that produced the run. The
results (`raw.jsonl`, `trajs/`, reports) are committed afterwards in a child
commit. Therefore:

* `manifest.git.commit` is the code commit, not the results commit;
* `git log --oneline` shows the results commit on top;
* `git.dirty_tracked` should be `false` in the manifest.

## Analysis revision

`manifest.json` pins the **training** source tree at the start of the run.
`src/analyze.py` may be revised after the run (for example, to fix a table
unpacking bug or add report sections). The revision used to produce the
published report is recorded separately in
`reports/<run>/analysis_manifest.json`:

* `training_commit` / `training_src_sha256` — copied from the run manifest;
* `analysis_commit` / `analysis_src_sha256` — the commit and source-tree hash
  used to generate the report;
* `note` — what changed and whether the training code was affected.

For main-v1, `bc_lib.py` and `run_experiments.py` were unchanged between the
training commit and the analysis commit; only `analyze.py` changed. This keeps
the training record honest without rewriting `manifest.json` after the run.

## Determinism

* Python, NumPy, torch and the loader generator are seeded per arm.
* `torch.backends.cudnn.deterministic=True`, `benchmark=False` for CUDA.
* The data split, vocabulary and evaluation seed lists are frozen files with
  sha256 hashes.
* GPU kernels can still be nondeterministic; the record makes the device and
  seeds explicit, and the closed-loop metrics are evaluated on the same 300
  seeds for every arm.

## Pilot-v1

The pilot has no commit at run time and no lockfile. Its post-hoc record is
[runs/pilot-v1/manifest.json](../runs/pilot-v1/manifest.json): 24 arms, 5,300
expert episodes (over the cap), `device=cpu` in all raw records. It is kept for
history only and is not used for the main conclusions.

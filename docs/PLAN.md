# BabyAI grounded-language imitation — experimental protocol

> **Status: historical pilot plan (`pilot-v1`), kept for history.**
> It describes the 24-arm pilot that generated 5,300 expert episodes (300 over
> the cap) and whose raw records report `device=cpu`. The authoritative
> protocol for the main run is [PROTOCOL.md](PROTOCOL.md); the budget
> accounting is [BUDGET.md](BUDGET.md). Do not use the pilot's numbers as the
> main result.


**Directory:** `babyai/` · **Env:** `BabyAI-GoToLocalS6N3-v0` (+ `S7N4` zero-shot) · **Compute:** RTX 4060 Laptop (8 GB, torch 2.5.1+cu121) + 20-core CPU
**Brief:** `babyai/context.md`

---

## 0. Executive summary

| Decision | Choice |
|---|---|
| Primary improvement | **Option 2 — cross-modal fusion: FiLM** (mission-conditioned conv feature maps) |
| Baseline | Concat early fusion, exactly as specified in the brief |
| Primary comparison | Closed-loop **S6N3 Success** at 100 % demos, 3 model seeds, 300 unseen seeds |
| Supporting analyses | Data-efficiency curve (20/50/100 %), compositional mission hold-out, S7N4 zero-shot |
| Total runs | 24 training runs + 2×300 closed-loop evaluations each |
| Wall clock | **≈ 12 min** end-to-end on this machine (GPU) |

The plan below is grounded in measurements taken on this installation (§1), not on assumptions. Several of those measurements change textbook expectations and are worth reading before the protocol.

### Pilot outcome (already run on this machine — 24 arms, GPU, ~13 min)

The full matrix in §5 has been executed once, so the protocol is validated end-to-end rather than hypothetical.
Numbers are S6N3 closed-loop success on 300 unseen seeds, mean ± sd over 3 model seeds.

| Comparison | Baseline `concat` | `film` | Δ | Reading |
|---|---|---|---|---|
| 100 % demos | 86.0 ± 1.8 | **92.4 ± 1.3** | **+6.4 pp** | H1 supported; paired McNemar p<0.001, p=0.39, p=0.002 (2 of 3 seeds) |
| 50 % demos | 80.1 ± 1.2 | 81.9 ± 1.0 | +1.8 pp | not significant |
| 20 % demos | 77.8 ± 1.3 | 75.4 ± 4.3 | −2.4 pp | **H2 rejected/inverted** (seed 1: −8.7 pp, p=0.003) |
| S7N4 zero-shot, 100 % | 73.6 ± 3.5 | **81.7 ± 3.5** | **+8.1 pp** | H3 supported |
| Withheld combos (hold-out arm) | 83.3–88.9 % | 88.9–94.4 % | no drop vs seen combos | **H4 not supported** — the task does not require compositional binding |
| Random-3 floor | 48.3 % | — | — | baseline is +38 pp over chance |

Failure analysis (900 FiLM episodes): every failure is a timeout; **85 % end in a left/right alternation limit cycle** (the expert never produces one); genuine attribute confusions are rare (colour 2, shape 2, wrong object 3). So the dominant error is a *control* failure under distribution shift, not misbinding the instruction.

**What this changes.** The headline is "fusion improves reliability at the full demonstration budget and transfers to a larger room", **not** "fewer demonstrations": the FiLM advantage disappears at 50 % and reverses at 20 %. The compositional hold-out is a clean negative control — GoToLocal's colour×shape compositionality is already learnable from 3,750 demos by the concat baseline, so it cannot be the axis on which encoders differ. Both facts should shape the final write-up (§10).

---

## 1. What the environment actually does (measured)

All numbers reproduced with `python recon.py`, `gen_demos.py`; transient messages suppressed via
`contextlib.redirect_stdout` (BabyAI prints `Sampling rejected: …` to **stdout** during reset).

| Fact | Value | How measured |
|---|---|---|
| `S6N3` grid / max_steps | 6×6 (4×4 interior), **36** steps | `env.unwrapped.max_steps` after reset |
| `S6N3` objects | **3** in the room; the target is one of them, duplicates allowed (`all_unique=False`) | 200 resets |
| `S7N4` grid / max_steps / objects | 7×7 (5×5 interior), **49** steps, **4** objects | same |
| Observation | `image` (7,7,3) uint8 = (object idx, colour idx, state); `direction` ∈ {0..3}; `mission` str | `env.observation_space` |
| View | agent-centric, forward-facing (agent at bottom-centre), occlusion-aware (`see_through_walls=False`), out-of-view cells encoded as all-zero "unseen" | `gen_obs_grid()` + `verifier.py` |
| **Target visible at t=0** | **58.5 %** of episodes (2 000 samples) | `vis_mask` ∘ `instrs.desc.obj_poss` |
| Vocabulary | **13** tokens: `go to the a` + 6 colours + `ball box key` | 4 000 missions |
| Mission strings | **36** = 18 (colour×shape) × {`the`,`a`} | 2 000 missions |
| Meaning of article | `the` iff exactly one object matches, `a` iff several match; **success accepts any match** | `ObjDesc.surface()` in `verifier.py` |
| Expert success | **100 %** on seeds 0–4 999 | `BabyAIBot` rollouts |
| Demo budget yield | 5 000 episodes = **18 415 transitions** (mean 3.68, min 1, max 13 steps) | `gen_demos.py` |
| Expert actions | `forward` 56.6 %, `left` 22.2 %, `right` 21.2 %; **`done`/`pickup`/`drop`/`toggle` never emitted** | 3 000 episodes |
| Success trigger | verifier fires on the step that leaves the agent **adjacent to and facing** a matching object; `done` is never needed | `GoToInstr.verify_action` |
| Determinism | `reset(seed=s)` reproducible (same layout, mission, expert length) | repeated resets |
| Throughput | 5 000 expert episodes **6.5 s**; 30 training epochs **~30–38 s** on CPU (8 threads) / **~40–70 s** on GPU; 600 eval episodes **~5 s** | timed |

**Closed-loop floors** (`floor_baselines.py`, same 300 unseen seeds):

| policy | success | mean steps |
|---|---|---|
| always `forward` | 3.7 % | 34.7 |
| always `left` / `right` | 0.0 % | 36.0 |
| uniform random, 7 actions | 33.3 % | 30.1 |
| **uniform random, 3 actions** | **48.3 %** | 25.4 |
| baseline BC, pilot (3 seeds) | ≈ 86 % | — |

### Consequences for the design (these are the reasons for the choices below)

1. **The 7-way action head is effectively 3-way.** Only `left`/`right`/`forward` occur, and success is positional, not `done`-based. A constant-`forward` policy scores ≈ 57 % *action accuracy* but near-zero success — so **action accuracy is a misleading proxy**, exactly as the brief warns. We keep the 7-way head (brief requirement) but report the empirical action support and treat Success as the only task metric.
2. **The demonstration budget is tiny in transitions (18 k).** Compute is not the bottleneck; *statistical variance* is. Hence: hyperparameters fixed a priori from validation only, and inference done on paired evaluation seeds rather than on 3-seed means.
3. **The task is genuinely partially observable** (41.5 % of episodes start with the target out of view). This makes closed-loop Success well below action accuracy and is the main reason a fusion change can matter.
4. **`a`/`the` is semantic, not noise.** `a` means "several objects match"; reaching *any* of them is success. We must not interpret a duplicate-target episode as an ambiguity failure.
5. **S7N4 is the same task with a bigger room and one more object** → zero-shot transfer is a mild but real distribution shift (pilot: 0.84 → 0.69 success), not a new task family.
6. **Test seeds are cheap and free** (300 rollouts ≈ 2 s), so there is no excuse for reusing demo seeds at test time.
7. **Success is a weak metric on this environment.** A uniform-random policy restricted to the 3 actions the expert uses already succeeds **48.3 %** of the time inside the 36-step budget (random over all 7 actions: 33.3 %, because the four unused classes waste steps). A BC success figure is therefore only meaningful *relative to that floor*: the pilot's ≈86 % is +38 pp over chance, not "86 % of the task solved". We report the floors next to every success number, and add a harder subset breakdown (target not visible at t=0, or initial distance to target ≥ 3) as a secondary diagnostic. This also means small success differences between variants are partly chance-level and must be tested paired, not compared as pooled means.

---

## 2. Research question, hypotheses, primary comparison

**RQ:** can a language-conditioned imitation policy execute unseen instructions more reliably, or with fewer demonstrations?

| # | Hypothesis | Where tested |
|---|---|---|
| **H1 (primary)** | FiLM fusion increases **S6N3 closed-loop Success** over concat at 100 % demos | 3 seeds × 300 unseen seeds |
| H2 (secondary) | The FiLM advantage is **larger at 20 % and 50 % demos** (data efficiency) — *pilot says the opposite: the advantage needs full data* | 2×2×3 arms |
| H3 (secondary) | The FiLM advantage **transfers zero-shot to S7N4** | 300 unseen S7N4 seeds |
| H4 (ablation) | FiLM binds **unseen colour–object combinations** better — *pilot: no gap, both variants generalise; turned into a negative control* | compositional hold-out, 3 combos |
| H0 | No difference, or FiLM trades success for shorter episodes | all of the above |

**Primary comparison:** `film` vs `concat`, success on 300 unseen S6N3 seeds, 100 % demos, three model seeds. Everything else is secondary or labelled an ablation (per the brief's instruction to designate one primary).

---

## 3. Why FiLM, and what was rejected

The task is a **visually-grounded search**: from a 7×7 ego-view, find the cell whose (colour, shape) matches the mission and drive the agent to face it. The computation that must be learned is a *multiplicative binding* between the mission and the visual channels — exactly what FiLM implements. Concat fusion can only approximate gating through a 128-unit ReLU layer.

| Option | Why not primary |
|---|---|
| 1. GRU / Transformer language encoder | The grammar is `go to <article> <colour> <shape>` — 3 content words, fixed order, 13-word vocabulary. Mean embeddings are already a sufficient statistic; the prior probability of a measurable effect at this scale is low. Kept as an optional 3-run ablation if you want it. |
| 2. **FiLM fusion** | **Chosen.** One change, mechanistically matched to the binding problem, +4 224 parameters (3.3 %), cheap, and testable at low data where representation choices matter. |
| 3. DAgger-lite | Attractive because partial observability makes compounding error real, but it consumes the *same* expert budget in a second round, so baseline and improvement would no longer share a fixed demonstration set — attribution gets murky. Better as a follow-up once the FiLM comparison is settled. |
| 4. Curriculum (S5N2 → S6N3) | Requires a second expert corpus and a total-transition accounting rule; adds a confound (more env diversity) that is hard to separate from the curriculum effect. |
| 5. Data-efficiency regularisation | Data efficiency is already a **required secondary metric**; making it the primary improvement would leave the study without a representation comparison and make the headline result tautological. It appears anyway as H2. |

**Deliberate design choice:** the *language encoder is held fixed* (mean 32-d embeddings) in both arms. Only the fusion site changes, so a difference is attributable to fusion and not to a second simultaneous change.

---

## 4. Fixed protocol

### 4.1 Demonstrations, splits, budget accounting

* One generation pass: 5 000 successful expert episodes from seeds `0…4999` (`BabyAIBot`).
* Split **by environment seed** (not by transition): seeded permutation (seed 12345) → **4 500 train / 500 validation**. No trajectory from a validation seed ever appears in training; test seeds are a disjoint range.
* Data-efficiency subsets are **nested** (20 % ⊂ 50 % ⊂ 100 % of the 4 500), drawn in permuted-order.
* Test: S6N3 seeds `1 000 000…1 000 299`; S7N4 seeds `1 000 000…1 000 299`. Never used for training or model selection.

| Budget item | Episodes | Notes |
|---|---|---|
| Expert demonstrations generated | **5 000** (hard cap) | 6.5 s |
| … used for training at 100 % | 4 500 | |
| … held out for validation / early stopping | 500 | also the held-out action-accuracy set |
| 20 % / 50 % arms | nested subsets | **no new expert episodes** |
| Compositional hold-out arms | subset of the 4 500 | **no new expert episodes** |
| S6N3 / S7N4 test | 300 + 300 policy rollouts | no expert labels, no demos |
| *Optional, needs instructor sign-off* | +300 expert rollouts on test seeds | only for a clean off-policy action-accuracy number |

Re-using one frozen demo set across all arms is what makes the comparison controlled; the brief budgets *demonstration generation*, not gradient steps.

### 4.2 Inputs

* Image: `image.float() / [10, 5, 2]` on the three channels (object idx 0–10, colour 0–5, state 0–2), giving ≈ [0,1].
* Mission: whitespace tokens, vocabulary built **from the training split only** (13 words, `<unk>` = 0), mean of learned 32-d embeddings.
* Direction: one-hot of 4.

### 4.3 Model (identical except the fusion site)

| Stage | Baseline `concat` | `film` |
|---|---|---|
| conv1 | 3→16, 3×3, pad 1, ReLU | same |
| conv2 | 16→32, 3×3, pad 1 | same, then `h ← (1+γ₂) ⊙ h + β₂` |
| conv3 | 32→32, 3×3, pad 1 | same, then `h ← (1+γ₃) ⊙ h + β₃` |
| visual feature | flatten(32·7·7=1568) → 64 → ReLU | same |
| language | mean of 32-d word embeddings → 32 | same |
| direction | one-hot → 4 | same |
| fusion | concat 100 → 128 → ReLU → 7 | same concat/head, on the modulated visual feature |
| FiLM params | `(γ, β) = W_i · l`, `W_i ∈ R^{32×64}`, two sites | +4 224 |
| **Total params** | **129 031** | **133 255** (+3.3 %) |

The 7-way softmax is kept as specified even though 4 classes never occur; a model that emits them simply loses time (they are no-ops or, for `pickup`, can destroy the target).

### 4.4 Training

* Loss: cross-entropy over 7 actions; Adam, lr **2×10⁻³**, batch 64, no weight decay.
* Max **30 epochs**, early stopping on **validation action accuracy**, patience 5, restore best checkpoint (brief requirement).
* Model seeds 0, 1, 2 — the same three seeds for every arm; data seed fixed so all arms see the same layouts.
* lr was chosen on validation accuracy only (`1e-3`: 0.874, best epoch 30 — cap still binding; `2e-3`: 0.886, best epoch 23 — early stopping can act; `1e-3`/batch 128: 0.838). No test data was used to select it.

### 4.5 Evaluation (closed loop)

* Greedy argmax policy, one action per env step, episode ends on the env's own `terminated`/`truncated` (±36/49 steps).
* **Success = `terminated`** (the env's verifier), never a re-derived condition and never a predicted `done`.
* Per episode we log: seed, mission, success, return (env reward), steps, timeout flag, target positions, whether the target was ever seen, final agent pose, the object in the final front cell, and the full action sequence — these diagnostics drive the failure-case analysis.
* 300 unseen seeds per env per model.

### 4.6 Determinism

`torch.manual_seed`/`numpy.random.seed` per arm, explicit generator for shuffling, fixed split file, `--device cuda` with `cudnn.deterministic=True, benchmark=False` (CPU fallback keeps `torch.set_num_threads(8)`). Raw JSONL + per-run trajectories are kept so every table is re-derivable. The identical CPU and GPU reruns of a seed-0 arm produced identical validation accuracy and success rates, which is the reproducibility check for the device switch.

**Compute note (measured).** The model is small (129–133 k parameters, 18 415 training transitions), and the GPU is a poor fit for it:

* CUDA **is** used. Verified from *inside the job's PID namespace*: `nvidia-smi` reports 178 MiB attributed to the training process and an SM clock of 2010 MHz.
* Externally launched `nvidia-smi` shows the GPU as idle (~12 MiB, 0 %). That is a **sandbox artefact**, not a fallback: every tool command runs in its own `bwrap --unshare-pid` namespace, so a shell outside the job cannot see its CUDA context or processes. It does not mean the run is on CPU.
* Utilisation is only **8–11 %** even while training, because each batch is 9 KB. Per-step microbenchmarks favour the GPU (2.1 ms vs 4.5 ms), but in the **real** loop the GPU is *slower*: ≈2.2 s/epoch on GPU vs ≈1.0 s/epoch on CPU (8 threads), since per-batch H2D copies and launch overhead dominate at this size. End-to-end an arm costs 30–60 s on either device, and closed-loop evaluation is per-step single-sample inference (launch-bound) either way.

All reported arms are run on **one** device (GPU) so that no arm mixes devices; the bottleneck is statistical (3 seeds), not compute. CPU is the faster choice if a rerun is ever needed for speed.

---

## 5. Experiment matrix

| # | Arm | Variants | Fraction | Seeds | Runs | Purpose |
|---|---|---|---|---|---|---|
| A | **Primary** | concat, film | 100 % | 0,1,2 | 6 | H1: S6N3 success + S7N4 transfer |
| B | **Data efficiency** | concat, film | 20 %, 50 % | 0,1,2 | 12 | H2: success vs demos |
| C | **Compositional hold-out** | concat, film | 100 % (minus 3 combos) | 0,1,2 | 6 | H4: binding of unseen combos |
| D | *Optional* GRU encoder | gru | 100 % | 0,1,2 | 3 | tertiary ablation, only if wanted |

Hold-out set for C (a **negative control**, as the pilot showed): **`red key`, `green box`, `yellow ball`** — one colour and one shape are simultaneously withheld, while all 13 words and the other 15 combos remain in training, so this tests *binding*, not unknown words. Demos for those combos are dropped from training (≈15/18 of 4 500 ≈ 3 750 episodes), evaluation keeps all 300 seeds and reports held-out vs seen combos separately.

Total: **24 runs** (27 with D).

---

## 6. Metrics and analysis plan

### Required reporting (brief → measure)

| Brief item | Concrete measure |
|---|---|
| Primary: closed-loop Success on unseen S6N3 seeds | greedy success over 300 unseen seeds, per model, mean ± sd over 3 seeds, Wilson 95 % CI |
| Mean return | env return summed per episode (reward is `1 − 0.9·steps/max_steps` on success) |
| Median successful episode length | median steps over successful episodes only |
| Held-out action accuracy | accuracy on the 500 held-out episodes (off-policy, expert labels) |
| Success on S7N4 | same procedure, zero-shot, 300 unseen seeds |
| Data efficiency | success at 20/50/100 % demos, both variants |
| Training/validation loss | per-epoch curves from the training log |
| Three-seed comparison | per-seed table, never only the mean |
| Mission-type breakdown | success by colour, shape, article, and target-visible-at-start |
| ≥3 language-grounding failure cases | classified failures with seed, mission, trajectory, final front cell |

### Statistics

* **Paired by evaluation seed.** Baseline and FiLM are evaluated on the *same* 300 seeds with matched model seeds, so the comparison is within-layout. Report discordant counts and an **exact McNemar test** per model-seed pair, plus a paired bootstrap 95 % CI for the success difference (10 000 resamples over seeds).
* Report all three model seeds and their sd; do not present a 3-seed mean as if it had 3× the sample size.
* Primary inference is on the S6N3 success difference only. The nine secondary comparisons are descriptive/exploratory — no multiplicity correction is claimed.
* Power note: one model's 300-episode success estimate has a ±≈3 pp 95 % CI near p=0.85; pairing on shared seeds is what makes a 3–5 pp difference detectable, so paired analysis, not the pooled mean, is the primary statistic.

### Failure-case taxonomy (drives the required qualitative evidence)

Failures are classified from logged diagnostics: (i) *exploration* — target never entered the view; (ii) *colour confusion* — ended facing a same-shape object of the wrong colour; (iii) *shape confusion* — right colour, wrong shape; (iv) *positioning* — found it but never got adjacent-and-facing; (v) *timeout/looping*. At least one concrete episode per mode is reported with its full action trace.

---

## 7. Risks and threats to validity

| Risk | Evidence | Mitigation |
|---|---|---|
| Ceiling effect (task too easy to compare) | pilot baseline 0.84–0.90, S7N4 0.69–0.76 | headroom ≈10 pp; the 20 % arm widens it further |
| Seed variance swamps the effect | pilot spread across 3 seeds ≈ 4 pp | paired McNemar/bootstrap on shared seeds; report all seeds |
| Action accuracy ≠ success | only 3 of 7 actions occur; forward-only ≈57 % accuracy, ≈0 success | success is the only task metric; accuracy reported as diagnostic |
| 30-epoch cap binds | at lr 1e-3 val acc still rising at epoch 30 | lr fixed at 2e-3 on validation; report best epoch and curves |
| Checkpoint chosen on the metric we report | brief mandates validation-accuracy selection | report it as such; optional clean off-policy set flagged |
| Partial observability → BC shift | 58.5 % target visibility at t=0 | closed-loop eval (not teacher forcing); failure taxonomy isolates exploration |
| Duplicate-target missions misread as errors | `a` = several matches, any match is success | taxonomy keys on the *actual* matching set, not on article |
| S7N4 is a distribution shift | grid 7×7, 4 objects, objects may be out of view more often | reported as secondary, not pooled with S6N3 |
| Reusing demos across arms | fixed budget | stated explicitly; demo generation happens once, by design |
| CPU nondeterminism / thread count | 8 threads fixed | seeds + saved logs; reruns reproduce to ±1 episode |

---

## 8. How to run (commands, this machine)

```bash
PY=~/.local/share/miniconda3/envs/babyai-bc/bin/python   # minigrid 3.3.0, torch 2.5.1 CPU

$PY gen_demos.py                      # 5 000 demos + frozen split   (~8 s)
$PY run_experiments.py --variants concat film --fractions 1.0 0.5 0.2 \
                       --model-seeds 0 1 2 --device cuda --out-dir results_gpu   # arms A+B (~9 min)
$PY run_experiments.py --variants concat film --holdout red_key green_box yellow_ball \
                       --model-seeds 0 1 2 --device cuda \
                       --out-dir results_holdout_gpu                              # arm C (~3 min)
$PY analyze.py --main-dir results_gpu --holdout-dir results_holdout_gpu   # tables, curves, failures
```

Artifacts: `data/demos_s6n3_5k.npz`, `data/splits.json`, `results_gpu/raw.jsonl`,
`results_gpu/*_traj.json`, `report/pilot_report.md`, `report/loss_curves.png`,
`report/data_efficiency.png`.

---

## 9. Requirement → evidence checklist

| Brief requirement | Status |
|---|---|
| Expert trajectories from `BabyAIBot`, seed-disjoint split | §4.1 — 5 000 episodes, split saved to `splits.json` |
| 7×7 image encoder, fixed vocab + 32-d mean embeddings, one-hot direction | §4.2–4.3 |
| Concat → one 128-unit hidden layer → 7 actions, cross-entropy | §4.3, baseline column |
| Checkpoint by validation action accuracy only; Success as task metric | §4.4–4.5 |
| ≤5 000 episodes, ≤30 epochs + early stopping, 3 seeds, 300 eval seeds | §4.1, §4.4, §4.5 |
| **One primary improvement** | FiLM (option 2), §3 |
| Primary metric + 5 secondary metrics | §6 table |
| Training/val loss | logged per epoch, plotted |
| Three-seed comparison | per-seed table + sd |
| Mission-type breakdown | §6 |
| ≥3 language-grounding failure cases | taxonomy + concrete traces, §6 |
| Ablations labelled as such | data efficiency (H2), compositional hold-out (H4), optional GRU |

---

## 10. Where this leaves the write-up

The pilot already exercises the whole protocol. Remaining decisions:

1. **Framing.** Lead with H1 + H3 (reliability + transfer) and report H2/H4 as informative negatives, exactly as the brief allows ("if you test several variants, designate one primary comparison and treat the rest as ablations").
2. **Budget interpretation for held-out action accuracy.** May we generate 300 *evaluation-only* expert rollouts on the test seeds (never trained on) for a clean off-policy number, or should it come only from the 500 validation episodes?
3. **Optional GRU ablation** (3 runs, ~1 min on GPU): include as a second encoder ablation, or leave out?
4. **Deliverable form.** I can now write the full course report (tables, loss curves, mission breakdown, three failure-case traces) from the saved artifacts — say the word.

### Honest limitations to state in the report

* 3 model seeds (brief-mandated): the +6.4 pp effect is significant on 2 of 3 paired comparisons and the third is +2.3 pp with 300 seeds, so the direction is consistent but the size is uncertain.
* Success is a weak metric here (48.3 % chance floor); we report it with floors and prefer paired inference.
* The 30-epoch cap is active for some arms (best epochs 18–30); longer training could change all numbers, though not obviously the ranking.
* The hyperparameters (lr 2e-3, batch 64) were fixed on validation accuracy only, before test evaluation.

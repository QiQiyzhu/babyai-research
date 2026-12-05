# Protocol — main-v1

**Status:** frozen before the main-v1 run. The code, config and data manifest
were committed first; the run manifest records that commit. Any later change
must be a new run id (e.g. `main-v2`) and must not overwrite `main-v1`.

## Research question

Can a language-conditioned imitation policy execute unseen instructions more
reliably, or with fewer demonstrations?

## Hypotheses

| # | Hypothesis | Role |
|---|---|---|
| **H1 (primary)** | At the full demonstration budget (100%), FiLM fusion increases closed-loop Success on unseen `BabyAI-GoToLocalS6N3-v0` seeds over the concat baseline. | Primary test |
| H2 | The FiLM advantage is larger at 50% and/or 20% of the demonstrations (data efficiency). | Secondary |
| H3 | The FiLM advantage transfers zero-shot to `BabyAI-GoToLocalS7N4-v0`. | Secondary |
| H4 | FiLM binds withheld colour–shape combinations better than concat. | Ablation / negative control |

The primary comparison is `film` vs `concat`, 100% demos, three model seeds,
300 unseen S6N3 seeds. Everything else is secondary or an ablation and is
labelled as such.

## Data budget and split

Hard cap: **5,000 successful expert episodes**. Allocation:

| purpose | seeds | episodes | transitions | used for |
|---|---|---:|---:|---|
| train pool | 0–4699 | 4,700 | 17,327 | split by environment seed |
| … train | subset of the pool | 4,200 | 15,446 | gradient updates |
| … validation | subset of the pool | 500 | 1,881 | early stopping, validation action accuracy |
| test-expert | 1,000,000–1,000,299 | 300 | 1,099 | test-seed action accuracy only |
| **total** | | **5,000** | **18,426** | |

* The split is by **environment seed**, not by transition. Train and
  validation seeds are disjoint; the test seeds are a disjoint range.
* The 300 test-expert episodes are generated on the closed-loop test seeds and
  are **never** used for training or checkpoint selection.
* The 20%/50%/100% data-efficiency arms are nested prefixes of a **random
  permutation** of the 4,200 training seeds (`train_order`, seed 2026), not
  the lowest-seed prefix.
* The compositional hold-out removes `red key`, `green box`, `yellow ball`
  from training and from the hold-out arms' validation split. It generates no
  new expert episodes.
* S7N4 uses the same 300 test seeds and **no expert data**.

Full accounting and the pilot comparison: [BUDGET.md](BUDGET.md).

## Inputs and model

* Observation: `image` (7,7,3) uint8, scaled per channel by `[10, 5, 2]`;
  `direction` one-hot (4); `mission` tokenised with the training-split
  vocabulary (13 words) and averaged 32-d embeddings.
* Baseline (`concat`): conv 3→16→32→32 (3×3, pad 1, ReLU), flatten
  32·7·7=1568 → 64 → ReLU; concatenate [64 visual, 32 language, 4 direction]
  → 128 ReLU → 7 action logits. 129,031 parameters.
* Modification (`film`): identical stack, but after conv2 and after conv3
  (before ReLU), modulate the feature map:
  `h ← (1+γ)⊙h + β`, `(γ,β)=W·l`, with `W` a 32→64 linear map per site.
  +4,224 parameters, total 133,255.
* The 7-way head is kept as the brief requires. The expert only emits
  left/right/forward; `positioning` and `Success` are verifier-defined.

## Training

* Cross-entropy over 7 actions; Adam, lr 2e-3, batch 64, weight decay 0,
  at most 30 epochs.
* Early stopping on **validation action accuracy**, patience 5, restore the
  best checkpoint. This is the brief's selection rule; validation accuracy is
  not the task metric.
* Model seeds 0, 1, 2, identical for every arm.
* Training device recorded per run (main-v1: CUDA); evaluation on CPU because
  single-sample closed-loop inference is launch-bound at this model size.
  Both devices are recorded in the manifest.

## Evaluation

* Greedy argmax policy, one action per environment step, episode ends on the
  environment's `terminated`/`truncated` (36 steps for S6N3, 49 for S7N4).
* **Success = `terminated`** (the environment verifier); never a re-derived
  condition, never a predicted `done`.
* 300 unseen S6N3 seeds and 300 unseen S7N4 seeds per model.
* Test seeds: `1,000,000–1,000,299`, disjoint from all training/validation
  seeds and never used for model selection.
* Per episode we log seed, mission, success, return, steps, timeout flag,
  target positions, whether the target was ever visible, final pose, final
  front cell and the full action sequence.

## Statistics

* Primary: paired by evaluation seed; exact McNemar (two-sided) per
  model-seed pair; paired bootstrap 95% CI (10,000 resamples over the 300
  shared seeds).
* Three-seed summary: mean ± **sample SD** (ddof=1); seed-level t-based 95% CI
  and p-value (n=3, df=2). This is deliberately conservative: it exposes the
  fact that three seeds do not establish an effect size.
* Secondary comparisons (data efficiency, S7N4, hold-out, mission buckets)
  are descriptive/exploratory; no multiplicity correction is claimed. Report
  all three seeds, never only the mean.
* Mission buckets are per-model rates averaged over the three seeds, not 900
  pooled pseudo-replicates. The 900 episodes are three evaluations of the same
  300 layouts.
* The 300-seed chance floor is reported alongside every Success number.

## Failure evidence

Failures are classified globally, not per colour:

* `exploration` — target never entered the view;
* `positioning` — no object in the front cell at termination (the agent may
  have faced one earlier);
* `colour confusion` — same object type, wrong colour;
* `shape confusion` — same colour, wrong object type;
* `wrong attribute` — both wrong.

`alternating` means the last 8 actions are strictly left/right alternating.
At least one concrete trace per mode is reported, with the last 10 actions.

## Decisions frozen before the run

* FiLM is the single primary modification; the language encoder is held fixed
  so the difference is attributable to the fusion site.
* Hyperparameters were fixed on validation accuracy only, before any test
  evaluation.
* The primary test is 100% S6N3. If the seed-level CI includes 0 and the
  per-seed McNemar is split, the result is reported as directional, not
  established.
* Negative results (H2 inversion, H4 null) are reported, not hidden.

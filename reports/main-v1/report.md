# BabyAI GoToLocal behaviour cloning — main-v1

## Provenance

| field | value |
|---|---|
| run id | `main-v1` |
| created (UTC) | 2026-12-05T09:03:43Z |
| git commit | `e75b3282566ac6c6b3e934ec27bad81df703caae` |
| git dirty (tracked) | False |
| train device | `cuda` (requested `cuda`) |
| eval device | `cpu` (requested `cpu`) |
| python | 3.11.18 |
| torch | 2.5.1+cu121 (CUDA 12.1, cuDNN 90100) |
| minigrid / gymnasium | 3.3.0 / 1.4.0 |
| numpy / pandas / matplotlib | 2.4.6 / 3.1.2 / 3.11.2 |
| CPU | 13th Gen Intel(R) Core(TM) i7-13700H (20 threads) |
| RAM | 15.35 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (7.75 GB, driver 550.163.01) |
| data demos sha256 | `43c2bae6db44872c…` |
| data splits sha256 | `9c23be28437bc2f2…` |
| budget | 5000 total = 4200 train + 500 validation + 300 test-expert |
| eval seed hash (S6N3) | `e6aa62b16fe79d79…` |
| command | `src/run_experiments.py --run-id main-v1 --with-holdout --device cuda --eval-device cpu` |
| analysis revision | see `analysis_manifest.json` |

## Headline

At 100% demos, FiLM reaches 93.3 ± 0.0% vs concat 85.8 ± 7.0% (Δ = +7.6 pp; per-seed Δ = +15.3, +5.7, +1.7; seed-level t p = 0.204). On S7N4 zero-shot the same models give FiLM 85.2% vs concat 71.4% (Δ = +13.8 pp; seed-level p = 0.042). The 300-seed random-3 floor is 48.3%, so absolute Success must be read against that floor. The target is visible at t=0 in 58.5% of S6N3 episodes.

## Protocol summary

`BabyAI-GoToLocalS6N3-v0`; 5,000 successful expert episodes total (4,200 train / 500 validation / 300 test-expert), split by environment seed; test seeds 1,000,000–1,000,299 used only for closed-loop evaluation.  Baseline is the brief's concat model; the single primary modification is FiLM at the conv2/conv3 sites.  Training: Adam lr 2e-3, batch 64, ≤30 epochs, early stopping on validation action accuracy (patience 5), three model seeds.  Success is the environment's `terminated` flag over 300 unseen seeds per model; the S7N4 result is zero-shot.

## Primary metric: S6N3 closed-loop Success (%)

| demo | variant | seed 0 | seed 1 | seed 2 | mean ± SD | best epoch | val acc | test-expert acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 100% | concat | 78.0 | 87.7 | 91.7 | 85.8 ± 7.0 | 19.3 | 87.2 | 86.1 |
| 100% | film | 93.3 | 93.3 | 93.3 | 93.3 ± 0.0 | 25.3 | 95.2 | 94.8 |
| 50% | concat | 83.3 | 79.0 | 82.3 | 81.6 ± 2.3 | 7.3 | 82.5 | 80.7 |
| 50% | film | 81.7 | 77.0 | 85.7 | 81.4 ± 4.3 | 12.0 | 84.1 | 82.1 |
| 20% | concat | 79.0 | 76.7 | 80.0 | 78.6 ± 1.7 | 16.3 | 82.5 | 80.4 |
| 20% | film | 72.0 | 79.0 | 73.3 | 74.8 ± 3.7 | 18.7 | 82.7 | 81.0 |

Δ (pp), same seeds; mean over seeds:

| demo | seed 0 | seed 1 | seed 2 | mean Δ |
|---|---:|---:|---:|---:|
| 100% | +15.3 | +5.7 | +1.7 | +7.56 |
| 50% | -1.7 | -2.0 | +3.3 | -0.11 |
| 20% | -7.0 | +2.3 | -6.7 | -3.78 |

## Paired tests: concat vs FiLM (S6N3)

| demo | model seed | concat | FiLM | Δ (pp) | discordant +/− | McNemar p | paired bootstrap 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100% | 0 | 78.0 | 93.3 | +15.3 | 59/13 | 0.0000 | [+10.3, +20.7] |
| 100% | 1 | 87.7 | 93.3 | +5.7 | 31/14 | 0.0161 | [+1.3, +10.0] |
| 100% | 2 | 91.7 | 93.3 | +1.7 | 22/17 | 0.5224 | [-2.3, +5.7] |
| 50% | 0 | 83.3 | 81.7 | -1.7 | 22/27 | 0.5682 | [-6.3, +3.0] |
| 50% | 1 | 79.0 | 77.0 | -2.0 | 17/23 | 0.4296 | [-6.0, +2.0] |
| 50% | 2 | 82.3 | 85.7 | +3.3 | 37/27 | 0.2604 | [-1.7, +8.7] |
| 20% | 0 | 79.0 | 72.0 | -7.0 | 30/51 | 0.0257 | [-12.7, -1.3] |
| 20% | 1 | 76.7 | 79.0 | +2.3 | 41/34 | 0.4887 | [-3.3, +8.0] |
| 20% | 2 | 80.0 | 73.3 | -6.7 | 29/49 | 0.0308 | [-12.3, -1.0] |

The final rows are the seed-level summary (n=3, t-based):

| demo | mean Δ (pp) | SD across seeds | 95% CI | t-test p |
|---|---:|---:|---:|---:|
| 100% | +7.56 | 7.03 | [-9.90, +25.01] | 0.204 |
| 50% | -0.11 | 2.99 | [-7.53, +7.31] | 0.954 |
| 20% | -3.78 | 5.30 | [-16.93, +9.38] | 0.342 |

## S7N4 zero-shot Success (%)

| demo | variant | seed 0 | seed 1 | seed 2 | mean ± SD |
|---|---|---:|---:|---:|---:|
| 100% | concat | 66.3 | 72.0 | 76.0 | 71.4 ± 4.9 |
| 100% | film | 82.3 | 89.3 | 84.0 | 85.2 ± 3.7 |
| 50% | concat | 66.3 | 62.0 | 64.3 | 64.2 ± 2.2 |
| 50% | film | 55.7 | 66.0 | 66.3 | 62.7 ± 6.1 |
| 20% | concat | 67.3 | 59.0 | 63.3 | 63.2 ± 4.2 |
| 20% | film | 47.0 | 61.7 | 51.7 | 53.4 ± 7.5 |

Paired S7N4 at 100% demos:

| model seed | concat | FiLM | Δ (pp) | discordant +/− | McNemar p | bootstrap 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 66.3 | 82.3 | +16.0 | 73/25 | 0.0000 | [+9.7, +22.3] |
| 1 | 72.0 | 89.3 | +17.3 | 69/17 | 0.0000 | [+11.7, +23.0] |
| 2 | 76.0 | 84.0 | +8.0 | 47/23 | 0.0056 | [+2.7, +13.3] |

S7N4 seed-level: mean Δ = +13.78 pp, 95% CI [+1.24, +26.32], p = 0.042.

## Secondary metrics at 100% demos (900 S6N3 episodes)

| variant | Success % | mean return | median successful length | mean episode length | timeouts | val action acc | test-expert action acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| concat | 85.8 | 0.7536 | 4 | 9.29 | 128/900 | 87.2 | 86.1 |
| film | 93.3 | 0.8416 | 4 | 6.07 | 60/900 | 95.2 | 94.8 |

## Mission-type breakdown (100% demos)

Mission buckets are per-model rates, then mean ± SD over three seeds (not 900 pooled pseudo-replicates):

| bucket | n / seed | concat | FiLM |
|---|---:|---:|---:|
| article:the | 274 | 84.7 ± 7.3 | 92.9 ± 0.2 |
| article:a | 26 | 97.4 ± 4.4 | 97.4 ± 2.2 |
| obj:key | 114 | 84.8 ± 5.3 | 91.2 ± 0.0 |
| obj:ball | 93 | 84.6 ± 9.4 | 96.4 ± 2.2 |
| obj:box | 93 | 88.2 ± 7.4 | 92.8 ± 2.2 |
| color:blue | 46 | 79.7 ± 3.3 | 91.3 ± 2.2 |
| color:green | 51 | 88.9 ± 6.9 | 94.8 ± 1.1 |
| color:grey | 54 | 87.7 ± 9.3 | 95.7 ± 3.9 |
| color:purple | 48 | 82.6 ± 10.3 | 91.0 ± 3.2 |
| color:red | 50 | 86.7 ± 4.2 | 96.7 ± 2.3 |
| color:yellow | 51 | 88.2 ± 9.0 | 90.2 ± 3.9 |

| variant | seen at least once (n) | success | never seen (n) | success |
|---|---:|---:|---:|---:|
| concat | 895 | 86.3 | 5 | 0.0 |
| film | 883 | 95.1 | 17 | 0.0 |

## Failure analysis (100% demos)

Failures are episodes that do not terminate successfully within the 36-step limit. `positioning` = no object in the front cell at termination; `exploration` = target never entered the view; `colour`/`shape` = same shape/colour but wrong attribute. `alternating` = the last 8 actions are strictly left/right alternating.

| variant | failures / episodes | timeouts | alternating | positioning | exploration | colour | shape | wrong attribute |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| concat | 128/900 | 128 | 73 (57%) | 51 | 5 | 23 | 7 | 42 |
| film | 60/900 | 60 | 49 (82%) | 23 | 17 | 12 | 2 | 6 |

Representative FiLM failure traces (5 shown):

| mode | seed | mission | steps | last 10 actions | final front cell |
|---|---:|---|---:|---|---|
| positioning | 1000082 (model 0) | go to the grey box | 36 | [1, 1, 1, 1, 1, 1, 1, 1, 1, 1] | None |
| exploration | 1000086 (model 0) | go to the red box | 36 | [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] | None |
| colour confusion | 1000015 (model 0) | go to the grey ball | 36 | [2, 2, 2, 2, 2, 2, 2, 2, 2, 2] | ['ball', 'purple'] |
| shape confusion | 1000107 (model 0) | go to the purple box | 36 | [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] | ['key', 'purple'] |
| wrong attribute | 1000140 (model 0) | go to the grey box | 36 | [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] | ['ball', 'purple'] |

## Compositional hold-out (%)

Withheld combinations: green_box, red_key, yellow_ball. Hold-out arms use a validation split that excludes these combinations, so early stopping does not see their labels.

| variant | seed | train eps | val eps | all | seen (n) | held-out (n) |
|---|---:|---:|---:|---:|---:|---:|
| concat | 0 | 3505 | 406 | 87.3 | 88.3 (264) | **80.6** (36) |
| concat | 1 | 3505 | 406 | 85.3 | 85.2 (264) | **86.1** (36) |
| concat | 2 | 3505 | 406 | 81.3 | 80.3 (264) | **88.9** (36) |
| film | 0 | 3505 | 406 | 88.7 | 89.4 (264) | **83.3** (36) |
| film | 1 | 3505 | 406 | 89.7 | 89.8 (264) | **88.9** (36) |
| film | 2 | 3505 | 406 | 89.7 | 90.2 (264) | **86.1** (36) |

Held-out vs seen (mean over seeds): concat 85.2% vs 84.6%; FiLM 86.1% vs 89.8%. The FiLM held-out gap is -3.7 pp; with n=36 the interval is roughly ±10 pp, so H4 is not supported.

## Data efficiency

| variant | demo | Success % (mean ± SD) |
|---|---:|---:|
| concat | 20% | 78.6 ± 1.7 |
| concat | 50% | 81.6 ± 2.3 |
| concat | 100% | 85.8 ± 7.0 |
| film | 20% | 74.8 ± 3.7 |
| film | 50% | 81.4 ± 4.3 |
| film | 100% | 93.3 ± 0.0 |

The 20/50/100% subsets are nested prefixes of a random permutation of the 4,200 training seeds (`train_order`), not the first N seeds.

## Findings

**H1 (primary).** At 100% demos FiLM is 93.3% vs concat 85.8% (Δ = +7.6 pp; per-seed McNemar p = 0.000, 0.016, 0.522; 2/3 below 0.05). The seed-level 95% CI is [-9.90, +25.01] and the t-test p is 0.204, so the direction is consistent but the effect size is not established with three seeds.

**H2 (data efficiency).** At 20% FiLM is -3.8 pp (per-seed -7.0, +2.3, -6.7; 2/3 negative and significant); at 50% it is -0.1 pp (per-seed -1.7, -2.0, +3.3). The predicted low-data advantage is absent, and the 20% arm is inverted.

**H3 (S7N4 transfer).** 85.2% vs 71.4% (Δ = +13.8 pp; 3/3 per-seed McNemar below 0.05; seed-level 95% CI [+1.24, +26.32], p = 0.042). This is the strongest result in the study.

**H4 (compositional hold-out).** Held-out vs seen combos: concat 85.2% vs 84.6%; FiLM 86.1% vs 89.8%. The FiLM gap is -3.7 pp with n=36 held-out episodes per arm; H4 is not supported, and the comparison is underpowered.

**Secondary metrics.** Median successful length is 4 steps for both variants; mean return 0.754 → 0.842; timeouts 128 → 60 of 900; test-expert action accuracy 86.1% → 94.8%.

**Failure structure.** FiLM has 60/900 failures vs concat 128/900. Wrong-attribute failures fall from 42 to 6; 49/60 (82%) of FiLM failures end in an 8-step left/right alternation. The residual failure is control/looping, not attribute binding.

**Data efficiency.** FiLM: 74.8% (3.7) / 81.4% (4.3) / 93.3% (0.0); concat: 78.6% (1.7) / 81.6% (2.3) / 85.8% (7.0) (mean ± sample SD at 20% / 50% / 100%). The FiLM advantage appears only at 100%; at 20% it is negative.

## Figures

- [loss_curves.png](loss_curves.png)
- [data_efficiency.png](data_efficiency.png)

## Limitations

- **Three seeds.** The H1 seed-level 95% CI includes 0 even though 2/3 per-seed McNemar tests are significant. H1 is directional, not an established effect size.
- **Capacity confound.** FiLM adds 4,224 parameters (+3.3%). No parameter-matched concat control was run, so the effect cannot be attributed to multiplicative conditioning rather than extra capacity.
- **Underpowered hold-out.** The compositional hold-out has 36 held-out episodes per arm (about ±10 pp at p≈0.9). H4 is not supported, but the test cannot rule out a small effect.
- **Scope.** One task family, one 7×7 ego-view, a 13-word vocabulary, no paraphrases or unseen words; the claims are about GoToLocal S6N3/S7N4 with this architecture.
- **Chance floor.** Uniform random over the three expert actions already succeeds 48.3%; absolute Success is not task competence.
- **Checkpoint selection.** Early stopping is on validation action accuracy, not Success; one FiLM seed reaches best epoch 30 (cap binding), and success-vs-epoch was not measured.
- **Devices.** Training on CUDA, evaluation on CPU; cuDNN deterministic mode is set but bitwise reproducibility across GPUs is not guaranteed.
- **Identical FiLM count.** All three FiLM seeds succeed on 280/300 seeds; the failure sets differ (pairwise Jaccard 0.18–0.29), so this is a count coincidence, not a duplicated evaluation.


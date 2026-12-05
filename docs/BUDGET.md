# Budget accounting — main-v1

Hard cap from the brief: **generate at most 5,000 successful expert episodes**.
main-v1 generates exactly 5,000.

## Every expert episode

| purpose | seed range | episodes | transitions | used for |
|---|---|---:|---:|---|
| train | subset of 0–4699 | 4,200 | 15,446 | gradient updates |
| validation | subset of 0–4699 | 500 | 1,881 | early stopping / validation action accuracy |
| test-expert | 1,000,000–1,000,299 | 300 | 1,099 | test-seed action accuracy only |
| **total** | | **5,000** | **18,426** | |

The train and validation rows partition a single 4,700-episode pool generated
from seeds 0–4699 (17,327 transitions). The test-expert episodes are generated
separately on the 300 closed-loop test seeds.

## What is *not* generated

| analysis | extra expert episodes | why |
|---|---:|---|
| 20% / 50% data-efficiency arms | 0 | nested subsets of the 4,200 training episodes (840 / 2,100) |
| compositional hold-out arms | 0 | subset of the 4,200 training episodes with 3 colour–shape combos removed |
| S7N4 zero-shot | 0 | closed-loop evaluation only; no expert labels needed |
| S6N3 / S7N4 test evaluation | 0 | 300 + 300 policy rollouts per model; no expert labels |

### Subsets of the frozen training pool (no new expert episodes)

| analysis | train episodes | transitions | validation episodes |
|---|---:|---:|---:|
| 20% data efficiency | 840 | 3,053 | 500 |
| 50% data efficiency | 2,100 | 7,655 | 500 |
| compositional hold-out | 3,505 | 12,864 | 406 (withheld combos removed) |

The hold-out validation set is filtered to exclude the three withheld
combinations so that early stopping does not see their labels; this is a
subset of the 500 validation episodes, not extra data.

## Generated episodes vs evaluation episodes

These are different budgets and must not be conflated:

* **Expert episodes generated:** 5,000 (the cap).
* **Closed-loop evaluation episodes:** 24 arms × (300 S6N3 + 300 S7N4) =
  **14,400**. These are policy rollouts, not expert demonstrations.
* **Test-expert episodes:** 300, one per test seed, used only to compute
  off-policy action accuracy on the test seeds.

## Why 4,200 training episodes?

The 5,000 cap has to cover the validation set (needed for early stopping and
for an honest validation number) and the test-expert set (needed for a clean
off-policy action accuracy that is not biased by checkpoint selection).
4,200 training episodes is 84% of the cap and yields 15,446 transitions —
enough for this 129k-parameter model, while keeping both held-out sets
credible:

* validation: 500 episodes (10.6% of the pool);
* test-expert: 300 episodes, exactly one per closed-loop test seed.

## Difference from pilot-v1

The pilot generated 5,000 demonstration episodes **plus** 300 test-expert
episodes = 5,300 expert episodes, i.e. 300 over the cap. It also used all
5,000 for train+val (4,500/500). main-v1 fixes this by moving 300 episodes
from the training pool to the test-expert allocation:

| | pilot-v1 | main-v1 |
|---|---:|---:|
| train | 4,500 | 4,200 |
| validation | 500 | 500 |
| test-expert | 300 | 300 |
| **total expert** | **5,300** | **5,000** |

The pilot's raw records are kept in [runs/pilot-v1](../runs/pilot-v1/README.md);
they are not budget compliant and are not used for the main conclusions.

## Where the numbers live

* `data/main-v1/data_manifest.json` — file hashes, episode/transition counts,
  action distribution, vocabulary, OOV check.
* `data/main-v1/splits.json` — train/validation/test seed lists, random
  `train_order`, budget block.
* `runs/main-v1/manifest.json` — budget block copied from the split, data
  hashes, evaluation seed hashes.
* Each `raw.jsonl` record — `n_train_episodes`, `n_train_transitions`,
  `n_val_episodes`, `n_val_transitions`, `n_test_expert_episodes`,
  `n_test_expert_transitions`.

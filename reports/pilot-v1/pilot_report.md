# Pilot results

## Primary + data efficiency: S6N3 closed-loop success (300 unseen seeds)

| variant | frac | seed 0 | seed 1 | seed 2 | mean ± sd | best epoch | held-out acc |
|---|---|---|---|---|---|---|
| concat | 100% | 84.0 | 88.3 | 85.7 | 86.0 ± 1.8 | 22.0 | 88.0 |
| concat | 50% | 80.0 | 81.7 | 78.7 | 80.1 ± 1.2 | 12.7 | 82.2 |
| concat | 20% | 76.0 | 78.3 | 79.0 | 77.8 ± 1.3 | 15.7 | 81.5 |
| film | 100% | 93.0 | 90.7 | 93.7 | 92.4 ± 1.3 | 23.0 | 92.5 |
| film | 50% | 83.0 | 80.7 | 82.0 | 81.9 ± 1.0 | 23.0 | 86.1 |
| film | 20% | 76.7 | 69.7 | 80.0 | 75.4 ± 4.3 | 24.3 | 81.1 |

## Zero-shot transfer to S7N4

| variant | frac | seed 0 | seed 1 | seed 2 | mean ± sd | best epoch | held-out acc |
|---|---|---|---|---|---|---|
| concat | 100% | 68.7 | 76.3 | 75.7 | 73.6 ± 3.5 | 22.0 | 88.0 |
| concat | 50% | 67.3 | 67.0 | 64.3 | 66.2 ± 1.3 | 12.7 | 82.2 |
| concat | 20% | 62.7 | 61.3 | 55.7 | 59.9 ± 3.0 | 15.7 | 81.5 |
| film | 100% | 85.3 | 82.7 | 77.0 | 81.7 ± 3.5 | 23.0 | 92.5 |
| film | 50% | 68.7 | 68.0 | 68.0 | 68.2 ± 0.3 | 23.0 | 86.1 |
| film | 20% | 56.3 | 56.7 | 62.7 | 58.6 ± 2.9 | 24.3 | 81.1 |

## Paired baseline vs FiLM on the shared 300 S6N3 seeds

| frac | model seed | concat % | FiLM % | Δ (pp) | discordant +/− | McNemar p |
|---|---|---|---|---|---|---|
| 20% | 0 | 76.0 | 76.7 | +0.7 | 40/38 | 0.910 |
| 20% | 1 | 78.3 | 69.7 | -8.7 | 23/49 | 0.003 |
| 20% | 2 | 79.0 | 80.0 | +1.0 | 32/29 | 0.798 |
| 50% | 0 | 80.0 | 83.0 | +3.0 | 40/31 | 0.342 |
| 50% | 1 | 81.7 | 80.7 | -1.0 | 35/38 | 0.815 |
| 50% | 2 | 78.7 | 82.0 | +3.3 | 38/28 | 0.268 |
| 100% | 0 | 84.0 | 93.0 | +9.0 | 41/14 | 0.000 |
| 100% | 1 | 88.3 | 90.7 | +2.3 | 28/21 | 0.392 |
| 100% | 2 | 85.7 | 93.7 | +8.0 | 40/16 | 0.002 |

## Mission-type breakdown — FiLM, 100% demos (900 episodes over 3 seeds)

| bucket | n | success % |
|---|---|---|
| article:a | 78 | 98.7 |
| article:the | 822 | 91.8 |
| color:blue | 138 | 89.9 |
| color:green | 153 | 94.8 |
| color:grey | 162 | 96.9 |
| color:purple | 144 | 86.1 |
| color:red | 150 | 94.7 |
| color:yellow | 153 | 91.5 |
| obj:ball | 279 | 92.5 |
| obj:box | 279 | 92.8 |
| obj:key | 342 | 92.1 |
| target_seen_any:False | 11 | 0.0 |
| target_seen_any:True | 889 | 93.6 |

## Mission-type breakdown — baseline, 100% demos (900 episodes)

| bucket | n | success % |
|---|---|---|
| article:a | 78 | 97.4 |
| article:the | 822 | 84.9 |
| color:blue | 138 | 83.3 |
| color:green | 153 | 92.8 |
| color:grey | 162 | 82.1 |
| color:purple | 144 | 81.9 |
| color:red | 150 | 88.7 |
| color:yellow | 153 | 86.9 |
| obj:ball | 279 | 88.5 |
| obj:box | 279 | 90.7 |
| obj:key | 342 | 80.1 |
| target_seen_any:False | 12 | 0.0 |
| target_seen_any:True | 888 | 87.2 |

## Language-grounding failure modes (FiLM, 100% demos, 900 episodes)

Failures are always timeouts (the env only terminates on success). 68 failures / 900 episodes; 58 (85 %) end in a left/right alternation cycle (the expert never produces one).
| failure mode | episodes (of 900) | example |
|---|---|---|
| positioning: never faced an object | 35 | seed 1000008 (model 0): "go to the red ball", 36 steps, actions [2, 0, 1, 0, 1, 0, 1, 0, 1, 0]…, front cell None |
| exploration: target never in view | 11 | seed 1000086 (model 0): "go to the red box", 36 steps, actions [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]…, front cell None |
| wrong attribute entirely (faced yellow ball) | 3 | seed 1000059 (model 0): "go to the purple key", 36 steps, actions [1, 2, 2, 1, 1, 0, 1, 0, 1, 0]…, front cell ['ball', 'yellow'] |
| shape confusion (purple: faced key not box) | 2 | seed 1000107 (model 0): "go to the purple box", 36 steps, actions [2, 2, 0, 1, 0, 1, 0, 1, 0, 1]…, front cell ['key', 'purple'] |
| colour confusion (faced grey key not yellow key) | 2 | seed 1000253 (model 1): "go to the yellow key", 36 steps, actions [0, 2, 1, 0, 1, 0, 1, 0, 1, 0]…, front cell ['key', 'grey'] |

## Compositional hold-out ablation

| variant | seed | train eps | S6N3 success % |
|---|---|---|---|
| concat | 0 | 3750 | 86.0 |
| concat | 1 | 3750 | 84.3 |
| concat | 2 | 3750 | 85.0 |
| film | 0 | 3750 | 90.3 |
| film | 1 | 3750 | 92.3 |
| film | 2 | 3750 | 94.7 |

### Success on withheld vs seen colour-shape combos

| variant | seed | train eps | seen combos % (n) | **held-out combos % (n)** | all % |
|---|---|---|---|---|---|
| concat | 0 | 3750 | 86.4 (264) | **83.3 (36)** | 86.0 (300) |
| concat | 1 | 3750 | 83.7 (264) | **88.9 (36)** | 84.3 (300) |
| concat | 2 | 3750 | 85.2 (264) | **83.3 (36)** | 85.0 (300) |
| film | 0 | 3750 | 90.2 (264) | **91.7 (36)** | 90.3 (300) |
| film | 1 | 3750 | 92.8 (264) | **88.9 (36)** | 92.3 (300) |
| film | 2 | 3750 | 94.7 (264) | **94.4 (36)** | 94.7 (300) |

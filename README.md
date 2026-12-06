# BabyAI research — V1–V4 reproducibility archive

**When Does FiLM Help? Data Efficiency and Compositional Generalization in BabyAI**

AIAA 4220 Project 3, Track 2. This is a private working copy of the team project, assembled from the original ZIP, the V2 local training archive and the actual V2–V4 cloud experiment output. It is not a new experiment run. The two original local Git commits are preserved; the original snapshot commit was reconstructed from the supplied ZIP and is not the upstream repository's commit history. No upstream repository changes were made.

## Quick navigation

| Stage | Code | Recorded results |
|---|---|---|
| V1 prescribed baseline and FiLM | `src/`, `configs/`, `env/` | `runs/main-v1/`, `reports/main-v1/`; historical `pilot-v1` separately preserved |
| V2 augmentation, sampling, extended tests | `v2/`, `run_real_experiments.sh` | [review](reports/v2-live-verified/BabyAI_main_v2_live_review_zh.md), `runs/main-v2-*`, `runs/live-full/` |
| V3 strict geometry, grounding, memory and recovery | `v3/`, `run_followup.sh` | [review](reports/v3-verified/review_zh.md), `runs/v3-*` |
| V4 parameter-matched Attention and strict extension | `v4/`, `run_v4.sh` | `runs/v4-full/`, [verified metrics](deliverables/final/v4_verified_metrics.csv) |

Final [presentation PDF](deliverables/final/BabyAI_Final_Presentation.pdf), editable PPTX, Chinese team guide, bilingual technical documents, recorded-trace demo, and V4 audit are in [`deliverables/final/`](deliverables/final/).

## Evidence and scope

- Frozen expert dataset: 5,000 episodes; historical pilot/recon calls are separately disclosed in [`docs/BUDGET.md`](docs/BUDGET.md). Do not interpret zero new expert calls as zero historical excess. Newer variants reuse existing data.
- V2: 114 trained models, 282,600 formal rollouts. V3: 105 trained models, 299,700 formal rollouts plus 43,200 development calibrations. V4: 135 trained models, 148,500 formal rollouts. Totals exclude smoke tests and earlier pilots. Repeated maps across models are not independent training replications.
- Primary course comparison remains Concat vs FiLM on prescribed GoToLocal; Attention is an alternative fusion control. Augmentation, auxiliary grounding, temporal GRU, and hybrid/sequence controllers are separately reported. Approval of extra changes and interpretation of the historical budget are not implied. V3 strict geometry uses 2,746 training episodes; V4 strict OOD reuses V3's maps. Do not merge results from differing protocols.
- All cloud result archives were expanded at their original paths, including episode JSONL, summary, configs and training records. Recorded paths on ECS are retained as provenance, not asserted to exist locally. Source archive hashes: [`docs/ARCHIVE_SOURCES.json`](docs/ARCHIVE_SOURCES.json).
- **Checkpoint status:** all 114 V2 formal weights are included. The 105 V3 and 135 V4 formal weights were not present in the downloaded results archives and remain to be exported from ECS; their original paths and SHA-256 hashes are recorded. Earlier original V1 weights/ignored trajectory files were not present in the original ZIP. The full numerical result records are included. Do not claim all weights are archived until the missing files have been recovered and checked.

## Reproduction / installation

See the original [V1 README](docs/README_MAIN_V1.md), [V2 guide](START_REAL_EXPERIMENTS_ZH.md), [V3 guide](START_V3_ZH.md), [V4 guide](START_V4_ZH.md), and `env/`. Historical guides refer to stages at the time they were written; completion states are now recorded in the final status files. Use official MiniGrid 3.3.0 and Gymnasium 1.4.0 for the cloud protocols and the appropriate CPU/GPU PyTorch version recorded in each manifest. Do not overwrite historical run directories or regenerate expert data. Test in a separate checkout/output directory; the included results are archival. Use the relevant `smoke` mode before fresh evaluation and ensure required weights are present. For V3/V4 weights run `python tools/export_cloud_checkpoints.py --root /root/projects/babyai-live/babyai-real-experiments` on the completed ECS project, then extract the resulting ZIP at this repository root and verify its hashes. No credentials should be committed. Keep the repository private until both teammates authorize sharing and course requirements are met.

# pilot-v1 (historical)

This directory keeps the pilot's raw records after the project was
restructured. The pilot was a 24-arm run (18 main + 6 compositional hold-out)
that exercised the full protocol before the budget and record fixes.

| property | value |
|---|---|
| arms | 24 (18 main + 6 hold-out) |
| expert episodes | **5,300** (5,000 train/val demos + 300 test-expert) — **300 over the 5,000 cap** |
| device in raw records | `cpu` (all 24) |
| git commit at run time | none recorded (the directory was not a git repository) |
| report | [../../reports/pilot-v1/pilot_report.md](../../reports/pilot-v1/pilot_report.md) |
| artifacts | [../../archive/pilot-v1/](../../archive/pilot-v1/) (gitignored; old data/results) |

## Files

* [manifest.json](manifest.json) — post-hoc provenance note, hashes, budget.
* [raw_main.jsonl](raw_main.jsonl) — 18 main arms.
* [raw_holdout.jsonl](raw_holdout.jsonl) — 6 hold-out arms.
* [artifact_hashes.txt](artifact_hashes.txt) — sha256 of the old data/results
  before archival.

## Why it is not the main result

* It exceeds the 5,000-episode budget by 300.
* It has no code commit or environment lock; the device records say CPU while
  the plan text claimed GPU.
* The failure table in the report is truncated to the top five
  colour-specific buckets (53/68 failures).
* The 20%/50% data-efficiency arms used seed-sorted prefixes, not random
  subsets.

`main-v1` fixes all of these. The pilot is kept only so the change is
auditable; do not use its numbers as the main conclusion.

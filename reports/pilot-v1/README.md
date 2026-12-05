# Pilot report (historical)

`pilot_report.md` is the pilot's auto-generated report. It is kept for
history, not as the main result.

Known caveats:

* **Budget:** the pilot generated 5,300 expert episodes (5,000 demos + 300
  test-expert), 300 over the 5,000 cap.
* **Device:** all 24 raw records say `device=cpu`, although the pilot plan
  text described GPU runs.
* **Failure table:** it lists only the five largest colour-specific buckets,
  which sum to 53 of 68 failures; the aggregated counts are in the parent
  pilot manifest.
* **Data-efficiency subsets:** seed-sorted prefixes, not random draws.
* **Provenance:** no code commit and no environment lock at run time.

The budget-compliant, fully recorded run and its report are in
[../main-v1/](../main-v1/). Post-hoc pilot provenance:
[../../runs/pilot-v1/manifest.json](../../runs/pilot-v1/manifest.json).

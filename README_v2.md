# PARC v2.0 — revision code and results

Adds to v1.4 (all v1.4 files unchanged):

- `src/schemes_rev.py` — revised implementations: disc-completion paging, C_U parameter,
  PARC modes (learned / rw / hybrid), network-side model for desynchronisation, per-cycle
  calibration logging. Reproduces v1.4 PARC/PARC-H exactly when no completion round fires
  (`python src/verify.py results_v1.4/hybrid_results.json`).
- `src/run_revision.py <seed> <out>` — single-pass, fully paired run of every scheme,
  cost-ratio sweep and desynchronisation (seeds 0-3).
- `src/run_sensitivity.py`, `src/run_regularity.py` — Section 9.2 and 9.3 experiments.
- `src/analyse_rev.py results` — subscriber-level statistics -> `results/revision_stats.json`
  (source of every number in Sections 6-9 of the revised paper).
- `src/figures_rev.py results` — Figures 2-5.

Note: the runner scripts import from the working directory; run them from `src/`.

# PARC — Adaptive Predictive Location Updating in Mobile Computing Networks

Simulation code and results for the paper
**"Exploiting Subscriber Mobility Regularity for Adaptive Location Updating in Mobile Computing Networks"**.

This repository contains everything needed to reproduce every number, table and figure in the
paper. No result reported in the paper was produced by any other means.

---

## What this is

Location management trades the signalling cost of **location updates** against the cost of
**paging**. Four dynamic update strategies dominate the literature — time-based, distance-based,
movement-based and profile-based — and each commits to a single scalar trigger with a threshold
that must be provisioned in advance.

This code implements all four, plus two proposed algorithms:

| Scheme | Description |
|---|---|
| `run_TB` | Time-based — update every *T* time units |
| `run_DB` | Distance-based — update at *D* cells from last report |
| `run_MB` | Movement-based — update after *M* cell crossings |
| `run_PB` | Profile-based — update on departure from time-of-day profile |
| `run_PARC` | **Proposed.** Shared predictive model, online radius selection, membership guarantee |
| `run_PARC(..., rw_kernels=…)` | **PARC-H.** Hybrid: selects between learned and random-walk models by predicted cost rate |

Cost model: `C_total = C_U · N_update + C_P · N_polled`, with `C_U = 10`, `C_P = 1`.

## Headline results

Over **560 paired per-subscriber observations** (4 seeds × 20 subscribers × 7 CMR points):

| Comparison | Cost reduction | Wilcoxon p | Cohen's d_z |
|---|---|---|---|
| PARC vs time-based | 53.84% | 2.0 × 10⁻⁹³ | 1.12 |
| PARC vs movement-based | 22.55% | 1.5 × 10⁻⁴⁸ | 0.61 |
| PARC vs profile-based | 73.95% | 1.0 × 10⁻⁹² | 0.69 |
| PARC vs distance-based (global) | 5.21% | **0.32 — not significant** | 0.24 |
| **PARC-H vs PARC** | 4.74% | 1.4 × 10⁻⁴³ | 0.66 |
| **PARC-H vs distance-based (global)** | **18.14%** | **1.3 × 10⁻³⁰** | 0.45 |
| **PARC-H vs distance-based (oracle)** | 0.63% | **0.21 — indistinguishable** | −0.24 |

**Read rows four and seven together.** Plain PARC does *not* significantly outperform a correctly
tuned distance-based scheme — reported in the paper as a substantive negative result, consistent
with the classical optimality theory for distance-based tracking. The hybrid PARC-H closes that
gap: it beats a globally provisioned distance-based scheme by 18.14%, and it *matches* a
distance-based scheme re-tuned at every operating point, while doing no tuning of its own.
Matching an oracle comparator is the honest claim here — not beating it.

For routine (commute-like) subscribers PARC-H improves on oracle-tuned baselines by between 27%
and 36% across CMR 0.1 to 2. Both PARC and PARC-H achieve a **zero paging-miss rate** across all
560 observations.

## Fairness protocol

Three provisions guard against an inflated result, and reviewers are invited to check them:

1. **Fully paired.** All schemes see identical mobility traces and identical call-arrival traces
   for a given subscriber and seed.
2. **Baselines tuned to their own optimum.** Every classical scheme is grid-searched at every
   operating point. The comparison is against the best configuration of each, not a default.
3. **Dual framing.** *Framing A* re-tunes baselines at every CMR (an oracle no network can
   realise). *Framing B* gives one globally fitted parameter, as parameters are actually
   provisioned. Both are reported.

PARC and PARC-H receive no reciprocal advantage: one fixed configuration across every operating
point and mobility class, never tuned per CMR.

---

## Reproducing the results

```bash
pip install -r requirements.txt
```

### Main results (Tables 3–7, Figures 2–4)

Runs are split by seed and CMR range to keep individual invocations short:

```bash
cd src
for s in 0 1 2 3; do
  python run_full.py 20 $s lo      # CMR 0.1, 0.25, 0.5
  python run_full.py 20 $s hi      # CMR 1, 2, 4, 8
done
python -c "
import json,glob
rows=[]
for f in sorted(glob.glob('part_*.json')): rows+=json.load(open(f))
json.dump(rows,open('full_results.json','w'))
print('merged',len(rows),'records')"
python analyse.py
```

Expect roughly 25–30 minutes total on a modern CPU.

### Hybrid results (Tables 8–10)

`run_hybrid.py` regenerates the **identical** subscriber population and call traces by replaying
the same RNG draw order, so hybrid results are paired with the main results at per-subscriber level.

```bash
for s in 0 1 2 3; do
  python run_hybrid.py 20 $s lo
  python run_hybrid.py 20 $s hi
done
```

### Architecture figure

```bash
python arch.py        # writes fig0_arch.png
```

---

## Layout

```
src/
  engine.py        hex topology, mobility models, paging cost, belief propagation
  schemes.py       the six schemes and the shared cost model
  run_full.py      main experiment with per-CMR baseline tuning
  run_hybrid.py    PARC-H under the identical protocol
  analyse.py       aggregation, paired statistics, figures
  arch.py          architecture diagram
results/
  full_results.json    560 per-subscriber records, all schemes, all parameters
  hybrid_results.json  560 per-subscriber records, PARC and PARC-H
  summary.json         aggregated tables
figures/           all figures as published
```

## Simulation parameters

| Parameter | Value |
|---|---|
| Topology | Hexagonal mesh, axial coordinates, ring radius 6 (127 cells) |
| Cell residence time | Gamma, shape 2, mean normalised to 1 |
| Call arrivals | Poisson, CMR ∈ {0.1, 0.25, 0.5, 1, 2, 4, 8} |
| Mobility models | Random Walk; Gauss-Markov (α = 0.75); Activity (24-slot commute, 15% noise) |
| Population mix | Approximately equal thirds |
| Training window | 960 time units per subscriber |
| Evaluation window | 240 time units, disjoint from training |
| Paging | Probability-ordered, ≤ 3 rounds, blanket page on miss |
| Seeds | 4 (RNG seeded at `2000 + seed`) |

## Known limitations

Stated in the paper and repeated here so they are not discovered by surprise:

- **Synthetic mobility.** No measured call detail records. The Activity model imposes a regularity
  real commuters only approximate, so every routine-mobility figure is an **upper bound**.
- **Single cost ratio.** All results at `C_U/C_P = 10`. Scheme ranking at other ratios is not established.
- **High-CMR regime.** PARC-H remains behind an oracle-tuned distance-based scheme for unstructured
  mobility at CMR 8 (54.7% for random walk, 46.0% for Gauss-Markov). The cause is structural: at
  that call rate the optimal policy is to update on essentially every crossing, the registration
  cycle collapses to a single step, and no belief model has anything left to sharpen while the
  synchronisation overhead becomes pure loss. A deployment would disable the predictive path above
  a CMR of roughly four.
- **Implicit registration not modelled.** Would reduce measured update cost for every scheme,
  disproportionately at high CMR.
- **Perfect model sharing assumed.** Divergence under loss or delayed resync would weaken the
  zero-miss guarantee.

## Changelog

**v1.4** — Corrected the registration-radius selector. It previously used the *occupancy*
probability `P[inside disc at step k]` as a survival probability. These differ, because a walk may
leave a disc and return; the discrepancy grows with radius, which biased selection systematically
toward small radii. Replaced with an absorbing-state first-exit computation, so the mass remaining
in the transient set after `k` steps is exactly `P[first exit > k]`. PARC-H's advantage over a
globally provisioned distance-based scheme rose from 8.70% to 18.14%, and it now matches rather
than trails the oracle-tuned comparator. `results/hybrid_results.json` regenerated accordingly.

**v1.3** — Initial archived release.

## Citation

```bibtex
@article{popat2026parc,
  title  = {Exploiting Subscriber Mobility Regularity for Adaptive Location
            Updating in Mobile Computing Networks},
  author = {Popat, Kalpesh and Meva, Divyakant},
  year   = {2026},
  note   = {Code: https://doi.org/10.5281/zenodo.21768580}
}
```

## License

MIT — see `LICENSE`.

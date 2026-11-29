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
| `run_PARC` | **Proposed.** Shared predictive model, online radius selection, containment guarantee (see `schemes_rev.py` for v2.0) |
| `run_PARC(..., rw_kernels=…)` | **PARC-H.** Hybrid: selects between learned and random-walk models by predicted cost rate |

Cost model: `C_total = C_U · N_update + C_P · N_polled`, with `C_U = 10`, `C_P = 1`.

## Headline results (v2.0, revised manuscript)

Subscriber-level analysis: 80 subscribers, each at 7 CMR points. Reduction = geometric-mean cost reduction (positive = proposed scheme cheaper); aggregate = ratio of total costs; p = Holm-adjusted Wilcoxon signed-rank.

| Comparison | Reduction (95% CI) | Aggregate | p (Holm) | Subscribers cheaper |
|---|---|---|---|---|
| PARC vs time-based (global) | 62.4% (58.7 to 65.8) | 54.1% | 8.6 × 10⁻¹⁴ | 100% |
| PARC vs movement-based (global) | 34.8% (28.4 to 40.5) | 21.3% | 8.6 × 10⁻¹⁴ | 100% |
| PARC vs profile-based (global) | 84.9% (82.9 to 86.7) | 92.0% | 8.6 × 10⁻¹⁴ | 100% |
| PARC vs distance-based (global) | 17.8% (12.9 to 22.5) | 10.2% | 6.9 × 10⁻¹¹ | 85% |
| PARC vs distance-based (oracle, DB*) | 0.8% (−4.8 to 6.2) | −10.4% | 1.00 | 31% |
| **PARC-H vs PARC** | 5.1% (4.2 to 6.0) | 2.3% | 3.9 × 10⁻¹¹ | 84% |
| **PARC-H vs distance-based (global)** | 22.0% (18.0 to 25.9) | 12.2% | 8.6 × 10⁻¹⁴ | 100% |
| **PARC-H vs distance-based (oracle, DB*)** | 5.9% (1.4 to 10.2) | −7.9% | 1.00 | 31% |

**Read the last row carefully.** Against a distance-based scheme re-tuned at every operating point, PARC-H is not better for the typical subscriber and its total cost is 7.9% higher, because it loses heavily at high CMR. The v1.x claim that PARC-H "matches" the oracle comparator is withdrawn; see the Changelog below and the revised paper, Section 8.1.

For routine (commute-like, Activity-model) subscribers PARC-H is 17-36% cheaper than the best class-tuned oracle baseline across CMR 0.1 to 4; this is an upper bound conditional on the synthetic Activity model. The advantage depends on the cost ratio (Section 9.1). PARC and PARC-H incurred **no paging miss** in 304,663 calls each, including under deliberate model desynchronisation.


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
- **Model sharing.** v2.0 proves the zero-miss property under stated signalling assumptions, independent of model
  accuracy or version mismatch (revised paper, Proposition 1); a lost update or a lost page still breaks it.

## Changelog

**v2.0.1** — Documentation and metadata only: README headline results updated to the v2.0 analysis; `.zenodo.json` and `CITATION.cff` updated. No code or result files changed from v2.0.

**v2.0** — Accompanies the revised manuscript. All schemes re-run in a single pass on identical mobility and call traces (v1.x evaluated PARC-H separately, with different call draws for CMR >= 1, and Section 6 PARC used the older occupancy-based radius selector). Disc-completion paging round for every scheme with a registration area; zero-miss property stated and proved (Proposition 1). Subscriber-level repeated-measures statistics with Holm correction; corrected Table 9. New experiments: cost-ratio sweep, hyperparameter sensitivity, mobility regularity and drift, model desynchronisation, selector calibration and regret. New code in `src/` (see `README_v2.md`); raw records and `results/revision_stats.json`, from which every number in the revised paper is generated. v1.x files are kept unchanged for reference; their results are superseded.

**v1.4** — Corrected the registration-radius selector. It previously used the *occupancy*
probability `P[inside disc at step k]` as a survival probability. These differ, because a walk may
leave a disc and return; the discrepancy grows with radius, which biased selection systematically
toward small radii. Replaced with an absorbing-state first-exit computation, so the mass remaining
in the transient set after `k` steps is exactly `P[first exit > k]`. PARC-H's advantage over a
globally provisioned distance-based scheme rose from 8.70% to 18.14%. (The v1.4 claim that it matched the
oracle-tuned comparator is withdrawn in v2.0.) `results/hybrid_results.json` regenerated accordingly.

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

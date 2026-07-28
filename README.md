# HMOSSA — Reproducibility Package

Source code, datasets, and reference results for:

> **Workflow Scheduling in Hybrid Multi-Cloud Environments with Security-Aware
> Data Protection and Cost Heterogeneity**
> H. Zhao, J. Li, Y. Yang, J. Wang, W. Zhi, Q. Wang
> (submitted to IEEE Transactions on Services Computing, TSC-2026-05-0615)

HMOSSA (Hybrid Multi-Objective Sparrow Search Algorithm) solves a tri-objective
workflow-scheduling problem — makespan, monetary cost under heterogeneous
pricing, and the overhead of enforcing a fixed data-protection policy — in a
hybrid multi-cloud environment.

---

## 1. Requirements

- Python ≥ 3.9
- `numpy`, `matplotlib` (only two third-party dependencies)

```bash
pip install -r requirements.txt
```

No GPU, no external solver, and no internet access is required. All statistical
tests are implemented from scratch (no SciPy dependency).

## 2. Directory layout

```
.
├── algorithms.py            # HMOSSA + 4 baselines (MSSA, MPSO, MOEA/D, COSA)
├── evaluator.py             # objective evaluation (makespan / cost / Sec), HEFT, repair
├── cloud_env.py             # hybrid multi-cloud model (VMs, pricing, bandwidth, egress)
├── workflow_parser.py       # Pegasus DAX (.xml) parser + security-level assignment + DAG merge
├── metrics.py               # HV, C-metric, GD, IGD (Leave-One-Out reference front)
│
├── run_compare.py           # main comparison  -> results/compare/
├── run_compare_fairinit.py  # initialization-fairness check (baselines given HEFT warm start)
├── run_ablation.py          # leave-one-component-out ablation -> results/ablation/
├── run_conflict_analysis.py # three-objective conflict analysis -> results/conflict/
├── wilcoxon_tests.py        # paired Wilcoxon signed-rank tests (reads the per-seed CSVs)
│
├── plot_from_compare.py     # bar charts (HV/GD/IGD/makespan/cost/Sec) from compare CSVs
├── regen_pareto.py          # Pareto scatter (makespan vs cost)
├── plot_cmetric.py          # pairwise C-metric heat-maps
│
├── dataset/                 # the 8 Pegasus workflows used in the paper
└── results/                 # reference outputs (10-seed CSVs + significance tables)
```

## 3. Datasets

Four Pegasus scientific workflows at two sizes each (from the Pegasus Workflow
Generator), combined into four bundles in `run_ablation.load_datasets()`:

| Bundle   | Composition                                                    | Real tasks |
|----------|----------------------------------------------------------------|-----------|
| D-4-50   | Inspiral-50, Epigenomics-46, CyberShake-50, Sipht-60           | ~238 |
| D-4-100  | Inspiral-100, Epigenomics-100, CyberShake-100, Sipht-100       | ~399 |
| D-8-50   | two copies of each D-4-50 workflow (8 workflows)               | ~412 |
| D-8-100  | two copies of each D-4-100 workflow (8 workflows)              | ~796 |

Multiple workflows are merged into one DAG via zero-workload virtual
entry/exit tasks. Security levels (L1/L2/L3, ≈5%/25%/70%) are assigned with a
fixed seed, so labelling is deterministic and reproducible.

## 4. Reproducing the paper

All experiments use population `N=50`, `maxIter=100`, and 10 seeds (42–51).
Seed count is controlled by the `NSEEDS` environment variable (default 3 for a
quick check — **set `NSEEDS=10` to reproduce the paper**).

```bash
# Main comparison: HV, GD, IGD, best makespan/cost/Sec, C-metric  (Figs 4–12, Table titles)
NSEEDS=10 python run_compare.py

# Component ablation (HEFT / Chebyshev chaos / discrete firefly)   (Table VI)
NSEEDS=10 python run_ablation.py

# Three-objective conflict analysis                                (Table V, Fig 13)
python run_conflict_analysis.py

# Initialization-fairness robustness check (baselines + HEFT)      (supplementary)
NSEEDS=10 python run_compare_fairinit.py

# Paired Wilcoxon signed-rank significance tests                   (Section V significance)
python wilcoxon_tests.py

# Figures
python plot_from_compare.py     # bar charts from the 10-seed comparison CSVs
python regen_pareto.py          # Pareto scatter (Fig 4)
python plot_cmetric.py          # C-metric heat-maps (Fig 6)
```

Each `run_*.py` writes its CSV outputs under the matching `results/` subfolder;
plotting scripts read those CSVs. The `results/` folder already contains the
reference 10-seed outputs used in the paper, so `wilcoxon_tests.py` and the
plotting scripts can be run without re-executing the (slower) search.

### Result → paper mapping

| Script                    | Output                                             | Paper artifact |
|---------------------------|----------------------------------------------------|----------------|
| `run_compare.py`          | `results/compare/compare_summary.csv`, `_perseed.csv`, `_cmetric*.csv` | HV / GD / IGD / makespan / cost / Sec, C-metric |
| `run_ablation.py`         | `results/ablation/ablation_summary.csv`, `_metrics_long.csv` | Table VI |
| `run_conflict_analysis.py`| `results/conflict/conflict_*.csv`                  | Table V, Fig 13 |
| `run_compare_fairinit.py` | `results/compare_fairinit/*.csv`                   | initialization-fairness (supplementary) |
| `wilcoxon_tests.py`       | stdout significance tables                         | Section V significance claims |

## 5. Notes on the model

- **Objectives.** `Sec(W)` is the *overhead of enforcing a fixed protection
  policy* (per-edge AES encryption on cross-cloud L2 edges + SHA digest on all
  cross-cloud L2/L3 edges), not a measure of security strength. Cipher choice
  (AES-128/256 by a size threshold θ) is fixed by policy and is not a decision
  variable.
- **Attack model.** Honest-but-curious cross-cloud adversary; confidentiality
  (encryption) is applied only to cross-cloud L2 edges, integrity digests are
  applied to all cross-cloud transfers (L2 and L3), and L1 data is pinned to
  the private cloud.
- **Reference front.** GD/IGD use a Leave-One-Out reference front (the union of
  all *other* algorithms' non-dominated solutions), so no algorithm is scored
  against its own output.

## 6. License

Released under the MIT License (see `LICENSE`).

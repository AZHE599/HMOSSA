"""
run_conflict_analysis.py
Three-objective conflict evidence (addresses R1.1 and R2.5).

Reviewers argue Sec(W) is embedded in makespan via formula (12) and may
be redundant. We provide three independent pieces of evidence that
{makespan, cost, sec} genuinely conflict on the Pareto front:

  1. Correlation analysis: Pearson + Spearman across Pareto solutions
     (low / negative correlation => trade-off, not redundancy).
  2. Extreme-solution trade-off matrix: the solution that minimizes one
     objective is shown to be dominated on the others.
  3. 2D vs 3D Pareto-front size: dropping Sec collapses many solutions,
     proving Sec contributes a genuine new trade-off axis.

Outputs (results/conflict/):
  - conflict_correlations.csv
  - conflict_extremes.csv
  - conflict_pareto_size.csv
  - conflict_pareto_union.csv  (full 3D Pareto front per dataset)
  - conflict_scatter.png       (3 pair x 4 dataset scatter grid)
  - conflict_run.log
"""

import os
import sys
import time
import numpy as np
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _rankdata(x):
    """Average-rank with tie handling (Spearman uses ranks)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty_like(x)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    # average rank for ties
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            avg = (i + j + 2) / 2.0  # average of ranks (i+1..j+1)
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def _t_sf_approx(t_abs, df):
    """Two-sided survival function of |t|: P(|T|>t). Numpy-only approximation."""
    if df <= 0 or not np.isfinite(t_abs):
        return float('nan')
    # Use the fact that t^2/(t^2+df) ~ Beta; convert to incomp. beta via series.
    # Simpler robust approx: Hill (1970) z-from-t for moderate df, then normal cdf.
    # For df>=4 this is accurate to ~1e-3 in the tail we care about.
    g = df - 0.5
    z2 = (1.0 - 1.0 / (4.0 * g)) * t_abs / math.sqrt(1.0 + t_abs * t_abs / (2.0 * g))
    # Standard-normal two-sided survival
    # P(|Z|>z) = erfc(|z|/sqrt(2))
    return math.erfc(abs(z2) / math.sqrt(2.0))


def pearsonr_np(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan'), float('nan')
    r = float(np.corrcoef(x, y)[0, 1])
    if abs(r) >= 1.0:
        return r, 0.0
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
    p = _t_sf_approx(abs(t), n - 2)
    return r, p


def spearmanr_np(x, y):
    return pearsonr_np(_rankdata(x), _rankdata(y))

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS_DIR = os.path.join(HERE, 'results', 'conflict')
os.makedirs(RESULTS_DIR, exist_ok=True)

from cloud_env import CloudEnvironment
from evaluator import Evaluator
from algorithms import run_algorithm, non_dominated_sort
import run_ablation as ra

BASE_SEED = 42
N_SEEDS = int(os.environ.get('NSEEDS', '5'))
N_POP = 50
MAX_ITER = 100

OBJ_NAMES = ['Makespan', 'Cost', 'Sec']
OBJ_PAIRS = [(0, 1), (0, 2), (1, 2)]  # (MS,Cost), (MS,Sec), (Cost,Sec)


def union_pareto_front(env, ev, n_seeds):
    """Run HMOSSA n_seeds times, union archives, return non-dominated objectives."""
    all_objs = []
    for s in range(n_seeds):
        seed = BASE_SEED + s
        archive, _ = run_algorithm('HMOSSA', ev, rng_seed=seed,
                                   N=N_POP, maxIter=MAX_ITER)
        o = archive.get_all_objectives()
        if len(o) > 0:
            all_objs.append(o)
        print(f"    seed {seed}: archive size {len(o)}")
    if not all_objs:
        return np.zeros((0, 3))
    merged = np.vstack(all_objs)
    nd_idx = non_dominated_sort(merged)
    return merged[nd_idx]


def correlation_table(front):
    """Return list of (pair_name, pearson_r, pearson_p, spearman_r, spearman_p)."""
    rows = []
    for (i, j) in OBJ_PAIRS:
        x, y = front[:, i], front[:, j]
        if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
            rows.append((f"{OBJ_NAMES[i]}-{OBJ_NAMES[j]}",
                         float('nan'), float('nan'),
                         float('nan'), float('nan')))
            continue
        pr, pp = pearsonr_np(x, y)
        sr, sp = spearmanr_np(x, y)
        rows.append((f"{OBJ_NAMES[i]}-{OBJ_NAMES[j]}", pr, pp, sr, sp))
    return rows


def extreme_tradeoff(front):
    """For each objective, the row minimizing it. Returns dict obj_name -> 3-vec."""
    out = {}
    for k, name in enumerate(OBJ_NAMES):
        idx = int(np.argmin(front[:, k]))
        out[f"min_{name}"] = front[idx].copy()
    return out


def pareto_size_2d_vs_3d(front):
    """Count Pareto-optimal solutions when restricted to 2 of the 3 objectives."""
    sizes = {'3D_all': len(front)}
    for (i, j) in OBJ_PAIRS:
        sub = front[:, [i, j]]
        nd = non_dominated_sort(sub)
        sizes[f"2D_{OBJ_NAMES[i]}_{OBJ_NAMES[j]}"] = len(nd)
    return sizes


def main():
    t0 = time.time()
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    log(f"Conflict analysis | seeds={N_SEEDS}, N={N_POP}, maxIter={MAX_ITER}")
    datasets = ra.load_datasets()
    env = CloudEnvironment()

    fronts = {}
    for ds_name, wf in datasets.items():
        ev = Evaluator(wf, env)
        log(f"\n=== {ds_name} ({wf.n_tasks} tasks) ===")
        front = union_pareto_front(env, ev, N_SEEDS)
        fronts[ds_name] = front
        log(f"  union Pareto front size: {len(front)}")

    # ---- 1. correlations ----
    corr_rows = []  # (dataset, pair, pearson_r, pearson_p, spearman_r, spearman_p)
    log("\n--- Correlations across Pareto front ---")
    for ds_name, front in fronts.items():
        log(f"\n{ds_name}:")
        for name, pr, pp, sr, sp in correlation_table(front):
            corr_rows.append((ds_name, name, pr, pp, sr, sp))
            log(f"  {name:<22} Pearson r={pr:+.3f} (p={pp:.2e})  "
                f"Spearman rho={sr:+.3f} (p={sp:.2e})")

    corr_path = os.path.join(RESULTS_DIR, 'conflict_correlations.csv')
    with open(corr_path, 'w') as f:
        f.write('dataset,pair,pearson_r,pearson_p,spearman_r,spearman_p\n')
        for ds, name, pr, pp, sr, sp in corr_rows:
            f.write(f'{ds},{name},{pr:.4f},{pp:.4e},{sr:.4f},{sp:.4e}\n')

    # ---- 2. extreme trade-offs ----
    ext_rows = []  # dataset, extreme_type, makespan, cost, sec
    log("\n--- Extreme-solution trade-off matrix ---")
    for ds_name, front in fronts.items():
        ext = extreme_tradeoff(front)
        log(f"\n{ds_name}:")
        log(f"  {'extreme':<14}{'Makespan':>12}{'Cost':>12}{'Sec':>12}")
        for k, vec in ext.items():
            ext_rows.append((ds_name, k, vec[0], vec[1], vec[2]))
            log(f"  {k:<14}{vec[0]:>12.2f}{vec[1]:>12.4f}{vec[2]:>12.4f}")

    ext_path = os.path.join(RESULTS_DIR, 'conflict_extremes.csv')
    with open(ext_path, 'w') as f:
        f.write('dataset,extreme,Makespan,Cost,Sec\n')
        for ds, k, ms, co, se in ext_rows:
            f.write(f'{ds},{k},{ms:.4f},{co:.4f},{se:.4f}\n')

    # ---- 3. Pareto size 2D vs 3D ----
    size_rows = []
    log("\n--- Pareto front size: 3D vs each 2D projection ---")
    for ds_name, front in fronts.items():
        sizes = pareto_size_2d_vs_3d(front)
        log(f"\n{ds_name}: 3D={sizes['3D_all']}")
        for k, v in sizes.items():
            if k == '3D_all':
                continue
            log(f"  {k:<32} -> {v}  (drop {sizes['3D_all']-v} = "
                f"{100.0*(sizes['3D_all']-v)/max(sizes['3D_all'],1):.1f}% redundant in 2D)")
            size_rows.append((ds_name, k, v, sizes['3D_all']))

    size_path = os.path.join(RESULTS_DIR, 'conflict_pareto_size.csv')
    with open(size_path, 'w') as f:
        f.write('dataset,projection,size_2D,size_3D\n')
        for ds, k, v2, v3 in size_rows:
            f.write(f'{ds},{k},{v2},{v3}\n')

    # ---- save union front ----
    union_path = os.path.join(RESULTS_DIR, 'conflict_pareto_union.csv')
    with open(union_path, 'w') as f:
        f.write('dataset,Makespan,Cost,Sec\n')
        for ds_name, front in fronts.items():
            for row in front:
                f.write(f'{ds_name},{row[0]:.4f},{row[1]:.4f},{row[2]:.4f}\n')

    # ---- 4. scatter grid (3 pair x 4 dataset) ----
    ds_list = list(fronts.keys())
    fig, axes = plt.subplots(len(OBJ_PAIRS), len(ds_list),
                             figsize=(4 * len(ds_list), 3.5 * len(OBJ_PAIRS)))
    if len(ds_list) == 1:
        axes = axes.reshape(-1, 1)
    for col, ds_name in enumerate(ds_list):
        front = fronts[ds_name]
        for row, (i, j) in enumerate(OBJ_PAIRS):
            ax = axes[row, col]
            if len(front) > 0:
                ax.scatter(front[:, i], front[:, j], s=18, alpha=0.7,
                           edgecolors='black', linewidths=0.4)
                # Pearson on this panel
                if len(front) >= 3 and np.std(front[:, i]) > 0 and np.std(front[:, j]) > 0:
                    pr, _ = pearsonr_np(front[:, i], front[:, j])
                    sr, _ = spearmanr_np(front[:, i], front[:, j])
                    ax.text(0.04, 0.96,
                            f"r={pr:+.2f}\nrho={sr:+.2f}\nN={len(front)}",
                            transform=ax.transAxes, va='top', ha='left',
                            fontsize=9,
                            bbox=dict(boxstyle='round,pad=0.3',
                                      facecolor='white', alpha=0.8,
                                      edgecolor='gray'))
            ax.set_xlabel(OBJ_NAMES[i])
            ax.set_ylabel(OBJ_NAMES[j])
            if row == 0:
                ax.set_title(ds_name, fontsize=11)
            ax.grid(True, alpha=0.3)
    fig.suptitle('Pareto-front pairwise projections (HMOSSA, '
                 f'union over {N_SEEDS} seeds)', y=1.005, fontsize=12)
    fig.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, 'conflict_scatter.png')
    fig.savefig(fig_path, dpi=180, bbox_inches='tight')
    plt.close(fig)

    log(f"\nSaved: {corr_path}")
    log(f"Saved: {ext_path}")
    log(f"Saved: {size_path}")
    log(f"Saved: {union_path}")
    log(f"Saved: {fig_path}")
    log(f"\nTotal: {time.time()-t0:.1f}s")

    log_path = os.path.join(RESULTS_DIR, 'conflict_run.log')
    with open(log_path, 'w') as f:
        f.write('\n'.join(log_lines))


if __name__ == '__main__':
    main()

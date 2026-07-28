"""
run_ablation.py
Component-level ablation study for HMOSSA (addresses reviewer comments
R1.4, R2.2, R3.1: contribution of each component).

Variants (leave-one-component-out):
  Full       : HEFT init + Chebyshev chaos + adaptive PD + firefly perturbation
  w/o HEFT   : HEFT initialization -> random initialization
  w/o Chaos  : Chebyshev chaotic init -> random initialization
  w/o AdaptPD: adaptive discoverer ratio -> fixed PD
  w/o Firefly: firefly-based perturbation disabled

For each (dataset, variant) we run N_SEEDS independent seeds and report
HV, GD, IGD, Spacing (diversity), best objectives, runtime, plus an
IGD-vs-iteration convergence curve.
"""

import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(HERE, 'dataset')
RESULTS_DIR = os.path.join(HERE, 'results', 'ablation')
os.makedirs(RESULTS_DIR, exist_ok=True)
sys.path.insert(0, HERE)

from workflow_parser import parse_workflow, merge_workflows, assign_security_levels
from cloud_env import CloudEnvironment
from evaluator import Evaluator
from algorithms import HMOSSA, non_dominated_sort
from metrics import compute_hv, compute_gd, compute_igd

# ---------------- Configuration ----------------
BASE_SEED = 42
N_SEEDS = 10
N_POP = 50
MAX_ITER = 100
SNAPSHOT_EVERY = 5

# variant_name -> dict of ablation flags
# After the C1 redesign, the algorithm has 3 components:
#   HEFT init, Chebyshev chaos (init + scout), Firefly perturbation.
# AdaptPD was removed because Wilcoxon showed 0/24 significance and
# the validated improvement (chaos_scout) interacts negatively with it.
VARIANTS = {
    'Full':        dict(use_heft=True,  use_chaos=True,  use_firefly=True,
                        chaos_scout=True,  use_adaptive_pd=False),
    'w/o HEFT':    dict(use_heft=False, use_chaos=True,  use_firefly=True,
                        chaos_scout=True,  use_adaptive_pd=False),
    'w/o Chaos':   dict(use_heft=True,  use_chaos=False, use_firefly=True,
                        chaos_scout=False, use_adaptive_pd=False),
    'w/o Firefly': dict(use_heft=True,  use_chaos=True,  use_firefly=False,
                        chaos_scout=True,  use_adaptive_pd=False),
}

VAR_COLORS = {
    'Full':        '#E74C3C',
    'w/o HEFT':    '#3498DB',
    'w/o Chaos':   '#2ECC71',
    'w/o Firefly': '#9B59B6',
}


# ---------------- Dataset construction (mirrors run_experiment.py) ----------------

def load_datasets():
    print("Loading workflow datasets...")
    small_files = {
        'Inspiral_50':    os.path.join(DATASET_DIR, 'Inspiral_50.xml'),
        'Epigenomics_46': os.path.join(DATASET_DIR, 'Epigenomics_46.xml'),
        'CyberShake_50':  os.path.join(DATASET_DIR, 'CyberShake_50.xml'),
        'Sipht_60':       os.path.join(DATASET_DIR, 'Sipht_60.xml'),
    }
    large_files = {
        'Inspiral_100':    os.path.join(DATASET_DIR, 'Inspiral_100.xml'),
        'Epigenomics_100': os.path.join(DATASET_DIR, 'Epigenomics_100.xml'),
        'CyberShake_100':  os.path.join(DATASET_DIR, 'CyberShake_100.xml'),
        'Sipht_100':       os.path.join(DATASET_DIR, 'Sipht_100.xml'),
    }
    rng = np.random.RandomState(BASE_SEED)

    def load_and_assign(file_dict, keys):
        wfs = []
        for k in keys:
            wf = parse_workflow(file_dict[k], workflow_name=k)
            assign_security_levels(wf, rng=np.random.RandomState(BASE_SEED))
            wfs.append(wf)
        return wfs

    small_keys = list(small_files.keys())
    large_keys = list(large_files.keys())

    wfs_small = load_and_assign(small_files, small_keys)
    merged_4_50, _ = merge_workflows(wfs_small, rng=rng)
    assign_security_levels(merged_4_50, rng=np.random.RandomState(BASE_SEED))

    wfs_large = load_and_assign(large_files, large_keys)
    merged_4_100, _ = merge_workflows(wfs_large, rng=rng)
    assign_security_levels(merged_4_100, rng=np.random.RandomState(BASE_SEED))

    wfs_8_50 = []
    for wf in wfs_small:
        wf2 = parse_workflow(small_files[wf.name], workflow_name=wf.name + '_2')
        assign_security_levels(wf2, rng=np.random.RandomState(BASE_SEED))
        wfs_8_50.append(wf)
        wfs_8_50.append(wf2)
    merged_8_50, _ = merge_workflows(wfs_8_50, rng=rng)
    assign_security_levels(merged_8_50, rng=np.random.RandomState(BASE_SEED))

    wfs_8_100 = []
    for wf in wfs_large:
        wf2 = parse_workflow(large_files[wf.name], workflow_name=wf.name + '_2')
        assign_security_levels(wf2, rng=np.random.RandomState(BASE_SEED))
        wfs_8_100.append(wf)
        wfs_8_100.append(wf2)
    merged_8_100, _ = merge_workflows(wfs_8_100, rng=rng)
    assign_security_levels(merged_8_100, rng=np.random.RandomState(BASE_SEED))

    return {
        'D-4-50':  merged_4_50,
        'D-4-100': merged_4_100,
        'D-8-50':  merged_8_50,
        'D-8-100': merged_8_100,
    }


# ---------------- Diversity metric ----------------

def spacing(objs):
    """Schott's spacing metric on (already normalized) objectives.
    Lower = more uniform distribution. Needs >=2 solutions."""
    n = len(objs)
    if n < 2:
        return 0.0
    d = np.zeros(n)
    for i in range(n):
        diff = np.abs(objs - objs[i]).sum(axis=1)  # L1 distance
        diff[i] = np.inf
        d[i] = diff.min()
    d_bar = d.mean()
    return float(np.sqrt(np.sum((d_bar - d) ** 2) / (n - 1)))


# ---------------- Run one dataset ----------------

def run_dataset(ds_name, workflow, env):
    evaluator = Evaluator(workflow, env)
    # raw[variant][seed] = dict(objs, runtime, snapshots)
    raw = {v: [] for v in VARIANTS}

    for v_name, flags in VARIANTS.items():
        for s in range(N_SEEDS):
            seed = BASE_SEED + s
            rng = np.random.RandomState(seed)
            alg = HMOSSA(evaluator, N=N_POP, maxIter=MAX_ITER, rng=rng,
                         track_convergence=True, snapshot_every=SNAPSHOT_EVERY,
                         **flags)
            t0 = time.time()
            archive = alg.run()
            rt = time.time() - t0
            raw[v_name].append({
                'objs': archive.get_all_objectives(),
                'runtime': rt,
                'snapshots': alg.conv_snapshots,
            })
        print(f"  [{ds_name}] {v_name:<11} done "
              f"(mean runtime {np.mean([r['runtime'] for r in raw[v_name]]):.1f}s)")

    # ---- per-dataset global normalization from union of all final objectives ----
    union = np.vstack([r['objs'] for v in VARIANTS for r in raw[v]])
    obj_min = union.min(axis=0)
    obj_max = union.max(axis=0)
    obj_range = obj_max - obj_min
    obj_range[obj_range == 0] = 1.0

    def norm(o):
        return (o - obj_min) / obj_range

    # reference front PF*: non-dominated of normalized union
    union_n = norm(union)
    pf = union_n[non_dominated_sort(union_n)]

    ref_point = np.array([1.1, 1.1, 1.1])

    # ---- per-run metrics ----
    rows = []          # long-form rows
    conv = {v: {} for v in VARIANTS}  # variant -> iter -> list of IGD across seeds
    for v_name in VARIANTS:
        for s, r in enumerate(raw[v_name]):
            on = norm(r['objs'])
            hv = compute_hv(on, ref_point)
            gd = compute_gd(on, pf)
            igd = compute_igd(on, pf)
            sp = spacing(on)
            best = r['objs'].min(axis=0)  # best makespan, cost, sec (raw units)
            rows.append({
                'dataset': ds_name, 'variant': v_name, 'seed': BASE_SEED + s,
                'HV': hv, 'GD': gd, 'IGD': igd, 'Spacing': sp,
                'N': len(r['objs']),
                'Makespan': best[0], 'Cost': best[1], 'Sec': best[2],
                'Runtime': r['runtime'],
            })
            # convergence curve: IGD of each snapshot vs PF*
            for it, snap in r['snapshots']:
                conv[v_name].setdefault(it, []).append(
                    compute_igd(norm(snap.astype(float)), pf))

    return rows, conv


# ---------------- Aggregation & output ----------------

def aggregate(all_rows):
    """Return summary dict: (dataset,variant) -> {metric: (mean,std)}."""
    from collections import defaultdict
    groups = defaultdict(list)
    for r in all_rows:
        groups[(r['dataset'], r['variant'])].append(r)
    metrics = ['HV', 'GD', 'IGD', 'Spacing', 'N',
               'Makespan', 'Cost', 'Sec', 'Runtime']
    summary = {}
    for key, rs in groups.items():
        summary[key] = {}
        for m in metrics:
            vals = np.array([r[m] for r in rs], dtype=float)
            vals = vals[np.isfinite(vals)]
            summary[key][m] = (float(vals.mean()) if len(vals) else float('nan'),
                               float(vals.std()) if len(vals) else float('nan'))
    return summary


def write_csvs(all_rows, summary):
    long_path = os.path.join(RESULTS_DIR, 'ablation_metrics_long.csv')
    with open(long_path, 'w') as f:
        cols = ['dataset', 'variant', 'seed', 'HV', 'GD', 'IGD', 'Spacing',
                'N', 'Makespan', 'Cost', 'Sec', 'Runtime']
        f.write(','.join(cols) + '\n')
        for r in all_rows:
            f.write(','.join(str(r[c]) for c in cols) + '\n')
    print(f"Saved: {long_path}")

    sum_path = os.path.join(RESULTS_DIR, 'ablation_summary.csv')
    metrics = ['HV', 'GD', 'IGD', 'Spacing', 'N',
               'Makespan', 'Cost', 'Sec', 'Runtime']
    with open(sum_path, 'w') as f:
        f.write('dataset,variant,' +
                ','.join(f'{m}_mean,{m}_std' for m in metrics) + '\n')
        for (ds, v), md in summary.items():
            cells = [ds, v]
            for m in metrics:
                mean, std = md[m]
                cells.append(f'{mean:.4f}')
                cells.append(f'{std:.4f}')
            f.write(','.join(cells) + '\n')
    print(f"Saved: {sum_path}")
    return sum_path


def plot_metric_bars(summary, datasets, metric, ylabel, save_name,
                     lower_better=False):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    variants = list(VARIANTS.keys())
    x = np.arange(len(datasets))
    width = 0.16
    offsets = np.linspace(-(len(variants) - 1) / 2,
                          (len(variants) - 1) / 2, len(variants)) * width
    for i, v in enumerate(variants):
        means = [summary[(ds, v)][metric][0] for ds in datasets]
        stds = [summary[(ds, v)][metric][1] for ds in datasets]
        ax.bar(x + offsets[i], means, width=width * 0.9, yerr=stds, capsize=3,
               label=v, color=VAR_COLORS[v], alpha=0.88,
               edgecolor='white', linewidth=0.5)
    arrow = ' (lower is better)' if lower_better else ' (higher is better)'
    ax.set_title(f'Ablation: {metric}{arrow}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Dataset')
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.legend(fontsize=9, ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.12))
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, save_name)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_convergence(conv_all, datasets, save_name):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax_idx, ds in enumerate(datasets):
        ax = axes[ax_idx // 2][ax_idx % 2]
        conv = conv_all[ds]
        for v in VARIANTS:
            iters = sorted(conv[v].keys())
            means = [np.mean(conv[v][it]) for it in iters]
            ax.plot(iters, means, marker='o', markersize=3,
                    color=VAR_COLORS[v], label=v, linewidth=1.5)
        ax.set_title(ds, fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('IGD vs reference front (lower is better)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle('Convergence speed (mean IGD over seeds)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, save_name)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def print_summary_table(summary, datasets):
    print("\n" + "=" * 92)
    print("ABLATION SUMMARY (mean over seeds; HV higher better, GD/IGD/Spacing lower better)")
    print("=" * 92)
    for ds in datasets:
        print(f"\nDataset: {ds}")
        print(f"{'Variant':<12}{'HV':>10}{'GD':>10}{'IGD':>10}"
              f"{'Spacing':>10}{'Sec':>10}{'Runtime':>10}")
        print("-" * 72)
        for v in VARIANTS:
            md = summary[(ds, v)]
            print(f"{v:<12}{md['HV'][0]:>10.4f}{md['GD'][0]:>10.4f}"
                  f"{md['IGD'][0]:>10.4f}{md['Spacing'][0]:>10.4f}"
                  f"{md['Sec'][0]:>10.2f}{md['Runtime'][0]:>10.1f}")


def main():
    t0 = time.time()
    print(f"HMOSSA Ablation Study | seeds={N_SEEDS}, N={N_POP}, maxIter={MAX_ITER}")
    datasets = load_datasets()
    env = CloudEnvironment()

    all_rows = []
    conv_all = {}
    for ds_name, wf in datasets.items():
        print(f"\n=== {ds_name} ({wf.n_tasks} tasks, {len(wf.edges)} edges) ===")
        rows, conv = run_dataset(ds_name, wf, env)
        all_rows.extend(rows)
        conv_all[ds_name] = conv

    summary = aggregate(all_rows)
    ds_list = list(datasets.keys())

    write_csvs(all_rows, summary)
    print_summary_table(summary, ds_list)

    plot_metric_bars(summary, ds_list, 'HV', 'HV', 'ablation_hv.png', lower_better=False)
    plot_metric_bars(summary, ds_list, 'IGD', 'IGD', 'ablation_igd.png', lower_better=True)
    plot_metric_bars(summary, ds_list, 'GD', 'GD', 'ablation_gd.png', lower_better=True)
    plot_metric_bars(summary, ds_list, 'Spacing', 'Spacing', 'ablation_spacing.png', lower_better=True)
    plot_metric_bars(summary, ds_list, 'Runtime', 'Runtime (s)', 'ablation_runtime.png', lower_better=True)
    plot_convergence(conv_all, ds_list, 'ablation_convergence.png')

    print(f"\nAll ablation experiments completed in {time.time() - t0:.1f}s")
    print(f"Outputs in: {RESULTS_DIR}")


if __name__ == '__main__':
    main()

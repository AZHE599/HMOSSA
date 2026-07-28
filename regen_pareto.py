"""
regen_pareto.py
Regenerate the Pareto scatter (Fig4) from the CURRENT (redesigned) algorithm,
seed 42, same style as plot_academic.fig_pareto. Fronts are not stored in the
compare CSVs, so we re-run the 5 algorithms here.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'results', 'compare', 'academic')
os.makedirs(OUT, exist_ok=True)

from cloud_env import CloudEnvironment
from evaluator import Evaluator
from algorithms import run_algorithm
import run_ablation as ra

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'figure.dpi': 150, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
ALGS = ['HMOSSA', 'MSSA', 'MPSO', 'MOEAD', 'COSA']
COLORS = {'HMOSSA': '#0072B2', 'MSSA': '#E69F00', 'MPSO': '#009E73',
          'MOEAD': '#CC79A7', 'COSA': '#D55E00'}
MARKERS = {'HMOSSA': 'o', 'MSSA': 's', 'MPSO': '^', 'MOEAD': 'D', 'COSA': 'P'}
DATASETS = ['D-4-50', 'D-4-100', 'D-8-50', 'D-8-100']

datasets = ra.load_datasets()
env = CloudEnvironment()
fronts = {}
for ds in DATASETS:
    ev = Evaluator(datasets[ds], env)
    fronts[ds] = {}
    for alg in ALGS:
        arc, _ = run_algorithm(alg, ev, rng_seed=42, N=50, maxIter=100)
        fronts[ds][alg] = arc.get_all_objectives()
        print(f'{ds} {alg} |front|={len(fronts[ds][alg])}', flush=True)

fig, axes = plt.subplots(2, 2, figsize=(8, 6))
axes = axes.flatten()
for ax, ds in zip(axes, DATASETS):
    for alg in ALGS:
        pts = np.asarray(fronts[ds][alg])
        if len(pts) == 0:
            continue
        ax.scatter(pts[:, 0], pts[:, 1], s=18, color=COLORS[alg], marker=MARKERS[alg],
                   label=alg, alpha=0.8, linewidths=0.4, edgecolors='black', zorder=3)
    ax.set_xlabel('Makespan (s)')
    ax.set_ylabel('Cost ($)')
    ax.set_title(ds)
    ax.grid(True, alpha=0.3)
handles = [plt.Line2D([0], [0], marker=MARKERS[a], color='w', markerfacecolor=COLORS[a],
                      markeredgecolor='black', markersize=6, label=a) for a in ALGS]
fig.legend(handles=handles, loc='upper center', ncol=5, frameon=True,
           columnspacing=0.8, bbox_to_anchor=(0.5, 1.0), fontsize=7.5, handlelength=1.2)
fig.tight_layout(rect=[0, 0, 1, 0.92])
path = os.path.join(OUT, 'Fig4.png')
fig.savefig(path, dpi=150, bbox_inches='tight')
print('Saved', path)

"""
plot_from_compare.py
Regenerate the paper's comparison figures from the CORRECT 10-seed data
(compare_summary.csv + compare_perseed.csv + compare_cmetric.csv), using the
same color-blind-safe hatched academic style as plot_academic.py, but now with
error bars (std over 10 seeds).

This replaces the stale figures that plot_academic.py produced from the old
pre-redesign single-seed results_metrics.csv.

Outputs go to results/compare/academic/ with the exact filenames used by the
LaTeX manuscript (Fig5.png, Fig6.png, Fig7.png, Fig8.png, Fig9.png, Fig10.png,
fig11.png, Fig12.png). Fig4 (Pareto scatter) is handled separately because it
needs the full solution fronts.
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
from itertools import product

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE = os.path.join(HERE, 'results', 'compare')
OUT = os.path.join(COMPARE, 'academic')
os.makedirs(OUT, exist_ok=True)

# ---- style: identical to plot_academic.py ----
plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.size':         9,
    'axes.labelsize':    10,
    'axes.titlesize':    10,
    'xtick.labelsize':   8.5,
    'ytick.labelsize':   8.5,
    'legend.fontsize':   8,
    'figure.dpi':        150,
    'axes.linewidth':    0.8,
    'grid.linewidth':    0.5,
    'grid.alpha':        0.4,
    'lines.linewidth':   1.5,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'pdf.fonttype':      42,
    'ps.fonttype':       42,
})

ALGS = ['HMOSSA', 'MSSA', 'MPSO', 'MOEAD', 'COSA']
COLORS = {
    'HMOSSA': '#0072B2', 'MSSA': '#E69F00', 'MPSO': '#009E73',
    'MOEAD':  '#CC79A7', 'COSA': '#D55E00',
}
HATCHES = {
    'HMOSSA': '', 'MSSA': '//', 'MPSO': 'xx', 'MOEAD': '\\\\', 'COSA': '..',
}
DATASETS = ['D-4-50', 'D-4-100', 'D-8-50', 'D-8-100']


# ---- load data ----
def load_summary():
    """mean/std per (ds, alg) for each metric."""
    d = {}
    with open(os.path.join(COMPARE, 'compare_summary.csv')) as f:
        for r in csv.DictReader(f):
            d[(r['dataset'], r['algorithm'])] = r
    return d


def load_runtime_std():
    """std of runtime over seeds from per-seed file (summary lacks RT std)."""
    acc = {}
    with open(os.path.join(COMPARE, 'compare_perseed.csv')) as f:
        for r in csv.DictReader(f):
            acc.setdefault((r['dataset'], r['algorithm']), []).append(float(r['Runtime']))
    return {k: float(np.std(v)) for k, v in acc.items()}


def load_cmetric():
    d = {ds: {a: {b: 0.0 for b in ALGS} for a in ALGS} for ds in DATASETS}
    with open(os.path.join(COMPARE, 'compare_cmetric.csv')) as f:
        for r in csv.DictReader(f):
            d[r['dataset']][r['A']][r['B']] = float(r['C_AB_mean'])
    return d


SUMMARY = load_summary()
RT_STD = load_runtime_std()

# column names in compare_summary.csv
MEAN_COL = {'HV': 'HV_mean', 'GD': 'GD_mean', 'IGD': 'IGD_mean',
            'Makespan': 'Makespan_mean', 'Cost': 'Cost_mean',
            'Sec': 'Sec_mean', 'Runtime': 'Runtime_mean'}
STD_COL = {'HV': 'HV_std', 'GD': 'GD_std', 'IGD': 'IGD_std', 'Sec': 'Sec_std'}


def get_vals(key):
    return {a: [float(SUMMARY[(ds, a)][MEAN_COL[key]]) for ds in DATASETS] for a in ALGS}


def get_errs(key):
    if key in STD_COL:
        return {a: [float(SUMMARY[(ds, a)][STD_COL[key]]) for ds in DATASETS] for a in ALGS}
    if key == 'Runtime':
        return {a: [RT_STD.get((ds, a), 0.0) for ds in DATASETS] for a in ALGS}
    return None  # Makespan/Cost have no std column (they are best-of-run values)


# ---- plotting ----
def legend_patches():
    return [mpatches.Patch(facecolor=COLORS[a], hatch=HATCHES[a],
                           edgecolor='black', linewidth=0.6, label=a) for a in ALGS]


def grouped_bar(ax, data, errs, ylabel, higher_better=False, bold_best=True):
    n_ds, n_alg = len(DATASETS), len(ALGS)
    width = 0.15
    x = np.arange(n_ds)
    for i, alg in enumerate(ALGS):
        vals = data[alg]
        yerr = errs[alg] if errs is not None else None
        offset = (i - n_alg / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, color=COLORS[alg], hatch=HATCHES[alg],
                      edgecolor='black', linewidth=0.6, zorder=3,
                      yerr=yerr, capsize=2,
                      error_kw=dict(elinewidth=0.7, capthick=0.7, ecolor='#333333'))
        if bold_best:
            best_idx = int(np.argmax(vals) if higher_better else np.argmin(vals))
            bars[best_idx].set_linewidth(1.8)
            bars[best_idx].set_edgecolor('#111111')
    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS, rotation=0)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis='y', zorder=0)
    ax.set_axisbelow(True)


def bar_fig(key, ylabel, fname, higher_better=False):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    grouped_bar(ax, get_vals(key), get_errs(key), ylabel, higher_better=higher_better)
    fig.legend(handles=legend_patches(), loc='upper center', ncol=5,
               bbox_to_anchor=(0.5, 1.0), frameon=True,
               fontsize=7.5, columnspacing=0.8, handlelength=1.2)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    path = os.path.join(OUT, fname)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('Saved', path)


def cmetric_fig(fname='Fig6.png'):
    cm = load_cmetric()
    fig = plt.figure(figsize=(9, 6.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.06], hspace=0.42, wspace=0.35)
    axes = [fig.add_subplot(gs[r, c]) for r, c in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    cax = fig.add_subplot(gs[:, 2])
    im = None
    for ax, ds in zip(axes, DATASETS):
        mat = np.array([[cm[ds][a][b] for b in ALGS] for a in ALGS])
        im = ax.imshow(mat, vmin=0, vmax=1, cmap='Blues', aspect='auto')
        ax.set_xticks(range(len(ALGS)))
        ax.set_xticklabels(ALGS, rotation=35, ha='right', fontsize=8)
        ax.set_yticks(range(len(ALGS)))
        ax.set_yticklabels(ALGS, fontsize=8)
        ax.set_title(ds, fontsize=9, pad=4)
        for r, c in product(range(len(ALGS)), repeat=2):
            v = mat[r, c]
            ax.text(c, r, f'{v:.2f}', ha='center', va='center',
                    fontsize=7, color='white' if v > 0.6 else 'black')
    fig.colorbar(im, cax=cax, label='C(A, B)')
    path = os.path.join(OUT, fname)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('Saved', path)


if __name__ == '__main__':
    bar_fig('HV',       'Hypervolume (HV)',            'Fig5.png',  higher_better=True)
    cmetric_fig('Fig6.png')
    bar_fig('GD',       'Generational Distance (GD)',  'Fig7.png')
    bar_fig('IGD',      'Inverted GD (IGD)',           'Fig8.png')
    bar_fig('Makespan', 'Best Makespan (s)',           'Fig9.png')
    bar_fig('Cost',     'Best Cost ($)',               'Fig10.png')
    bar_fig('Runtime',  'Wall-clock Time (s)',         'fig11.png')
    bar_fig('Sec',      'Best Security Overhead (s)',  'Fig12.png')
    print('\nAll CSV-based figures regenerated in', OUT)

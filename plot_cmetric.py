"""
plot_cmetric.py
Generate the C-metric heatmap (paper Fig. 6) from compare_cmetric.csv.
Each dataset gets one 5x5 panel; cell C(row, col) = fraction of col's
solutions weakly dominated by row's solutions (higher is better for row).
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'results', 'compare', 'compare_cmetric.csv')
OUT = os.path.join(HERE, 'results', 'compare', 'fig_cmetric_heatmap.png')

ALGS = ['HMOSSA', 'MSSA', 'MPSO', 'MOEAD', 'COSA']


def load_matrix(path):
    """Return dict: dataset -> 5x5 matrix indexed by ALGS order."""
    data = {}
    for r in csv.DictReader(open(path)):
        ds = r['dataset']
        if ds not in data:
            data[ds] = np.zeros((len(ALGS), len(ALGS)))
        i = ALGS.index(r['A'])
        j = ALGS.index(r['B'])
        data[ds][i, j] = float(r['C_AB_mean'])
    return data


def main():
    matrices = load_matrix(SRC)
    ds_list = list(matrices.keys())

    fig, axes = plt.subplots(1, len(ds_list), figsize=(4.2 * len(ds_list), 4))
    if len(ds_list) == 1:
        axes = [axes]

    for ax, ds in zip(axes, ds_list):
        M = matrices[ds]
        im = ax.imshow(M, vmin=0, vmax=1, cmap='RdYlBu_r', aspect='equal')
        ax.set_xticks(range(len(ALGS)))
        ax.set_yticks(range(len(ALGS)))
        ax.set_xticklabels(ALGS, rotation=30, ha='right', fontsize=9)
        ax.set_yticklabels(ALGS, fontsize=9)
        ax.set_title(ds, fontsize=11)
        ax.set_xlabel('B (covered)')
        if ax is axes[0]:
            ax.set_ylabel('A (cover)')
        for i in range(len(ALGS)):
            for j in range(len(ALGS)):
                v = M[i, j]
                color = 'white' if (v < 0.25 or v > 0.75) else 'black'
                ax.text(j, i, f"{v:.2f}", ha='center', va='center',
                        color=color, fontsize=8)
        # Highlight HMOSSA row (i=0)
        ax.add_patch(plt.Rectangle((-0.5, -0.5), len(ALGS), 1,
                                    fill=False, edgecolor='black',
                                    linewidth=2))

    fig.suptitle('Coverage C(A, B): fraction of B-solutions weakly dominated by A '
                 '(higher in HMOSSA row = better)', y=1.02, fontsize=11)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label('C(A, B)')

    fig.savefig(OUT, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {OUT}")

    # also print a compact summary of HMOSSA's row across datasets
    print("\nHMOSSA coverage row (C(HMOSSA, B)):")
    print(f"{'dataset':<10}" + ''.join(f"{b:>10}" for b in ALGS))
    for ds in ds_list:
        M = matrices[ds]
        print(f"{ds:<10}" + ''.join(f"{M[0, j]:>10.3f}" for j in range(len(ALGS))))


if __name__ == '__main__':
    main()

"""
wilcoxon_tests.py
Wilcoxon signed-rank tests (R3.2 statistical significance).
No scipy dependency: signed-rank statistic with normal approximation
(continuity-corrected), tie/zero handling per standard convention.

Runs two analyses when the data files are present:
  1. Main comparison: HMOSSA vs each baseline, paired over seeds, per dataset,
     on HV (higher better) and Sec (lower better).
  2. Ablation: Full vs each leave-one-out variant, on HV.
"""

import os
import csv
import math
import itertools
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CMP = os.path.join(HERE, 'results', 'compare', 'compare_perseed.csv')
ABL = os.path.join(HERE, 'results', 'ablation', 'ablation_metrics_long.csv')


def wilcoxon_signed_rank(x, y):
    """Paired Wilcoxon signed-rank test. Returns (W, z, p_two_sided).
    Normal approximation with continuity correction; zero-differences dropped."""
    diffs = [a - b for a, b in zip(x, y) if (a - b) != 0]
    n = len(diffs)
    if n == 0:
        return float('nan'), float('nan'), float('nan')
    mags = sorted(((abs(d), (d > 0)) for d in diffs), key=lambda t: t[0])
    # average ranks for ties
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and mags[j][0] == mags[i][0]:
            j += 1
        avg = (i + 1 + j) / 2.0  # average of ranks (1-based) for tie group
        for k in range(i, j):
            ranks[k] = avg
        i = j
    W_plus = sum(r for r, (_, pos) in zip(ranks, mags) if pos)
    W_minus = sum(r for r, (_, pos) in zip(ranks, mags) if not pos)
    W = min(W_plus, W_minus)
    # Exact two-sided p by enumerating 2^n sign assignments (n small); this is
    # more accurate than the normal approximation for the 10-seed samples here
    # and is what the manuscript reports.
    if n <= 20:
        le = ge = 0
        for combo in itertools.product((0, 1), repeat=n):
            wp = sum(ranks[k] for k in range(n) if combo[k])
            if wp <= W_plus:
                le += 1
            if wp >= W_plus:
                ge += 1
        p = 2.0 * min(le, ge) / (2 ** n)
        return W, float('nan'), min(1.0, p)
    mu = n * (n + 1) / 4.0
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sigma == 0:
        return W, float('nan'), float('nan')
    z = (W - mu + 0.5) / sigma  # continuity correction toward mean
    p = 2.0 * 0.5 * math.erfc(abs(z) / math.sqrt(2))
    return W, z, min(1.0, p)


def holm_bonferroni(pvals):
    """Holm-Bonferroni step-down on a list of p-values.
    Returns the number rejected at alpha=0.05 and the adjusted p-values."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    n_rej = 0
    still = True
    for k, idx in enumerate(order):
        running = max(running, (m - k) * pvals[idx])
        adj[idx] = min(1.0, running)
        if still and pvals[idx] <= 0.05 / (m - k):
            n_rej += 1
        else:
            still = False
    return n_rej, adj


def stars(p):
    if p != p:  # nan
        return 'n/a'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def load_perseed(path, key_cols, metric):
    """Return dict (dataset, group) -> [metric per seed (seed-sorted)]."""
    data = defaultdict(list)
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        data[(r[key_cols[0]], r[key_cols[1]])].append((int(r['seed']), float(r[metric])))
    return {k: [v for _, v in sorted(vs)] for k, vs in data.items()}


def main():
    print("=" * 70)
    print("WILCOXON SIGNED-RANK TESTS (R3.2)  | ** p<0.01, * p<0.05, ns otherwise")
    print("=" * 70)

    # ---- 1. Main comparison: HMOSSA vs baselines ----
    if os.path.exists(CMP):
        datasets = []
        for r in csv.DictReader(open(CMP)):
            if r['dataset'] not in datasets:
                datasets.append(r['dataset'])
        for metric, better in [('HV', 'higher'), ('Sec', 'lower')]:
            d = load_perseed(CMP, ('dataset', 'algorithm'), metric)
            print(f"\n[Main] HMOSSA vs baselines on {metric} ({better} better)"
                  f"  [exact p]")
            print(f"{'dataset':<10}{'vs MSSA':>12}{'vs MPSO':>12}"
                  f"{'vs MOEAD':>12}{'vs COSA':>12}")
            fam_p = []
            for ds in datasets:
                h = d.get((ds, 'HMOSSA'))
                cells = [ds]
                for b in ['MSSA', 'MPSO', 'MOEAD', 'COSA']:
                    bb = d.get((ds, b))
                    if h and bb:
                        _, _, p = wilcoxon_signed_rank(h, bb)
                        fam_p.append(p)
                        cells.append(f"{stars(p)}({p:.3f})")
                    else:
                        cells.append('-')
                print(f"{cells[0]:<10}{cells[1]:>12}{cells[2]:>12}"
                      f"{cells[3]:>12}{cells[4]:>12}")
            if fam_p:
                n_rej, _ = holm_bonferroni(fam_p)
                n_raw = sum(1 for p in fam_p if p < 0.05)
                print(f"  Holm-Bonferroni ({len(fam_p)} tests): "
                      f"raw {n_raw}/{len(fam_p)} significant, "
                      f"Holm {n_rej}/{len(fam_p)} significant at alpha=0.05")
    else:
        print("\n[Main] compare_perseed.csv not found yet (run run_compare.py).")

    # ---- 2. Ablation: Full vs each variant, on HV / Makespan / Sec ----
    if os.path.exists(ABL):
        datasets = []
        for r in csv.DictReader(open(ABL)):
            if r['dataset'] not in datasets:
                datasets.append(r['dataset'])
        variants = ['w/o HEFT', 'w/o Chaos', 'w/o AdaptPD', 'w/o Firefly']
        for metric in ['HV', 'Makespan', 'Sec', 'GD', 'IGD', 'Spacing']:
            d = load_perseed(ABL, ('dataset', 'variant'), metric)
            print(f"\n[Ablation] Full vs each variant on {metric}")
            print(f"{'dataset':<10}" + ''.join(f"{v:>16}" for v in variants))
            for ds in datasets:
                full = d.get((ds, 'Full'))
                cells = [ds]
                for v in variants:
                    vv = d.get((ds, v))
                    if full and vv:
                        _, _, p = wilcoxon_signed_rank(full, vv)
                        cells.append(f"{stars(p)}({p:.3f})")
                    else:
                        cells.append('-')
                print(f"{cells[0]:<10}" + ''.join(f"{c:>16}" for c in cells[1:]))
    else:
        print("\n[Ablation] ablation_metrics_long.csv not found.")


if __name__ == '__main__':
    main()

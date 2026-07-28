"""
run_compare.py
Main comparison of HMOSSA vs baselines (MSSA, MPSO, MOEAD, COSA) after the
discrete redesign. Addresses R1.3 (does HMOSSA actually compete?).

Per (dataset, algorithm) we run N_SEEDS seeds and report mean+/-std of
HV, GD, IGD, best Makespan/Cost/Sec, runtime, plus an averaged C-metric matrix.
"""

import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS_DIR = os.path.join(HERE, 'results', 'compare')
os.makedirs(RESULTS_DIR, exist_ok=True)

from cloud_env import CloudEnvironment
from evaluator import Evaluator
from algorithms import run_algorithm
from metrics import compute_all_metrics
import run_ablation as ra  # reuse dataset construction

BASE_SEED = 42
N_SEEDS = int(os.environ.get('NSEEDS', '3'))
N_POP = 50
MAX_ITER = 100
ALGS = ['HMOSSA', 'MSSA', 'MPSO', 'MOEAD', 'COSA']


def main():
    t0 = time.time()
    print(f"Comparison | seeds={N_SEEDS}, N={N_POP}, maxIter={MAX_ITER}")
    datasets = ra.load_datasets()
    env = CloudEnvironment()

    # per (ds, alg): lists across seeds
    rec = {}
    for ds_name, wf in datasets.items():
        ev = Evaluator(wf, env)
        print(f"\n=== {ds_name} ({wf.n_tasks} tasks) ===")
        # collect per-seed archives for all algs to compute shared metrics
        for s in range(N_SEEDS):
            seed = BASE_SEED + s
            objs_by_alg = {}
            best_by_alg = {}
            rt_by_alg = {}
            for alg in ALGS:
                archive, rt = run_algorithm(alg, ev, rng_seed=seed,
                                            N=N_POP, maxIter=MAX_ITER)
                o = archive.get_all_objectives()
                objs_by_alg[alg] = o
                best_by_alg[alg] = o.min(axis=0) if len(o) else np.array([np.nan]*3)
                rt_by_alg[alg] = rt
            m = compute_all_metrics(objs_by_alg, ds_name)
            for alg in ALGS:
                key = (ds_name, alg)
                rec.setdefault(key, {'HV': [], 'GD': [], 'IGD': [],
                                     'MS': [], 'Cost': [], 'Sec': [], 'RT': [],
                                     'C': {b: [] for b in ALGS}})
                rec[key]['HV'].append(m['HV'][alg])
                rec[key]['GD'].append(m['GD'][alg])
                rec[key]['IGD'].append(m['IGD'][alg])
                rec[key]['MS'].append(best_by_alg[alg][0])
                rec[key]['Cost'].append(best_by_alg[alg][1])
                rec[key]['Sec'].append(best_by_alg[alg][2])
                rec[key]['RT'].append(rt_by_alg[alg])
                for b in ALGS:
                    rec[key]['C'][b].append(m['C_metric'][alg].get(b, 0.0))
            print(f"  seed {seed} done")

    # ---- print + save summary ----
    def ms(vals):
        v = np.array([x for x in vals if np.isfinite(x)], dtype=float)
        return (v.mean(), v.std()) if len(v) else (float('nan'), float('nan'))

    lines = []
    for ds_name in datasets:
        hdr = f"\nDataset: {ds_name}"
        print(hdr); lines.append(hdr)
        col = f"{'Alg':<9}{'HV':>14}{'GD':>14}{'IGD':>14}{'Sec':>14}{'RT(s)':>9}"
        print(col); lines.append(col)
        for alg in ALGS:
            r = rec[(ds_name, alg)]
            hv = ms(r['HV']); gd = ms(r['GD']); igd = ms(r['IGD'])
            sec = ms(r['Sec']); rt = ms(r['RT'])
            row = (f"{alg:<9}{hv[0]:>7.3f}±{hv[1]:<5.3f}"
                   f"{gd[0]:>7.3f}±{gd[1]:<5.3f}{igd[0]:>7.3f}±{igd[1]:<5.3f}"
                   f"{sec[0]:>8.2f}±{sec[1]:<5.2f}{rt[0]:>8.1f}")
            print(row); lines.append(row)

    out = os.path.join(RESULTS_DIR, 'compare_summary.txt')
    with open(out, 'w') as f:
        f.write('\n'.join(lines))

    # CSV
    csvp = os.path.join(RESULTS_DIR, 'compare_summary.csv')
    with open(csvp, 'w') as f:
        f.write('dataset,algorithm,HV_mean,HV_std,GD_mean,GD_std,IGD_mean,IGD_std,'
                'Makespan_mean,Cost_mean,Sec_mean,Sec_std,Runtime_mean\n')
        for ds_name in datasets:
            for alg in ALGS:
                r = rec[(ds_name, alg)]
                hv = ms(r['HV']); gd = ms(r['GD']); igd = ms(r['IGD'])
                msv = ms(r['MS']); cost = ms(r['Cost']); sec = ms(r['Sec']); rt = ms(r['RT'])
                f.write(f"{ds_name},{alg},{hv[0]:.4f},{hv[1]:.4f},{gd[0]:.4f},{gd[1]:.4f},"
                        f"{igd[0]:.4f},{igd[1]:.4f},{msv[0]:.2f},{cost[0]:.4f},"
                        f"{sec[0]:.4f},{sec[1]:.4f},{rt[0]:.1f}\n")

    # per-seed long form (for Wilcoxon significance tests, R3.2)
    longp = os.path.join(RESULTS_DIR, 'compare_perseed.csv')
    with open(longp, 'w') as f:
        f.write('dataset,algorithm,seed,HV,GD,IGD,Makespan,Cost,Sec,Runtime\n')
        for ds_name in datasets:
            for alg in ALGS:
                r = rec[(ds_name, alg)]
                for k in range(len(r['HV'])):
                    f.write(f"{ds_name},{alg},{BASE_SEED+k},{r['HV'][k]:.4f},"
                            f"{r['GD'][k]:.4f},{r['IGD'][k]:.4f},{r['MS'][k]:.2f},"
                            f"{r['Cost'][k]:.4f},{r['Sec'][k]:.4f},{r['RT'][k]:.1f}\n")

    # averaged C-metric matrix (paper Fig. 6)
    cmp = os.path.join(RESULTS_DIR, 'compare_cmetric.csv')
    with open(cmp, 'w') as f:
        f.write('dataset,A,B,C_AB_mean\n')
        for ds_name in datasets:
            for a in ALGS:
                ra_ = rec[(ds_name, a)]
                for b in ALGS:
                    vals = ra_['C'][b]
                    cm = float(np.mean(vals)) if vals else 0.0
                    f.write(f"{ds_name},{a},{b},{cm:.4f}\n")

    # per-seed C-metric (for std / Wilcoxon over C(A,B))
    cmp_ps = os.path.join(RESULTS_DIR, 'compare_cmetric_perseed.csv')
    with open(cmp_ps, 'w') as f:
        f.write('dataset,A,B,seed,C_AB\n')
        for ds_name in datasets:
            for a in ALGS:
                ra_ = rec[(ds_name, a)]
                for b in ALGS:
                    for k, v in enumerate(ra_['C'][b]):
                        f.write(f"{ds_name},{a},{b},{BASE_SEED+k},{v:.4f}\n")

    print(f"\nSaved: {out}\nSaved: {csvp}\nSaved: {longp}\nSaved: {cmp}\nSaved: {cmp_ps}")
    print(f"Total: {time.time()-t0:.1f}s")


if __name__ == '__main__':
    main()

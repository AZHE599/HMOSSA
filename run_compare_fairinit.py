"""
run_compare_fairinit.py
Initialization-fair re-run of the main comparison: every baseline
(MSSA, MPSO, MOEAD, COSA) is given the SAME HEFT warm start as HMOSSA
(heft_init=True). Addresses the reviewer concern that HMOSSA's advantage
might come from its HEFT warm start rather than its search operators.

HMOSSA is unchanged (it always warm-starts), so its numbers reproduce the
main comparison; only the baselines change. Results are written to a separate
directory so the original (random-init baseline) results are preserved.

Usage:  NSEEDS=10 python run_compare_fairinit.py
"""

import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS_DIR = os.path.join(HERE, 'results', 'compare_fairinit')
os.makedirs(RESULTS_DIR, exist_ok=True)

from cloud_env import CloudEnvironment
from evaluator import Evaluator
from algorithms import run_algorithm
from metrics import compute_all_metrics
import run_ablation as ra

BASE_SEED = 42
N_SEEDS = int(os.environ.get('NSEEDS', '3'))
N_POP = 50
MAX_ITER = 100
ALGS = ['HMOSSA', 'MSSA', 'MPSO', 'MOEAD', 'COSA']
# HMOSSA already warm-starts; baselines get the same warm start here.
HEFT_INIT = True


def main():
    t0 = time.time()
    print(f"Fair-init comparison | seeds={N_SEEDS}, N={N_POP}, maxIter={MAX_ITER}, "
          f"heft_init(baselines)={HEFT_INIT}")
    datasets = ra.load_datasets()
    env = CloudEnvironment()

    rec = {}
    for ds_name, wf in datasets.items():
        ev = Evaluator(wf, env)
        print(f"\n=== {ds_name} ({wf.n_tasks} tasks) ===")
        for s in range(N_SEEDS):
            seed = BASE_SEED + s
            objs_by_alg = {}
            best_by_alg = {}
            rt_by_alg = {}
            for alg in ALGS:
                # HMOSSA ignores heft_init (always warm-starts); baselines use it.
                archive, rt = run_algorithm(alg, ev, rng_seed=seed,
                                            N=N_POP, maxIter=MAX_ITER,
                                            heft_init=HEFT_INIT)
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

    with open(os.path.join(RESULTS_DIR, 'compare_summary.txt'), 'w') as f:
        f.write('\n'.join(lines))

    with open(os.path.join(RESULTS_DIR, 'compare_summary.csv'), 'w') as f:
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

    with open(os.path.join(RESULTS_DIR, 'compare_perseed.csv'), 'w') as f:
        f.write('dataset,algorithm,seed,HV,GD,IGD,Makespan,Cost,Sec,Runtime\n')
        for ds_name in datasets:
            for alg in ALGS:
                r = rec[(ds_name, alg)]
                for k in range(len(r['HV'])):
                    f.write(f"{ds_name},{alg},{BASE_SEED+k},{r['HV'][k]:.4f},"
                            f"{r['GD'][k]:.4f},{r['IGD'][k]:.4f},{r['MS'][k]:.2f},"
                            f"{r['Cost'][k]:.4f},{r['Sec'][k]:.4f},{r['RT'][k]:.1f}\n")

    with open(os.path.join(RESULTS_DIR, 'compare_cmetric.csv'), 'w') as f:
        f.write('dataset,A,B,C_AB_mean\n')
        for ds_name in datasets:
            for a in ALGS:
                ra_ = rec[(ds_name, a)]
                for b in ALGS:
                    vals = ra_['C'][b]
                    cm = float(np.mean(vals)) if vals else 0.0
                    f.write(f"{ds_name},{a},{b},{cm:.4f}\n")

    print(f"\nSaved to {RESULTS_DIR}")
    print(f"Total: {time.time()-t0:.1f}s")


if __name__ == '__main__':
    main()

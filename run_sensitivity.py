"""
run_sensitivity.py
Security-level distribution sensitivity (reviewer concern P1-c).
Sweeps the security-level beta-coefficient (L1=L2=beta, L3=1-2*beta) over
{0.05, 0.10, 0.15, 0.20} and checks that HMOSSA's HV / Sec advantage over the
strongest baseline (MOEA/D) is robust to the sensitive-data mix.

The paper's mainline uses beta=0.10 (L1=L2=10%, L3=80%).

Usage:  NSEEDS=5 python run_sensitivity.py
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS_DIR = os.path.join(HERE, 'results', 'sensitivity')
os.makedirs(RESULTS_DIR, exist_ok=True)

from workflow_parser import parse_workflow, merge_workflows, assign_security_levels
from cloud_env import CloudEnvironment
from evaluator import Evaluator
from algorithms import run_algorithm
from metrics import compute_all_metrics
from run_ablation import DATASET_DIR, BASE_SEED

N_SEEDS = int(os.environ.get('NSEEDS', '5'))
N_POP, MAX_ITER = 50, 100
BETAS = [0.05, 0.10, 0.15, 0.20]
ALGS = ['HMOSSA', 'MOEAD']

SMALL = {'Inspiral_50': 'Inspiral_50.xml', 'Epigenomics_46': 'Epigenomics_46.xml',
         'CyberShake_50': 'CyberShake_50.xml', 'Sipht_60': 'Sipht_60.xml'}
LARGE = {'Inspiral_100': 'Inspiral_100.xml', 'Epigenomics_100': 'Epigenomics_100.xml',
         'CyberShake_100': 'CyberShake_100.xml', 'Sipht_100': 'Sipht_100.xml'}


def build_datasets(beta):
    """Rebuild the four bundles with a given security-level beta-coefficient."""
    rng = np.random.RandomState(BASE_SEED)

    def load(file_dict, dup=False):
        wfs = []
        for k, fn in file_dict.items():
            wf = parse_workflow(os.path.join(DATASET_DIR, fn), workflow_name=k)
            assign_security_levels(wf, rng=np.random.RandomState(BASE_SEED), beta_coef=beta)
            wfs.append(wf)
            if dup:
                wf2 = parse_workflow(os.path.join(DATASET_DIR, fn), workflow_name=k + '_2')
                assign_security_levels(wf2, rng=np.random.RandomState(BASE_SEED), beta_coef=beta)
                wfs.append(wf2)
        return wfs

    out = {}
    for name, fdict, dup in [('D-4-50', SMALL, False), ('D-4-100', LARGE, False),
                             ('D-8-50', SMALL, True), ('D-8-100', LARGE, True)]:
        merged, _ = merge_workflows(load(fdict, dup), rng=rng)
        assign_security_levels(merged, rng=np.random.RandomState(BASE_SEED), beta_coef=beta)
        out[name] = merged
    return out


def main():
    t0 = time.time()
    env = CloudEnvironment()
    rows = []
    for beta in BETAS:
        l3 = 1 - 2 * beta
        print(f"\n########## beta={beta} (L1=L2={beta:.0%}, L3={l3:.0%}) ##########")
        datasets = build_datasets(beta)
        for ds_name, wf in datasets.items():
            ev = Evaluator(wf, env)
            per = {a: {'HV': [], 'Sec': []} for a in ALGS}
            for s in range(N_SEEDS):
                seed = BASE_SEED + s
                objs = {}
                for a in ALGS:
                    arc, _ = run_algorithm(a, ev, rng_seed=seed, N=N_POP, maxIter=MAX_ITER)
                    objs[a] = arc.get_all_objectives()
                m = compute_all_metrics(objs, ds_name)
                for a in ALGS:
                    per[a]['HV'].append(m['HV'][a])
                    o = objs[a]
                    per[a]['Sec'].append(o.min(axis=0)[2] if len(o) else np.nan)
            def mean(v):
                v = [x for x in v if np.isfinite(x)]
                return float(np.mean(v)) if v else float('nan')
            hv_h, hv_m = mean(per['HMOSSA']['HV']), mean(per['MOEAD']['HV'])
            sec_h, sec_m = mean(per['HMOSSA']['Sec']), mean(per['MOEAD']['Sec'])
            hv_win = 'Y' if hv_h > hv_m else 'N'
            sec_win = 'Y' if sec_h < sec_m else 'N'
            print(f"  {ds_name:<9} HV H/M={hv_h:.3f}/{hv_m:.3f} [{hv_win}]  "
                  f"Sec H/M={sec_h:.2f}/{sec_m:.2f} [{sec_win}]")
            rows.append((beta, ds_name, hv_h, hv_m, sec_h, sec_m, hv_win, sec_win))

    with open(os.path.join(RESULTS_DIR, 'sensitivity_summary.csv'), 'w') as f:
        f.write('beta,L3,dataset,HV_HMOSSA,HV_MOEAD,Sec_HMOSSA,Sec_MOEAD,HV_win,Sec_win\n')
        for beta, ds, hvh, hvm, sch, scm, hw, sw in rows:
            f.write(f"{beta},{1-2*beta:.2f},{ds},{hvh:.4f},{hvm:.4f},{sch:.4f},{scm:.4f},{hw},{sw}\n")
    hv_wins = sum(1 for r in rows if r[6] == 'Y')
    sec_wins = sum(1 for r in rows if r[7] == 'Y')
    print(f"\n=== HMOSSA wins: HV {hv_wins}/{len(rows)}, Sec {sec_wins}/{len(rows)} "
          f"across {len(BETAS)} distributions x 4 datasets ===")
    print(f"Saved. Total {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()

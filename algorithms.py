"""
algorithms.py
Five multi-objective optimization algorithms for workflow scheduling:
1. HMOSSA - Hybrid Multi-Objective Salp Swarm Algorithm (proposed)
2. MSSA   - Multi-objective Salp Swarm Algorithm (baseline)
3. MPSO   - Multi-objective PSO
4. MOEA/D - MOEA with decomposition
5. COSA   - Chaotic Owl Search Algorithm
"""

import numpy as np
from collections import defaultdict
import time


# ========== Pareto utility functions ==========

def dominates(a, b):
    """Returns True if a dominates b (a is at least as good on all, better on one)."""
    return np.all(a <= b) and np.any(a < b)


def non_dominated_sort(objectives):
    """Return indices of non-dominated solutions."""
    n = len(objectives)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and dominates(objectives[j], objectives[i]):
                dominated[i] = True
                break
    return np.where(~dominated)[0]


def fast_non_dominated_sort(objectives):
    """
    NSGA-II fast non-dominated sort.
    Returns list of fronts (each front is list of indices).
    """
    n = len(objectives)
    S = [[] for _ in range(n)]  # solutions dominated by i
    n_dom = np.zeros(n, dtype=int)  # domination count of i
    fronts = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(objectives[i], objectives[j]):
                S[i].append(j)
            elif dominates(objectives[j], objectives[i]):
                n_dom[i] += 1
        if n_dom[i] == 0:
            fronts[0].append(i)

    k = 0
    while fronts[k]:
        next_front = []
        for i in fronts[k]:
            for j in S[i]:
                n_dom[j] -= 1
                if n_dom[j] == 0:
                    next_front.append(j)
        k += 1
        fronts.append(next_front)

    return fronts[:-1]  # Remove empty last front


def crowding_distance(objectives, front):
    """Compute crowding distance for solutions in a front."""
    n = len(front)
    if n <= 2:
        return np.full(n, np.inf)

    dist = np.zeros(n)
    n_obj = objectives.shape[1]

    for obj_idx in range(n_obj):
        vals = objectives[front, obj_idx]
        order = np.argsort(vals)
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        val_range = vals[order[-1]] - vals[order[0]]
        if val_range == 0:
            continue
        for i in range(1, n - 1):
            dist[order[i]] += (vals[order[i + 1]] - vals[order[i - 1]]) / val_range

    return dist


# ========== Archive (Pareto archive with grid-based diversity) ==========

class Archive:
    def __init__(self, max_size=100, n_obj=3, n_grid=10):
        self.max_size = max_size
        self.n_obj = n_obj
        self.n_grid = n_grid
        self.solutions = []    # list of individuals
        self.objectives = []   # list of objective vectors

    def add(self, individual, obj):
        """Try to add solution to archive."""
        # Check if dominated by any existing solution
        for existing_obj in self.objectives:
            if dominates(np.array(existing_obj), np.array(obj)):
                return False  # Dominated, don't add

        # Remove solutions dominated by new solution
        to_remove = []
        for idx, existing_obj in enumerate(self.objectives):
            if dominates(np.array(obj), np.array(existing_obj)):
                to_remove.append(idx)

        for idx in sorted(to_remove, reverse=True):
            self.solutions.pop(idx)
            self.objectives.pop(idx)

        self.solutions.append(individual.copy())
        self.objectives.append(list(obj))

        # Maintain max size using grid crowding
        if len(self.solutions) > self.max_size:
            self._prune()

        return True

    def _prune(self):
        """Remove most crowded solution using grid density."""
        if len(self.solutions) <= self.max_size:
            return

        objs = np.array(self.objectives)
        # Assign grid cells
        grid_count = defaultdict(int)
        grid_idx = []

        obj_min = objs.min(axis=0)
        obj_max = objs.max(axis=0)
        obj_range = obj_max - obj_min + 1e-10

        for i in range(len(self.solutions)):
            cell = tuple(
                int(((objs[i, j] - obj_min[j]) / obj_range[j]) * self.n_grid)
                for j in range(self.n_obj)
            )
            grid_idx.append(cell)
            grid_count[cell] += 1

        # Find most crowded cell, remove one from it (deterministic tie-break by
        # lowest index, so results are reproducible for a fixed seed).
        max_count = max(grid_count.values())
        crowded = [i for i, cell in enumerate(grid_idx) if grid_count[cell] == max_count]
        remove_idx = crowded[0]

        self.solutions.pop(remove_idx)
        self.objectives.pop(remove_idx)

    def get_leader(self, rng):
        """Select a leader from archive using grid roulette (less crowded preferred)."""
        if not self.solutions:
            return None, None

        objs = np.array(self.objectives)
        grid_count = defaultdict(int)
        grid_idx = []

        obj_min = objs.min(axis=0)
        obj_max = objs.max(axis=0)
        obj_range = obj_max - obj_min + 1e-10

        for i in range(len(self.solutions)):
            cell = tuple(
                int(((objs[i, j] - obj_min[j]) / obj_range[j]) * self.n_grid)
                for j in range(self.n_obj)
            )
            grid_idx.append(cell)
            grid_count[cell] += 1

        # Inverse density weights
        weights = np.array([1.0 / grid_count[cell] for cell in grid_idx])
        weights /= weights.sum()
        idx = rng.choice(len(self.solutions), p=weights)
        return self.solutions[idx], np.array(self.objectives[idx])

    def get_all_objectives(self):
        return np.array(self.objectives) if self.objectives else np.empty((0, self.n_obj))

    def get_all_solutions(self):
        return [s.copy() for s in self.solutions]

    def size(self):
        return len(self.solutions)


def chebyshev_chaos(dim, n, rng):
    """Generate n points using Chebyshev chaotic map in [0,1]^dim."""
    result = np.zeros((n, dim))
    x = rng.rand()
    for i in range(n):
        row = np.zeros(dim)
        for j in range(dim):
            x = np.cos(j * np.arccos(x) + 0.5)
            row[j] = (x + 1) / 2.0  # map to [0,1]
        result[i] = row
    return result


# ========== 1. HMOSSA ==========

class HMOSSA:
    """
    Hybrid Multi-Objective Salp Swarm Algorithm.
    Combines SSA with firefly perturbation, HEFT initialization,
    Chebyshev chaos, and adaptive PD.
    """

    def __init__(self, evaluator, N=50, maxIter=100,
                 PD=0.3, PS=0.2, archive_size=100,
                 beta0=1.0, gamma_fw=0.1, alpha0=0.2, delta=0.97,
                 k_pd=0.5, rng=None,
                 use_heft=True, use_chaos=True,
                 use_adaptive_pd=False, use_firefly=True,
                 pd_stagnation=False, chaos_scout=True,
                 stagnation_K=5, pd_high=0.55, pd_low=0.25,
                 track_convergence=False, snapshot_every=5):
        self.ev = evaluator
        self.N = N
        self.maxIter = maxIter
        self.PD = PD
        self.PS = PS
        self.archive_size = archive_size
        self.beta0 = beta0
        self.gamma = gamma_fw
        self.alpha0 = alpha0
        self.delta = delta
        self.k_pd = k_pd  # control parameter for adaptive discoverer ratio (Eq. 29)
        self.dim = 2 * evaluator.n_tasks
        self.rng = rng if rng is not None else np.random.RandomState(42)
        # Ablation switches (all True => full HMOSSA, default behaviour unchanged)
        self.use_heft = use_heft
        self.use_chaos = use_chaos
        self.use_adaptive_pd = use_adaptive_pd
        self.use_firefly = use_firefly
        # A2 / C1 improvement variants (off by default; do not change baseline runs)
        self.pd_stagnation = pd_stagnation       # A2: replace Q-adaptive PD with stagnation-triggered switching
        self.chaos_scout = chaos_scout           # C1: drive scout step with chaos sequence (used every iter)
        self.stagnation_K = stagnation_K
        self.pd_high = pd_high
        self.pd_low = pd_low
        # Convergence tracking: list of (iteration, archive_objectives ndarray)
        self.track_convergence = track_convergence
        self.snapshot_every = snapshot_every
        self.conv_snapshots = []

    # ---- Discrete operators (problem-native, replace continuous SSA formulas) ----
    # An individual is [cloud_0..cloud_{T-1}, vm_0..vm_{T-1}]; the natural unit is
    # the per-task assignment (cloud_t, vm_t). All operators work on whole-task
    # blocks and respect the L1 privacy constraint via ev.repair afterwards.

    def _mutate(self, ind, rate, rng):
        """Reassign roughly a `rate` fraction of tasks to random feasible VMs.
        Discrete analogue of an exploratory move (replaces continuous random jump)."""
        child = ind.copy()
        n = self.ev.n_tasks
        env = self.ev.env
        for t in range(n):
            if rng.rand() < rate:
                if t in self.ev.l1_tasks:
                    cid = 0
                else:
                    cid = rng.randint(0, env.n_clouds)
                child[t] = cid
                child[n + t] = rng.randint(0, env.n_vms_in_cloud(cid))
        return child

    def _mutate_chaos(self, ind, rate, rng):
        """C1 variant of _mutate: chaos sequence drives the mutation decisions
        (which task to mutate + which cloud/VM). Used by scout step when
        chaos_scout flag is on, so chaos is applied every iteration."""
        child = ind.copy()
        n = self.ev.n_tasks
        env = self.ev.env
        # 3 chaos values per task: trigger, cloud-pick, vm-pick
        chaos = chebyshev_chaos(3 * n, 1, rng)[0]
        for t in range(n):
            if chaos[3 * t] < rate:
                if t in self.ev.l1_tasks:
                    cid = 0
                else:
                    cid = int(chaos[3 * t + 1] * env.n_clouds) % env.n_clouds
                child[t] = cid
                n_vms = env.n_vms_in_cloud(cid)
                child[n + t] = int(chaos[3 * t + 2] * n_vms) % n_vms
        return child

    def _crossover_toward(self, ind, guide, prob, rng):
        """Adopt the (cloud, vm) assignment of a `prob` fraction of tasks from a
        brighter guiding solution. Discrete analogue of attraction."""
        child = ind.copy()
        n = self.ev.n_tasks
        for t in range(n):
            if rng.rand() < prob:
                child[t] = guide[t]
                child[n + t] = guide[n + t]
        return child

    def _hamming_frac(self, a, b):
        """Fraction of tasks whose cloud assignment differs (normalized distance)."""
        n = self.ev.n_tasks
        return float(np.mean(a[:n] != b[:n]))

    def _archive_contribution_Q(self, new_objs, archive):
        """Adaptive discoverer-ratio signal, Eqs. (26)-(28).
        For each newly generated solution, accumulate the normalized objective
        improvement over every archived solution it dominates; Q is the max."""
        arc = archive.get_all_objectives()
        if len(arc) == 0:
            return 0.0
        fmin = arc.min(axis=0)
        fmax = arc.max(axis=0)
        frange = fmax - fmin
        frange[frange == 0] = 1.0
        best_C = 0.0
        for xi in new_objs:
            C = 0.0
            for x in arc:
                if dominates(xi, x):  # xi dominates archived x -> Eq. (27)
                    C += float(np.mean(np.abs(xi - x) / frange))
            if C > best_C:
                best_C = C
        return best_C

    def _init_population(self):
        dim = self.dim
        N = self.N
        ev = self.ev

        pop = np.zeros((N, dim))
        n_first = N // 2

        # First half: HEFT-based initialization (or random if ablated)
        if self.use_heft:
            heft_base = ev.heft_schedule()
            for i in range(n_first):
                # Perturb HEFT solution slightly
                ind = heft_base.copy()
                if i > 0:
                    # Randomly perturb some genes
                    n_perturb = max(1, int(0.2 * dim))
                    perturb_idx = self.rng.choice(dim, n_perturb, replace=False)
                    for idx in perturb_idx:
                        if idx < ev.n_tasks:
                            if idx not in ev.l1_tasks:
                                ind[idx] = self.rng.randint(0, ev.env.n_clouds)
                        else:
                            tid = idx - ev.n_tasks
                            cid = int(ind[tid])
                            ind[idx] = self.rng.randint(0, ev.env.n_vms_in_cloud(cid))
                pop[i] = ev.repair(ind)
        else:
            for i in range(n_first):
                pop[i] = ev.random_individual(self.rng)

        # Second half: Chebyshev chaotic initialization (or random if ablated)
        n_second = N - n_first
        if self.use_chaos:
            chaos_pts = chebyshev_chaos(dim, n_second, self.rng)
            for i in range(n_second):
                raw = chaos_pts[i]
                ind = np.zeros(dim)
                n_tasks = ev.n_tasks
                for tid in range(n_tasks):
                    if tid in ev.l1_tasks:
                        cid = 0
                    else:
                        cid = int(raw[tid] * ev.env.n_clouds) % ev.env.n_clouds
                    ind[tid] = cid
                    n_vms = ev.env.n_vms_in_cloud(cid)
                    ind[n_tasks + tid] = int(raw[n_tasks + tid] * n_vms) % n_vms
                pop[n_first + i] = ev.repair(ind)
        else:
            for i in range(n_second):
                pop[n_first + i] = ev.random_individual(self.rng)

        return pop

    def run(self):
        ev = self.ev
        rng = self.rng
        N, maxIter = self.N, self.maxIter
        dim = self.dim

        pop = self._init_population()
        objs = ev.evaluate_batch(pop)

        archive = Archive(max_size=self.archive_size)
        for i in range(N):
            archive.add(pop[i], objs[i])

        PD = self.PD
        Q = 0.0              # archive-contribution factor from previous iteration (Eq. 28)
        q_running_max = 1e-9  # running maximum of Q, for normalization
        prev_best = np.array([np.inf, np.inf, np.inf])  # for stagnation detection
        stagnation_count = 0

        for iteration in range(maxIter):
            frac = iteration / max(1, maxIter - 1)
            # Decreasing mutation schedule: explore early, exploit late
            mut_hi = 0.30 * (1.0 - frac) + 0.05   # discoverers (exploration)
            mut_lo = 0.10 * (1.0 - frac) + 0.02   # joiners (light refinement)
            mut_scout = 0.40 * (1.0 - frac) + 0.10
            alpha_t = self.alpha0 * (self.delta ** iteration)  # firefly mutation rate

            # Adaptive discoverer ratio: more discoverers when recent improvement is
            # large (explore), fewer when the search stalls (exploit). Maps the
            # normalized archive-contribution Q (Eqs. 26-28) into [PD_min, PD_max].
            if self.pd_stagnation:
                # A2: stagnation-triggered two-phase switching
                PD = self.pd_high if stagnation_count >= self.stagnation_K else self.pd_low
            elif self.use_adaptive_pd:
                PD_min, PD_max = 0.2, 0.5
                qn = min(1.0, Q / (q_running_max + 1e-9))
                PD = PD_min + (PD_max - PD_min) * qn
            else:
                PD = self.PD
            n_discoverers = max(1, int(PD * N))
            n_scouts = max(1, int(self.PS * N))
            n_joiners = max(0, N - n_discoverers - n_scouts)

            # Get a guiding (leader) solution from the archive
            leader, _ = archive.get_leader(rng)
            if leader is None:
                leader = pop[0]

            # Role assignment by quality: best solutions exploit (joiners),
            # mid-quality explore (discoverers), worst restart (scouts).
            fronts = fast_non_dominated_sort(objs)
            order = []
            for fr in fronts:
                cd = crowding_distance(objs, fr)
                order.extend([fr[j] for j in np.argsort(-cd)])
            order = np.array(order)
            joiner_idx = set(order[:n_joiners].tolist())
            scout_idx = set(order[N - n_scouts:].tolist())

            new_pop = pop.copy()
            new_objs = objs.copy()

            for i in range(N):
                base = pop[i].astype(int)
                if i in joiner_idx:
                    # Joiner: learn from the archive leader + light mutation
                    cand = self._crossover_toward(base, leader.astype(int), 0.5, rng)
                    cand = self._mutate(cand, mut_lo, rng)
                elif i in scout_idx:
                    # Scout: vigilant strong mutation (anti-stagnation).
                    # C1: when chaos_scout enabled, drive mutation with Chebyshev
                    # chaos sequence instead of uniform random — uses chaos every iter,
                    # not just at initialization.
                    if self.chaos_scout:
                        cand = self._mutate_chaos(base, mut_scout, rng)
                    else:
                        cand = self._mutate(base, mut_scout, rng)
                else:
                    # Discoverer: exploratory mutation
                    cand = self._mutate(base, mut_hi, rng)

                cand = ev.repair(cand.astype(int))
                o_cand = np.array(ev.evaluate(cand))

                # Discrete firefly perturbation with elitist acceptance (or skip if
                # ablated): adopt part of a brighter archive solution's assignment
                # (attraction beta) plus a decreasing mutation, kept only if it is
                # not dominated by the pre-perturbation candidate.
                if self.use_firefly and archive.size() > 0:
                    g, _ = archive.get_leader(rng)
                    if g is not None:
                        d = self._hamming_frac(base, g.astype(int))
                        beta = self.beta0 * np.exp(-self.gamma * d * d)
                        fly = self._crossover_toward(base, g.astype(int),
                                                     min(0.9, 0.5 * beta + 0.1), rng)
                        fly = self._mutate(fly, alpha_t, rng)
                        fly = ev.repair(fly.astype(int))
                        o_fly = np.array(ev.evaluate(fly))
                        if not dominates(o_cand, o_fly):
                            cand, o_cand = fly, o_fly

                new_pop[i] = cand
                new_objs[i] = o_cand

            # Selection: keep best
            combined = np.vstack([pop, new_pop])
            combined_objs = np.vstack([objs, new_objs])

            # Non-dominated sort + crowding
            fronts = fast_non_dominated_sort(combined_objs)
            selected = []
            for front in fronts:
                if len(selected) + len(front) <= N:
                    selected.extend(front)
                else:
                    cd = crowding_distance(combined_objs, front)
                    cd_order = np.argsort(-cd)
                    needed = N - len(selected)
                    selected.extend([front[j] for j in cd_order[:needed]])
                    break

            pop = combined[selected]
            objs = combined_objs[selected]

            # Update archive
            for i in range(len(pop)):
                archive.add(pop[i], objs[i])

            # Archive-contribution factor for next iteration's discoverer ratio (Eq. 28)
            if self.use_adaptive_pd:
                Q = self._archive_contribution_Q(new_objs, archive)
                q_running_max = max(q_running_max, Q)

            # Stagnation tracking for A2 (pd_stagnation): per-objective best stays unchanged
            if self.pd_stagnation:
                arc = archive.get_all_objectives()
                if len(arc) > 0:
                    cur_best = arc.min(axis=0)
                    if np.all(cur_best >= prev_best - 1e-9):
                        stagnation_count += 1
                    else:
                        stagnation_count = 0
                    prev_best = np.minimum(prev_best, cur_best)

            # Convergence snapshot (for ablation convergence-speed analysis)
            if self.track_convergence and (
                iteration % self.snapshot_every == 0 or iteration == maxIter - 1):
                self.conv_snapshots.append(
                    (iteration, archive.get_all_objectives().astype(np.float32).copy()))

        return archive


def heft_warm_start_half(ev, rng, n_first, dim):
    """Build ``n_first`` HEFT-perturbed individuals.

    Reproduces HMOSSA's first-half initialization exactly (HEFT schedule plus
    ~20%% gene perturbation with L1 repair), so that baselines can be given the
    same warm start for an initialization-fair comparison.
    """
    heft_base = ev.heft_schedule()
    out = []
    for i in range(n_first):
        ind = heft_base.copy()
        if i > 0:
            n_perturb = max(1, int(0.2 * dim))
            perturb_idx = rng.choice(dim, n_perturb, replace=False)
            for idx in perturb_idx:
                if idx < ev.n_tasks:
                    if idx not in ev.l1_tasks:
                        ind[idx] = rng.randint(0, ev.env.n_clouds)
                else:
                    tid = idx - ev.n_tasks
                    cid = int(ind[tid])
                    ind[idx] = rng.randint(0, ev.env.n_vms_in_cloud(cid))
        out.append(ev.repair(ind))
    return out


# ========== 2. MSSA ==========

class MSSA:
    """
    Multi-objective Salp Swarm Algorithm (standard, no firefly, random init).
    """

    def __init__(self, evaluator, N=50, maxIter=100,
                 PD=0.3, PS=0.2, archive_size=100, rng=None, heft_init=False):
        self.ev = evaluator
        self.N = N
        self.maxIter = maxIter
        self.PD = PD
        self.PS = PS
        self.archive_size = archive_size
        self.dim = 2 * evaluator.n_tasks
        self.rng = rng if rng is not None else np.random.RandomState(42)
        self.heft_init = heft_init

    def run(self):
        ev = self.ev
        rng = self.rng
        N, maxIter = self.N, self.maxIter
        dim = self.dim

        # Initialization (optionally HEFT warm-started for a fair comparison)
        if self.heft_init:
            n_first = N // 2
            warm = heft_warm_start_half(ev, rng, n_first, dim)
            rest = [ev.random_individual(rng) for _ in range(N - n_first)]
            pop = np.array(warm + rest)
        else:
            pop = np.array([ev.random_individual(rng) for _ in range(N)])
        objs = ev.evaluate_batch(pop)

        archive = Archive(max_size=self.archive_size)
        for i in range(N):
            archive.add(pop[i], objs[i])

        lb = np.zeros(dim)
        ub_cloud = np.full(ev.n_tasks, ev.env.n_clouds - 1)
        ub_vm = np.full(ev.n_tasks, max(ev.env.n_vms_in_cloud(c) - 1
                                         for c in range(ev.env.n_clouds)))
        ub = np.concatenate([ub_cloud, ub_vm])

        for iteration in range(maxIter):
            c1 = 2 * np.exp(-(4 * iteration / maxIter) ** 2)
            n_discoverers = max(1, int(self.PD * N))
            n_scouts = max(1, int(self.PS * N))

            leader, _ = archive.get_leader(rng)
            if leader is None:
                leader = pop[0]

            new_pop = pop.copy()
            for i in range(N):
                if i < n_discoverers:
                    c2 = rng.rand(dim)
                    c3 = rng.rand(dim)
                    sign = np.where(c3 >= 0.5, 1.0, -1.0)
                    new_pos = leader + sign * c1 * ((ub - lb) * c2 + lb)
                elif i < n_discoverers + n_scouts:
                    new_pos = (pop[i] + pop[i - 1]) / 2.0
                else:
                    if archive.size() > 0:
                        worst_idx = np.argmax([np.sum(o) for o in archive.objectives])
                        worst = archive.solutions[worst_idx]
                        new_pos = pop[i] + rng.randn(dim) * np.abs(pop[i] - worst)
                    else:
                        new_pos = pop[i] + rng.randn(dim) * 0.1

                new_pop[i] = ev.repair(np.round(new_pos).astype(int))

            new_objs = ev.evaluate_batch(new_pop)

            combined = np.vstack([pop, new_pop])
            combined_objs = np.vstack([objs, new_objs])

            fronts = fast_non_dominated_sort(combined_objs)
            selected = []
            for front in fronts:
                if len(selected) + len(front) <= N:
                    selected.extend(front)
                else:
                    cd = crowding_distance(combined_objs, front)
                    cd_order = np.argsort(-cd)
                    needed = N - len(selected)
                    selected.extend([front[j] for j in cd_order[:needed]])
                    break

            pop = combined[selected]
            objs = combined_objs[selected]

            for i in range(len(pop)):
                archive.add(pop[i], objs[i])

        return archive


# ========== 3. MPSO ==========

class MPSO:
    """Multi-objective Particle Swarm Optimization."""

    def __init__(self, evaluator, N=50, maxIter=100,
                 archive_size=100, w=0.4, c1=1.5, c2=1.5, rng=None, heft_init=False):
        self.ev = evaluator
        self.N = N
        self.maxIter = maxIter
        self.archive_size = archive_size
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.dim = 2 * evaluator.n_tasks
        self.rng = rng if rng is not None else np.random.RandomState(42)
        self.heft_init = heft_init

    def run(self):
        ev = self.ev
        rng = self.rng
        N, maxIter = self.N, self.maxIter
        dim = self.dim

        # Initialize (optionally HEFT warm-started for a fair comparison)
        if self.heft_init:
            n_first = N // 2
            warm = heft_warm_start_half(ev, rng, n_first, dim)
            rest = [ev.random_individual(rng) for _ in range(N - n_first)]
            pop = np.array(warm + rest)
        else:
            pop = np.array([ev.random_individual(rng) for _ in range(N)])
        vel = rng.randn(N, dim) * 0.1
        objs = ev.evaluate_batch(pop)

        pbest = pop.copy()
        pbest_objs = objs.copy()

        archive = Archive(max_size=self.archive_size)
        for i in range(N):
            archive.add(pop[i], objs[i])

        ub_cloud = np.full(ev.n_tasks, ev.env.n_clouds - 1.0)
        ub_vm = np.full(ev.n_tasks, float(max(ev.env.n_vms_in_cloud(c) - 1
                                               for c in range(ev.env.n_clouds))))
        ub = np.concatenate([ub_cloud, ub_vm])
        lb = np.zeros(dim)

        for iteration in range(maxIter):
            w_iter = self.w * (1 - iteration / maxIter) + 0.1

            # Get global best from archive
            gbest, _ = archive.get_leader(rng)
            if gbest is None:
                gbest = pbest[0]

            for i in range(N):
                r1 = rng.rand(dim)
                r2 = rng.rand(dim)
                vel[i] = (w_iter * vel[i]
                          + self.c1 * r1 * (pbest[i] - pop[i])
                          + self.c2 * r2 * (gbest - pop[i]))
                new_pos = pop[i] + vel[i]
                new_pos = np.clip(new_pos, lb, ub)
                new_pos = ev.repair(np.round(new_pos).astype(int))
                pop[i] = new_pos

            objs = ev.evaluate_batch(pop)

            # Update personal bests
            for i in range(N):
                if dominates(objs[i], pbest_objs[i]):
                    pbest[i] = pop[i].copy()
                    pbest_objs[i] = objs[i].copy()
                elif not dominates(pbest_objs[i], objs[i]):
                    # Non-dominated - randomly keep
                    if rng.rand() < 0.5:
                        pbest[i] = pop[i].copy()
                        pbest_objs[i] = objs[i].copy()

            # Update archive
            for i in range(N):
                archive.add(pop[i], objs[i])

        return archive


# ========== 4. MOEA/D ==========

def generate_weight_vectors(n_obj, n_divisions):
    """Generate uniformly distributed weight vectors using Das-Dennis method."""
    from itertools import combinations_with_replacement
    weights = []

    def gen(remaining, n_obj, current):
        if n_obj == 1:
            weights.append(current + [remaining / n_divisions])
            return
        for i in range(remaining + 1):
            gen(remaining - i, n_obj - 1, current + [i / n_divisions])

    gen(n_divisions, n_obj, [])
    return np.array(weights)


class MOEAD:
    """MOEA/D - Multi-objective Evolutionary Algorithm based on Decomposition."""

    def __init__(self, evaluator, N=50, maxIter=100, T=5,
                 n_divisions=None, rng=None, heft_init=False):
        self.ev = evaluator
        self.N = N
        self.maxIter = maxIter
        self.T = T
        self.dim = 2 * evaluator.n_tasks
        self.rng = rng if rng is not None else np.random.RandomState(42)
        self.n_obj = 3
        self.heft_init = heft_init

        # Generate weight vectors
        if n_divisions is None:
            # Find n_divisions such that C(n_divisions+n_obj-1, n_obj-1) >= N
            for nd in range(1, 20):
                from math import comb
                if comb(nd + self.n_obj - 1, self.n_obj - 1) >= N:
                    n_divisions = nd
                    break
        self.weights = generate_weight_vectors(self.n_obj, n_divisions)
        self.N = len(self.weights)  # Actual N may differ from requested

    def _chebyshev(self, obj, weight, z_star):
        """Chebyshev aggregation function."""
        return np.max(weight * np.abs(obj - z_star))

    def run(self):
        ev = self.ev
        rng = self.rng
        N = self.N
        maxIter = self.maxIter
        weights = self.weights

        # Compute neighborhoods
        dists = np.array([[np.linalg.norm(weights[i] - weights[j])
                           for j in range(N)] for i in range(N)])
        neighborhoods = np.argsort(dists, axis=1)[:, :self.T]

        # Initialize population (optionally HEFT warm-started for a fair comparison)
        if self.heft_init:
            n_first = N // 2
            warm = heft_warm_start_half(ev, rng, n_first, self.dim)
            rest = [ev.random_individual(rng) for _ in range(N - n_first)]
            pop = np.array(warm + rest)
        else:
            pop = np.array([ev.random_individual(rng) for _ in range(N)])
        objs = ev.evaluate_batch(pop)

        # Reference point
        z_star = objs.min(axis=0)

        archive = Archive(max_size=100)
        for i in range(N):
            archive.add(pop[i], objs[i])

        for iteration in range(maxIter):
            for i in range(N):
                # Select two neighbors
                nb = neighborhoods[i]
                idx1, idx2 = rng.choice(nb, 2, replace=False)

                # Crossover (uniform)
                mask = rng.rand(self.dim) < 0.5
                child = np.where(mask, pop[idx1], pop[idx2])

                # Mutation
                mut_rate = 1.0 / self.dim
                for j in range(self.dim):
                    if rng.rand() < mut_rate:
                        if j < ev.n_tasks:
                            if j not in ev.l1_tasks:
                                child[j] = rng.randint(0, ev.env.n_clouds)
                        else:
                            tid = j - ev.n_tasks
                            cid = int(child[tid])
                            child[j] = rng.randint(0, ev.env.n_vms_in_cloud(cid))

                child = ev.repair(child)
                child_obj = ev.evaluate(child)

                # Update reference point
                z_star = np.minimum(z_star, child_obj)

                # Update neighbors
                for nb_idx in nb:
                    if (self._chebyshev(child_obj, weights[nb_idx], z_star) <=
                            self._chebyshev(objs[nb_idx], weights[nb_idx], z_star)):
                        pop[nb_idx] = child.copy()
                        objs[nb_idx] = np.array(child_obj)

                archive.add(child, child_obj)

        return archive


# ========== 5. COSA ==========

class COSA:
    """
    Chaotic Owl Search Algorithm with non-dominated sorting.
    """

    def __init__(self, evaluator, N=50, maxIter=100,
                 archive_size=100, rng=None, heft_init=False):
        self.ev = evaluator
        self.N = N
        self.maxIter = maxIter
        self.archive_size = archive_size
        self.dim = 2 * evaluator.n_tasks
        self.rng = rng if rng is not None else np.random.RandomState(42)
        self.heft_init = heft_init

    def run(self):
        ev = self.ev
        rng = self.rng
        N, maxIter = self.N, self.maxIter
        dim = self.dim

        # Chebyshev chaotic initialization
        chaos_pts = chebyshev_chaos(dim, N, rng)
        pop = np.zeros((N, dim))
        n_tasks = ev.n_tasks
        for i in range(N):
            raw = chaos_pts[i]
            ind = np.zeros(dim)
            for tid in range(n_tasks):
                if tid in ev.l1_tasks:
                    cid = 0
                else:
                    cid = int(raw[tid] * ev.env.n_clouds) % ev.env.n_clouds
                ind[tid] = cid
                n_vms = ev.env.n_vms_in_cloud(cid)
                ind[n_tasks + tid] = int(raw[n_tasks + tid] * n_vms) % n_vms
            pop[i] = ind

        # Optionally replace the first half with a HEFT warm start (fair comparison)
        if self.heft_init:
            n_first = N // 2
            warm = heft_warm_start_half(ev, rng, n_first, dim)
            for i in range(n_first):
                pop[i] = warm[i]

        objs = ev.evaluate_batch(pop)

        archive = Archive(max_size=self.archive_size)
        for i in range(N):
            archive.add(pop[i], objs[i])

        ub_cloud = np.full(n_tasks, float(ev.env.n_clouds - 1))
        ub_vm = np.full(n_tasks, float(max(ev.env.n_vms_in_cloud(c) - 1
                                            for c in range(ev.env.n_clouds))))
        ub = np.concatenate([ub_cloud, ub_vm])
        lb = np.zeros(dim)

        for iteration in range(maxIter):
            # Chaotic step size
            sigma = 1.0 - iteration / maxIter

            new_pop = np.zeros_like(pop)
            for i in range(N):
                # Get best solution from archive (leader)
                leader, _ = archive.get_leader(rng)
                if leader is None:
                    leader = pop[0]

                # Owl position update: move towards leader with Gaussian perturbation
                r = rng.rand(dim)
                step = sigma * (leader - pop[i]) + (1 - sigma) * rng.randn(dim)
                new_pos = pop[i] + step * r

                # Chaotic perturbation using Chebyshev
                chaos = chebyshev_chaos(dim, 1, rng)[0]
                chaos_step = (chaos - 0.5) * sigma * (ub - lb)
                new_pos = new_pos + 0.1 * chaos_step

                new_pos = np.clip(new_pos, lb, ub)
                new_pop[i] = ev.repair(np.round(new_pos).astype(int))

            new_objs = ev.evaluate_batch(new_pop)

            # Combine and select using non-dominated sorting
            combined = np.vstack([pop, new_pop])
            combined_objs = np.vstack([objs, new_objs])

            fronts = fast_non_dominated_sort(combined_objs)
            selected = []
            for front in fronts:
                if len(selected) + len(front) <= N:
                    selected.extend(front)
                else:
                    cd = crowding_distance(combined_objs, front)
                    cd_order = np.argsort(-cd)
                    needed = N - len(selected)
                    selected.extend([front[j] for j in cd_order[:needed]])
                    break

            pop = combined[selected]
            objs = combined_objs[selected]

            for i in range(len(pop)):
                archive.add(pop[i], objs[i])

        return archive


# ========== Runner helper ==========

def run_algorithm(name, evaluator, rng_seed=42, N=50, maxIter=100, heft_init=False):
    """Run a named algorithm and return (archive, runtime_seconds).

    ``heft_init`` gives the four baselines the same HEFT warm start as HMOSSA
    (no effect on HMOSSA, which always warm-starts) for an initialization-fair
    comparison.
    """
    rng = np.random.RandomState(rng_seed)
    t0 = time.time()

    if name == 'HMOSSA':
        alg = HMOSSA(evaluator, N=N, maxIter=maxIter, rng=rng)
    elif name == 'MSSA':
        alg = MSSA(evaluator, N=N, maxIter=maxIter, rng=rng, heft_init=heft_init)
    elif name == 'MPSO':
        alg = MPSO(evaluator, N=N, maxIter=maxIter, rng=rng, heft_init=heft_init)
    elif name == 'MOEAD':
        alg = MOEAD(evaluator, N=N, maxIter=maxIter, rng=rng, heft_init=heft_init)
    elif name == 'COSA':
        alg = COSA(evaluator, N=N, maxIter=maxIter, rng=rng, heft_init=heft_init)
    else:
        raise ValueError(f"Unknown algorithm: {name}")

    archive = alg.run()
    runtime = time.time() - t0
    return archive, runtime

"""
metrics.py
Performance metrics for multi-objective optimization:
- HV (Hypervolume)
- C-metric (Coverage)
- GD (Generational Distance)
- IGD (Inverted Generational Distance)
"""

import numpy as np
from algorithms import non_dominated_sort, dominates


def normalize_objectives(all_results_dict):
    """
    Normalize objectives across all algorithms.
    Returns normalized versions of all archives.
    Input: dict of algo_name -> np.array of shape (n, 3)
    Output: dict of algo_name -> normalized np.array
    """
    # Combine all objectives to find global min/max
    all_objs = []
    for objs in all_results_dict.values():
        if len(objs) > 0:
            all_objs.append(objs)

    if not all_objs:
        return all_results_dict

    combined = np.vstack(all_objs)
    obj_min = combined.min(axis=0)
    obj_max = combined.max(axis=0)
    obj_range = obj_max - obj_min
    obj_range[obj_range == 0] = 1.0  # Avoid division by zero

    normalized = {}
    for name, objs in all_results_dict.items():
        if len(objs) > 0:
            normalized[name] = (objs - obj_min) / obj_range
        else:
            normalized[name] = objs

    return normalized


def get_reference_front(all_results_dict):
    """
    Compute reference Pareto front PF* from union of all algorithm solutions.
    """
    all_objs = []
    for objs in all_results_dict.values():
        if len(objs) > 0:
            all_objs.append(objs)

    if not all_objs:
        return np.empty((0, 3))

    combined = np.vstack(all_objs)
    # Get non-dominated indices
    nd_idx = non_dominated_sort(combined)
    return combined[nd_idx]


def get_reference_front_loo(all_results_dict, exclude_algo):
    """
    Leave-One-Out reference front: compute PF* excluding the target algorithm.
    Used for fair GD/IGD evaluation so an algorithm is not measured against
    its own solutions.
    """
    all_objs = []
    for name, objs in all_results_dict.items():
        if name == exclude_algo:
            continue
        if len(objs) > 0:
            all_objs.append(objs)

    if not all_objs:
        return np.empty((0, 3))

    combined = np.vstack(all_objs)
    nd_idx = non_dominated_sort(combined)
    return combined[nd_idx]


def hypervolume(objectives, reference_point=None):
    """
    Compute hypervolume indicator using WFG algorithm (simplified for 3D).
    Reference point should dominate all solutions.
    """
    if len(objectives) == 0:
        return 0.0

    if reference_point is None:
        reference_point = np.array([1.1, 1.1, 1.1])

    # Remove solutions that don't dominate reference point
    valid = objectives[np.all(objectives < reference_point, axis=1)]
    if len(valid) == 0:
        return 0.0

    # Use inclusion-exclusion or sweep algorithm
    # For simplicity, use Monte Carlo approximation for >2D
    return _hv_3d(valid, reference_point)


def _hv_3d(points, ref):
    """3D hypervolume via slice-sweep algorithm."""
    # Sort by first objective descending
    idx = np.argsort(points[:, 0])[::-1]
    pts = points[idx]

    hv = 0.0
    n = len(pts)
    prev_f1 = ref[0]

    # Process each unique f1 slice
    for i in range(n):
        f1_slice = pts[i, 0]
        # Width in f1 dimension
        w1 = prev_f1 - f1_slice

        # Compute 2D hypervolume of projection in f2-f3 for points with f1 <= pts[i, 0]
        slice_pts = pts[i:, 1:]  # f2, f3 for all points with f1 <= current
        hv_2d = _hv_2d(slice_pts, ref[1:])

        hv += w1 * hv_2d
        prev_f1 = f1_slice

    # Add final slab from last f1 to ref[0]
    return hv


def _hv_2d(points, ref):
    """2D hypervolume using sweep line."""
    if len(points) == 0:
        return 0.0

    # Get non-dominated points in 2D
    nd_pts = []
    for p in points:
        dominated = False
        for q in points:
            if q[0] <= p[0] and q[1] <= p[1] and (q[0] < p[0] or q[1] < p[1]):
                dominated = True
                break
        if not dominated:
            nd_pts.append(p)

    if not nd_pts:
        return 0.0

    nd_pts = np.array(nd_pts)
    # Sort by first objective
    nd_pts = nd_pts[np.argsort(nd_pts[:, 0])]

    # Sweep
    hv = 0.0
    prev_f2 = ref[1]
    for i in range(len(nd_pts) - 1, -1, -1):
        w = ref[0] - nd_pts[i, 0]
        h = prev_f2 - nd_pts[i, 1]
        if w > 0 and h > 0:
            hv += w * h
        prev_f2 = nd_pts[i, 1]

    return hv


def compute_hv(objectives, reference_point=None):
    """Compute hypervolume of objective set."""
    if len(objectives) == 0:
        return 0.0
    if reference_point is None:
        reference_point = np.array([1.1, 1.1, 1.1])
    return hypervolume(objectives, reference_point)


def compute_c_metric(objs_A, objs_B):
    """
    C(A, B) = proportion of B dominated by at least one solution in A.
    """
    if len(objs_B) == 0:
        return 0.0
    if len(objs_A) == 0:
        return 0.0

    count = 0
    for b in objs_B:
        for a in objs_A:
            if dominates(a, b):
                count += 1
                break

    return count / len(objs_B)


def compute_gd(objectives, reference_front):
    """
    Generational Distance: average distance from solutions to nearest reference point.
    """
    if len(objectives) == 0 or len(reference_front) == 0:
        return float('inf')

    total_dist = 0.0
    for sol in objectives:
        dists = np.linalg.norm(reference_front - sol, axis=1)
        total_dist += np.min(dists)

    return total_dist / len(objectives)


def compute_igd(objectives, reference_front):
    """
    Inverted Generational Distance: average distance from reference front to solutions.
    """
    if len(objectives) == 0 or len(reference_front) == 0:
        return float('inf')

    total_dist = 0.0
    for ref in reference_front:
        dists = np.linalg.norm(objectives - ref, axis=1)
        total_dist += np.min(dists)

    return total_dist / len(reference_front)


def compute_all_metrics(results_dict, dataset_name=""):
    """
    Compute all metrics for all algorithms.

    Args:
        results_dict: dict of algo_name -> np.array of shape (n, 3) objectives

    Returns:
        metrics: dict of metric_name -> dict of algo_name -> value
    """
    algo_names = list(results_dict.keys())

    # Normalize
    normalized = normalize_objectives(results_dict)

    ref_point = np.array([1.1, 1.1, 1.1])

    metrics = {
        'HV': {},
        'GD': {},
        'IGD': {},
        'C_metric': {name: {} for name in algo_names},
    }

    for name in algo_names:
        objs_n = normalized.get(name, np.empty((0, 3)))
        # Leave-One-Out reference front for fair GD/IGD (exclude self)
        loo_front = get_reference_front_loo(normalized, exclude_algo=name)
        if len(objs_n) == 0:
            metrics['HV'][name] = 0.0
            metrics['GD'][name] = float('inf')
            metrics['IGD'][name] = float('inf')
        else:
            metrics['HV'][name] = compute_hv(objs_n, ref_point)
            # Use LOO front for GD/IGD to avoid self-referencing bias
            if len(loo_front) == 0:
                metrics['GD'][name] = float('inf')
                metrics['IGD'][name] = float('inf')
            else:
                metrics['GD'][name] = compute_gd(objs_n, loo_front)
                metrics['IGD'][name] = compute_igd(objs_n, loo_front)

    # C-metric matrix
    for a in algo_names:
        for b in algo_names:
            if a == b:
                metrics['C_metric'][a][b] = 0.0
            else:
                objs_a = normalized.get(a, np.empty((0, 3)))
                objs_b = normalized.get(b, np.empty((0, 3)))
                metrics['C_metric'][a][b] = compute_c_metric(objs_a, objs_b)

    return metrics


if __name__ == '__main__':
    # Quick test
    rng = np.random.RandomState(42)
    A = rng.rand(10, 3) * 0.5
    B = rng.rand(10, 3) * 0.5 + 0.4
    norm = normalize_objectives({'A': A, 'B': B})
    print("HV A:", compute_hv(norm['A']))
    print("HV B:", compute_hv(norm['B']))
    print("C(A,B):", compute_c_metric(norm['A'], norm['B']))
    ref = get_reference_front({'A': A, 'B': B})
    print("GD A:", compute_gd(norm['A'], ref))
    print("IGD A:", compute_igd(norm['A'], ref))

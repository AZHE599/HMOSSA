
"""
evaluator.py
Fitness evaluation for hybrid multi-cloud workflow scheduling.

Individual encoding: array of length 2*|T|
  - first |T| elements: cloud_id for each task (0, 1, 2)
  - last |T| elements: vm local index for each task

Objectives:
  1. makespan (minimize)
  2. cost (minimize)
  3. security overhead in time (minimize)
"""

import numpy as np
from collections import defaultdict


class Evaluator:
    def __init__(self, workflow, cloud_env):
        self.workflow = workflow
        self.env = cloud_env
        self.n_tasks = workflow.n_tasks

        # Precompute parent/child maps
        self.parents = workflow.get_parents()
        self.children = workflow.get_children()
        self.topo_order = workflow.topological_order()

        # Edge lookup
        self.edge_map = {}
        for e in workflow.edges:
            self.edge_map[(e.src, e.dst)] = e

        # Identify L1 tasks (tasks connected to L1 edges must stay in private cloud)
        self.l1_tasks = self._compute_l1_tasks()

    def _compute_l1_tasks(self):
        """Tasks that must run in private cloud (C0) due to L1 security."""
        l1_tasks = set()
        for edge in self.workflow.edges:
            if edge.security_level == 'L1':
                l1_tasks.add(edge.src)
                l1_tasks.add(edge.dst)
        return l1_tasks

    def decode(self, individual):
        """
        Decode individual into task -> (cloud_id, vm_local_id) assignment.
        Enforces L1 constraint: L1 tasks must be on cloud 0.
        """
        n = self.n_tasks
        cloud_ids = individual[:n].astype(int)
        vm_ids = individual[n:].astype(int)

        assignments = []
        for i in range(n):
            cid = int(cloud_ids[i]) % self.env.n_clouds
            # Enforce L1 constraint
            if i in self.l1_tasks:
                cid = 0
            n_vms = self.env.n_vms_in_cloud(cid)
            vid = int(vm_ids[i]) % n_vms
            assignments.append((cid, vid))

        return assignments

    def evaluate(self, individual):
        """
        Evaluate individual and return (makespan, cost, security_overhead).
        Uses list scheduling simulation.
        """
        assignments = self.decode(individual)

        # Task finish times
        finish_time = [0.0] * self.n_tasks
        start_time = [0.0] * self.n_tasks

        # VM ready times (when VM becomes free)
        vm_ready = defaultdict(float)

        # Process in topological order
        for tid in self.topo_order:
            cid, vid = assignments[tid]
            vm = self.env.get_vm(cid, vid)
            vm_key = (cid, vid)

            # Earliest start = max(vm_ready, all parent finish + transfer times)
            est = vm_ready[vm_key]

            for parent_id in self.parents[tid]:
                edge = self.edge_map.get((parent_id, tid))
                if edge is None:
                    continue
                parent_cid, parent_vid = assignments[parent_id]
                parent_vm = self.env.get_vm(parent_cid, parent_vid)
                transfer = self.env.trans_time(edge, parent_vm, vm)
                est = max(est, finish_time[parent_id] + transfer)

            exec_t = self.env.exec_time(self.workflow.tasks[tid], vm)
            start_time[tid] = est
            finish_time[tid] = est + exec_t
            vm_ready[vm_key] = finish_time[tid]

        # Makespan = finish time of last task (virtual exit)
        makespan = max(finish_time)

        # Cost = VM cost + network egress cost
        # VM cost: per VM, use actual span from first task start to last finish
        vm_spans = defaultdict(lambda: [float('inf'), 0.0])  # [start, end]
        for tid in range(self.n_tasks):
            cid, vid = assignments[tid]
            key = (cid, vid)
            vm_spans[key][0] = min(vm_spans[key][0], start_time[tid])
            vm_spans[key][1] = max(vm_spans[key][1], finish_time[tid])

        vm_cost_total = 0.0
        for (cid, vid), (t_start, t_end) in vm_spans.items():
            if t_end <= t_start:
                continue
            vm = self.env.get_vm(cid, vid)
            runtime = t_end - t_start
            vm_cost_total += self.env.vm_cost(vm, runtime)

        # Network egress cost
        net_cost_total = 0.0
        for edge in self.workflow.edges:
            src_cid, src_vid = assignments[edge.src]
            dst_cid, dst_vid = assignments[edge.dst]
            src_vm = self.env.get_vm(src_cid, src_vid)
            dst_vm = self.env.get_vm(dst_cid, dst_vid)
            net_cost_total += self.env.network_cost(edge, src_vm, dst_vm)

        total_cost = vm_cost_total + net_cost_total

        # Security overhead (total encryption+digest time)
        sec_overhead = 0.0
        for edge in self.workflow.edges:
            src_cid = assignments[edge.src][0]
            dst_cid = assignments[edge.dst][0]
            cnf_t, dgs_t = self.env.security_overhead(edge, src_cid, dst_cid)
            sec_overhead += cnf_t + dgs_t

        return makespan, total_cost, sec_overhead

    def evaluate_batch(self, population):
        """Evaluate entire population, returns array of shape (N, 3)."""
        results = []
        for ind in population:
            results.append(self.evaluate(ind))
        return np.array(results)

    def heft_schedule(self):
        """
        Compute HEFT (Heterogeneous Earliest Finish Time) schedule.
        Returns an individual encoding.
        """
        env = self.env
        wf = self.workflow

        # Average execution time for rank computation
        all_vms = env.all_vms
        n_vms = len(all_vms)

        avg_exec = {}
        for task in wf.tasks:
            avg_exec[task.id] = np.mean([env.exec_time(task, vm) for vm in all_vms])

        avg_transfer = {}
        for edge in wf.edges:
            # Average across all VM pairs
            avg_transfer[(edge.src, edge.dst)] = edge.data_size_mb / env.b_out_mean

        # Compute upward rank
        rank_u = {}

        def compute_rank(tid):
            if tid in rank_u:
                return rank_u[tid]
            children = self.children[tid]
            if not children:
                rank_u[tid] = avg_exec[tid]
            else:
                max_child = max(
                    avg_transfer.get((tid, cid), 0) + compute_rank(cid)
                    for cid in children
                )
                rank_u[tid] = avg_exec[tid] + max_child
            return rank_u[tid]

        for tid in range(self.n_tasks):
            compute_rank(tid)

        # Sort tasks by descending rank
        task_order = sorted(range(self.n_tasks), key=lambda t: -rank_u[t])

        # Schedule tasks
        finish_time = [0.0] * self.n_tasks
        start_time = [0.0] * self.n_tasks
        vm_ready = defaultdict(float)
        task_assign = {}  # tid -> (cloud_id, vm_id)

        for tid in task_order:
            best_eft = float('inf')
            best_assign = (0, 0)

            # Try each VM
            for vm in all_vms:
                # Skip if L1 constraint violated
                if tid in self.l1_tasks and vm.cloud_id != 0:
                    continue

                vm_key = (vm.cloud_id, vm.vm_id)
                vm_avail = vm_ready[vm_key]

                # Compute earliest start time on this VM
                est = vm_avail
                for parent_id in self.parents[tid]:
                    if parent_id not in task_assign:
                        continue
                    edge = self.edge_map.get((parent_id, tid))
                    if edge is None:
                        continue
                    parent_cid, parent_vid = task_assign[parent_id]
                    parent_vm = env.get_vm(parent_cid, parent_vid)
                    trans = env.trans_time(edge, parent_vm, vm)
                    est = max(est, finish_time[parent_id] + trans)

                exec_t = env.exec_time(wf.tasks[tid], vm)
                eft = est + exec_t

                if eft < best_eft:
                    best_eft = eft
                    best_ast = est
                    best_assign = (vm.cloud_id, vm.vm_id)

            task_assign[tid] = best_assign
            finish_time[tid] = best_eft
            vm_ready[best_assign] = best_eft

        # Build individual
        individual = np.zeros(2 * self.n_tasks)
        for tid, (cid, vid) in task_assign.items():
            individual[tid] = cid
            individual[self.n_tasks + tid] = vid

        return individual

    def random_individual(self, rng):
        """Create a random valid individual."""
        individual = np.zeros(2 * self.n_tasks)
        for tid in range(self.n_tasks):
            if tid in self.l1_tasks:
                cid = 0
            else:
                cid = rng.randint(0, self.env.n_clouds)
            individual[tid] = cid
            n_vms = self.env.n_vms_in_cloud(cid)
            individual[self.n_tasks + tid] = rng.randint(0, n_vms)
        return individual

    def repair(self, individual):
        """Repair L1 constraint violations in individual."""
        individual = individual.copy()
        n = self.n_tasks
        for tid in self.l1_tasks:
            individual[tid] = 0  # Force to private cloud
            n_vms = self.env.n_vms_in_cloud(0)
            individual[n + tid] = int(individual[n + tid]) % n_vms
        # Clamp cloud ids
        for tid in range(n):
            cid = int(individual[tid]) % self.env.n_clouds
            individual[tid] = cid
            n_vms = self.env.n_vms_in_cloud(cid)
            individual[n + tid] = int(individual[n + tid]) % n_vms
        return individual


if __name__ == '__main__':
    from workflow_parser import parse_workflow, assign_security_levels
    from cloud_env import CloudEnvironment

    wf = parse_workflow('D:/小论文/workspace/dataset/Inspiral_50.xml')
    assign_security_levels(wf)
    env = CloudEnvironment()
    ev = Evaluator(wf, env)

    heft_ind = ev.heft_schedule()
    print("HEFT objectives:", ev.evaluate(heft_ind))

    rng = np.random.RandomState(42)
    rand_ind = ev.random_individual(rng)
    print("Random objectives:", ev.evaluate(rand_ind))

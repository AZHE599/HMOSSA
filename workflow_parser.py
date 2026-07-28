"""
workflow_parser.py
Pegasus XML workflow parser for HMOSSA experiment.
"""

import xml.etree.ElementTree as ET
import numpy as np
from collections import defaultdict


class Task:
    def __init__(self, task_id, name, runtime):
        self.id = task_id          # integer index
        self.name = name
        self.runtime = runtime     # seconds on reference machine
        self.inputs = {}           # filename -> size_bytes
        self.outputs = {}          # filename -> size_bytes

    def __repr__(self):
        return f"Task(id={self.id}, name={self.name}, runtime={self.runtime:.2f}s)"


class Edge:
    def __init__(self, src, dst, data_size_mb):
        self.src = src             # task id
        self.dst = dst             # task id
        self.data_size_mb = data_size_mb  # MB
        self.security_level = None  # L1/L2/L3

    def __repr__(self):
        return f"Edge({self.src}->{self.dst}, {self.data_size_mb:.4f}MB, {self.security_level})"


class Workflow:
    """Represents a single DAG workflow."""

    def __init__(self, name=""):
        self.name = name
        self.tasks = []            # list of Task objects, indexed by local id
        self.edges = []            # list of Edge objects
        self.n_tasks = 0

    def get_task_by_name(self, name):
        for t in self.tasks:
            if t.name == name:
                return t
        return None

    def topological_order(self):
        """Return tasks in topological order."""
        n = self.n_tasks
        in_degree = [0] * n
        children = defaultdict(list)
        for e in self.edges:
            in_degree[e.dst] += 1
            children[e.src].append(e.dst)

        queue = [i for i in range(n) if in_degree[i] == 0]
        order = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for c in children[node]:
                in_degree[c] -= 1
                if in_degree[c] == 0:
                    queue.append(c)
        return order

    def get_parents(self):
        """Returns dict: task_id -> list of parent task_ids."""
        parents = defaultdict(list)
        for e in self.edges:
            parents[e.dst].append(e.src)
        return parents

    def get_children(self):
        """Returns dict: task_id -> list of child task_ids."""
        children = defaultdict(list)
        for e in self.edges:
            children[e.src].append(e.dst)
        return children

    def get_edge(self, src, dst):
        for e in self.edges:
            if e.src == src and e.dst == dst:
                return e
        return None


def parse_workflow(xml_path, workflow_name=None):
    """
    Parse a Pegasus DAX XML file and return a Workflow object.
    Data sizes in edges are computed as sum of output files of parent task
    that are used as inputs by child task.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Handle namespace
    ns = ''
    if root.tag.startswith('{'):
        ns = root.tag.split('}')[0] + '}'

    name = workflow_name or root.get('name', 'workflow')
    wf = Workflow(name=name)

    # Parse jobs
    job_id_to_idx = {}
    tasks = []
    for job in root.findall(f'{ns}job'):
        job_id = job.get('id')
        job_name = job.get('name', job_id)
        runtime = float(job.get('runtime', 1.0))

        idx = len(tasks)
        job_id_to_idx[job_id] = idx

        task = Task(idx, job_name, runtime)

        # Parse file uses
        for uses in job.findall(f'{ns}uses'):
            fname = uses.get('file')
            link = uses.get('link')
            size = int(uses.get('size', 0))
            if link == 'input':
                task.inputs[fname] = size
            elif link == 'output':
                task.outputs[fname] = size

        tasks.append(task)

    wf.tasks = tasks
    wf.n_tasks = len(tasks)

    # Build file -> producer map
    file_producer = {}
    for task in tasks:
        for fname, size in task.outputs.items():
            file_producer[fname] = (task.id, size)

    # Parse dependencies
    edges_dict = {}  # (src, dst) -> data_size_bytes
    for child_elem in root.findall(f'{ns}child'):
        child_id = child_elem.get('ref')
        child_idx = job_id_to_idx.get(child_id)
        if child_idx is None:
            continue
        child_task = tasks[child_idx]

        for parent_elem in child_elem.findall(f'{ns}parent'):
            parent_id = parent_elem.get('ref')
            parent_idx = job_id_to_idx.get(parent_id)
            if parent_idx is None:
                continue
            parent_task = tasks[parent_idx]

            # Data size = sum of files produced by parent and consumed by child
            data_bytes = 0
            for fname, size in parent_task.outputs.items():
                if fname in child_task.inputs:
                    data_bytes += size
            # If no explicit file overlap, use parent's total output size
            if data_bytes == 0:
                data_bytes = sum(parent_task.outputs.values())
            # Fallback: at least 1 byte
            if data_bytes == 0:
                data_bytes = 1024

            key = (parent_idx, child_idx)
            if key not in edges_dict:
                edges_dict[key] = data_bytes
            else:
                edges_dict[key] += data_bytes

    for (src, dst), data_bytes in edges_dict.items():
        data_mb = data_bytes / 1e6
        edge = Edge(src, dst, data_mb)
        wf.edges.append(edge)

    return wf


def merge_workflows(workflow_list, rng=None):
    """
    Merge multiple workflows into one by adding a virtual entry and exit task.
    Returns merged Workflow and offset list for each sub-workflow.
    """
    if rng is None:
        rng = np.random.RandomState(42)

    merged = Workflow(name="merged")
    all_tasks = []
    all_edges = []
    offsets = []  # task index offset for each sub-workflow

    # Virtual entry task (id=0)
    entry_task = Task(0, "__entry__", 0.0)
    all_tasks.append(entry_task)

    current_offset = 1  # offset 0 is entry task

    sub_workflow_roots = []
    sub_workflow_leaves = []

    for wf in workflow_list:
        offsets.append(current_offset)
        # Add tasks with shifted IDs
        for task in wf.tasks:
            new_task = Task(task.id + current_offset, task.name, task.runtime)
            new_task.inputs = task.inputs.copy()
            new_task.outputs = task.outputs.copy()
            all_tasks.append(new_task)

        # Add edges with shifted IDs
        for edge in wf.edges:
            new_edge = Edge(edge.src + current_offset, edge.dst + current_offset, edge.data_size_mb)
            all_edges.append(new_edge)

        # Find roots (no parents) and leaves (no children) in this sub-workflow
        has_parent = set()
        has_child = set()
        for edge in wf.edges:
            has_parent.add(edge.dst)
            has_child.add(edge.src)

        roots = [t.id + current_offset for t in wf.tasks if t.id not in has_parent]
        leaves = [t.id + current_offset for t in wf.tasks if t.id not in has_child]

        sub_workflow_roots.append(roots)
        sub_workflow_leaves.append(leaves)

        current_offset += wf.n_tasks

    # Virtual exit task
    exit_id = current_offset
    exit_task = Task(exit_id, "__exit__", 0.0)
    all_tasks.append(exit_task)

    # Connect entry to all roots
    for roots in sub_workflow_roots:
        for r in roots:
            all_edges.append(Edge(0, r, 0.0))

    # Connect all leaves to exit
    for leaves in sub_workflow_leaves:
        for l in leaves:
            all_edges.append(Edge(l, exit_id, 0.0))

    merged.tasks = all_tasks
    merged.edges = all_edges
    merged.n_tasks = len(all_tasks)

    return merged, offsets


def assign_security_levels(workflow, rng=None, beta_coef=0.1):
    """
    Assign security levels to edges:
    L1: 10%, L2: 10%, L3: 80%
    """
    if rng is None:
        rng = np.random.RandomState(42)

    levels = ['L1', 'L2', 'L3']
    probs = [beta_coef, beta_coef, 1 - 2 * beta_coef]

    for edge in workflow.edges:
        edge.security_level = rng.choice(levels, p=probs)


if __name__ == '__main__':
    wf = parse_workflow('D:/小论文/workspace/dataset/Inspiral_50.xml')
    print(f"Tasks: {wf.n_tasks}, Edges: {len(wf.edges)}")
    print("First 5 tasks:", wf.tasks[:5])
    print("First 5 edges:", wf.edges[:5])
    order = wf.topological_order()
    print("Topo order (first 10):", order[:10])

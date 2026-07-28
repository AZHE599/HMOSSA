"""
cloud_env.py
Cloud environment model for hybrid multi-cloud workflow scheduling.
"""

import math


class VM:
    def __init__(self, vm_id, cloud_id, pc, pr, bc, billing='hour'):
        self.vm_id = vm_id        # local index within cloud
        self.cloud_id = cloud_id  # 0=private, 1=C1, 2=C2
        self.pc = pc              # compute power MIPS
        self.pr = pr              # price $/s
        self.bc = bc              # billing cycle seconds
        self.billing = billing    # 'hour' or 'minute'

    def compute_cost(self, runtime_seconds):
        """Compute VM rental cost for given runtime."""
        if self.pr == 0:
            return 0.0
        if self.billing == 'hour':
            # Ceiling to billing cycle
            cycles = math.ceil(runtime_seconds / self.bc)
            return cycles * self.pr * self.bc
        else:  # 'minute' - proportional billing
            cycles = math.ceil(runtime_seconds / self.bc)
            return cycles * self.pr * self.bc

    def __repr__(self):
        return f"VM(cloud={self.cloud_id}, id={self.vm_id}, pc={self.pc}, pr={self.pr}/s)"


class CloudEnvironment:
    """
    Hybrid multi-cloud environment:
    C0: Private cloud (free, 2 VMs)
    C1: Public cloud AWS-like (hourly billing, 3 VMs)
    C2: Public cloud Azure-like (minute billing, 3 VMs)
    """

    def __init__(self):
        # Internal bandwidth (same cloud)
        self.b_in = 100.0          # MB/s

        # External bandwidth range (cross-cloud)
        self.B_min = 5.0           # MB/s
        self.B_max = 15.0          # MB/s
        self.b_out_mean = (self.B_min + self.B_max) / 2.0  # 10 MB/s

        # Encryption parameters
        self.S_cnf_128 = 628.0     # MB/s AES-128
        self.S_cnf_256 = 359.0     # MB/s AES-256
        self.theta = 50.0          # MB threshold for AES-128 vs AES-256

        # Digest speed
        self.S_dgs = 138.12        # MB/s

        # Standard MIPS reference
        self.STANDARD_MIPS = 16.67

        # Egress prices ($/MB)
        self.P_out = {0: 0.0, 1: 0.09, 2: 0.08}

        # Build VM lists per cloud
        self.clouds = {}
        self._init_clouds()

        # All VMs in flat list with global index
        self.all_vms = []
        self.vm_global_index = {}  # (cloud_id, vm_id) -> global_idx
        self._build_global_list()

    def _init_clouds(self):
        # C0: Private cloud
        self.clouds[0] = [
            VM(0, 0, pc=2000, pr=0.0, bc=3600, billing='hour'),
            VM(1, 0, pc=3000, pr=0.0, bc=3600, billing='hour'),
        ]
        # C1: AWS-like hourly
        self.clouds[1] = [
            VM(0, 1, pc=1000, pr=0.10/3600, bc=3600, billing='hour'),
            VM(1, 1, pc=2000, pr=0.20/3600, bc=3600, billing='hour'),
            VM(2, 1, pc=4000, pr=0.40/3600, bc=3600, billing='hour'),
        ]
        # C2: Azure-like per-minute
        self.clouds[2] = [
            VM(0, 2, pc=1500, pr=0.10/3600, bc=60, billing='minute'),
            VM(1, 2, pc=3000, pr=0.20/3600, bc=60, billing='minute'),
            VM(2, 2, pc=6000, pr=0.40/3600, bc=60, billing='minute'),
        ]

    def _build_global_list(self):
        idx = 0
        for cloud_id in sorted(self.clouds.keys()):
            for vm in self.clouds[cloud_id]:
                self.all_vms.append(vm)
                self.vm_global_index[(cloud_id, vm.vm_id)] = idx
                idx += 1

    def get_vm(self, cloud_id, vm_local_id):
        vms = self.clouds[cloud_id]
        return vms[vm_local_id % len(vms)]

    def n_vms_in_cloud(self, cloud_id):
        return len(self.clouds[cloud_id])

    def exec_time(self, task, vm):
        """Task execution time on a VM (seconds)."""
        return task.runtime * self.STANDARD_MIPS / vm.pc

    def trans_time(self, edge, src_vm, dst_vm):
        """
        Data transfer time for edge between src_vm and dst_vm.
        Includes potential encryption/decryption overhead.
        """
        data_mb = edge.data_size_mb
        if data_mb == 0:
            return 0.0

        src_cloud = src_vm.cloud_id
        dst_cloud = dst_vm.cloud_id

        # Communication time (data transfer)
        if src_vm.vm_id == dst_vm.vm_id and src_cloud == dst_cloud:
            # Same VM - no transfer
            comm_time = 0.0
        elif src_cloud == dst_cloud:
            # Same cloud, different VM - internal bandwidth
            comm_time = data_mb / self.b_in
        else:
            # Cross-cloud - external bandwidth (use mean estimate)
            comm_time = data_mb / self.b_out_mean

        # Security overhead (only for L2 edges crossing clouds)
        sec_time = 0.0
        if edge.security_level == 'L2' and src_cloud != dst_cloud:
            S_cnf = self.S_cnf_128 if data_mb <= self.theta else self.S_cnf_256
            cnf_time = data_mb / S_cnf * 2  # encrypt + decrypt
            dgs_time = data_mb / self.S_dgs * 2  # sign + verify
            sec_time = cnf_time + dgs_time

        return comm_time + sec_time

    def security_overhead(self, edge, src_cloud, dst_cloud):
        """
        Returns (cnf_time, dgs_time) security overhead for an edge.
        Security protocols only apply to cross-cloud data transfers:
        - L1: no overhead (private cloud only, always intra-cloud)
        - L2 (cross-cloud): AES encryption (adaptive) + SHA-256 digest
        - L3 (cross-cloud): SHA-256 digest only (integrity without confidentiality)
        Intra-cloud transfers within the same trusted domain need no security overhead.
        """
        if src_cloud == dst_cloud:
            return 0.0, 0.0

        data_mb = edge.data_size_mb
        if data_mb == 0:
            return 0.0, 0.0

        level = edge.security_level
        if level == 'L1':
            return 0.0, 0.0
        elif level == 'L2':
            S_cnf = self.S_cnf_128 if data_mb <= self.theta else self.S_cnf_256
            cnf_time = data_mb / S_cnf * 2   # encrypt + decrypt
            dgs_time = data_mb / self.S_dgs * 2  # sign + verify
            return cnf_time, dgs_time
        else:  # L3: integrity only for cross-cloud transfers
            dgs_time = data_mb / self.S_dgs * 2
            return 0.0, dgs_time

    def network_cost(self, edge, src_vm, dst_vm):
        """Egress cost for cross-cloud data transfer."""
        if edge.data_size_mb == 0:
            return 0.0
        src_cloud = src_vm.cloud_id
        dst_cloud = dst_vm.cloud_id
        if src_cloud == dst_cloud:
            return 0.0
        # Egress charged from source cloud
        return edge.data_size_mb * self.P_out[src_cloud]

    def vm_cost(self, vm, runtime_seconds):
        """Compute VM rental cost."""
        return vm.compute_cost(runtime_seconds)

    @property
    def n_clouds(self):
        return len(self.clouds)

    def __repr__(self):
        total_vms = sum(len(v) for v in self.clouds.values())
        return f"CloudEnvironment(clouds={self.n_clouds}, total_vms={total_vms})"


if __name__ == '__main__':
    env = CloudEnvironment()
    print(env)
    for cloud_id, vms in env.clouds.items():
        print(f"Cloud {cloud_id}:")
        for vm in vms:
            print(f"  {vm}")
    print(f"All VMs: {env.all_vms}")
    print(f"b_out_mean: {env.b_out_mean} MB/s")

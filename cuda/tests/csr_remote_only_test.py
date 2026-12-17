"""One-GPU ABI checks for multi-peer routing and the v2 capacity boundary.

Run on the guest with python csr_remote_only_test.py /path/to/installed/dso
[libcudart.so.12]. The peer directory here is logical, not an NCCL test.
"""

import ctypes as c
import sys
from collections import Counter


U32, U64, Ptr = c.c_uint32, c.c_uint64, c.c_void_p


class Args(c.Structure):
    _fields_ = [
        ("parent_locals", Ptr), ("owner_map", Ptr), ("domain", U64), ("owner_rows", U64),
        ("parents", U32), ("degree", U32), ("world", U32), ("owner", U32),
        ("shards", U32), ("queue_capacity", U32), ("rank_layout", U32),
        ("counts", Ptr), ("error", Ptr), ("output", Ptr),
    ]


class View(c.Structure):
    _fields_ = [
        ("parents", Ptr), ("offsets", Ptr), ("destinations", Ptr), ("prefix", Ptr),
        ("edge_begin", U64), ("parent_rows", U32), ("reserved", U32),
    ]


def check(dso, cudart):
    assert c.sizeof(Args) == 88 and c.sizeof(View) == 48
    rt = c.CDLL(cudart, mode=c.RTLD_GLOBAL)
    lib = c.CDLL(dso)
    route = lib.mgbfs_segmented_compact_csr_remote_only_v1
    route.argtypes = [c.POINTER(Args), Ptr, c.POINTER(View), Ptr, Ptr, U32, Ptr,
                      Ptr, c.c_size_t, U32, Ptr]
    allocations = []

    def array(dtype, values):
        data = dtype * len(values)
        ptr = Ptr()
        status = rt.cudaMallocManaged(c.byref(ptr), c.c_size_t(c.sizeof(data)), 1)
        if status:
            raise RuntimeError(f"cudaMallocManaged: {status}")
        allocations.append(ptr)
        result = data.from_address(ptr.value)
        result[:] = values
        return result

    try:
        # One empty row, repeated endpoints on both remote peers, an old
        # visited bit, a new bit contended across CTAs and a partial warp.
        base = 1 << 40
        ids = [7, base + 3, base + 12, base + 64, 7] * 819 + [base + 64]
        size = len(ids) - 2
        ends = array(U64, [base, base + 64, base + 65])
        parents = array(U64, [0, 1, 2])
        prefix = array(U64, [0, 13, 13, len(ids)])
        destinations = array(U64, ids)
        counts, error = array(U32, [99] * 3), array(U32, [0, 0])
        records = array(U64, [0] * (4 * size))
        scratch = array(U64, [0] * (2 * size))
        visited = array(U64, [1 << 12])
        future, accepted = array(U64, [0]), array(U64, [0])
        address = c.addressof
        args = Args(address(parents), None, ends[-1], 64, size, 0, 3, 1, 1, size,
                    1 << 28, address(counts), address(error), address(records))
        view = View(address(parents), address(prefix), address(destinations),
                    address(prefix), 1, 3, 0)

        def run(limit=size, workspace=c.sizeof(scratch)):
            code = route(c.byref(args), address(ends), c.byref(view), address(visited),
                         address(future), 0, address(accepted), address(scratch),
                         workspace, limit, None)
            status = rt.cudaDeviceSynchronize()
            if status:
                raise RuntimeError(f"cudaDeviceSynchronize: {status}")
            return code

        # All capacity failures must be rejected before authoritative writes.
        args.queue_capacity -= 1
        assert run() != 0
        args.queue_capacity += 1
        assert run(workspace=c.sizeof(scratch) - 1) != 0
        assert run(limit=size - 1) != 0
        view.edge_begin = 3
        assert run() == 0 and error[0] != 0
        assert (visited[0], future[0], accepted[0]) == (1 << 12, 0, 0)
        view.edge_begin, error[0] = 1, 0
        assert run() == 0 and error[:] == [0, 0]
        assert (visited[0], future[0], accepted[0]) == ((1 << 12) | 8, 8, 1)
        remote = [x for x in ids[1:-1] if x < base or x >= base + 64]
        assert counts[:] == [remote.count(7), 0, remote.count(base + 64)]
        routed = records[:4 * len(remote):4]
        assert Counter(remote) == Counter(routed)
        assert routed == sorted(routed)  # one repeated ID per peer, in peer order

        # Four remote records in a 37-edge slab. A fourth, inactive source
        # checks saturation rather than u16 wraparound at degree 65536.
        mark = lib.mgbfs_csr_mark_remote_rows_v2
        mark.argtypes = [Ptr, Ptr, U64, U64, U64, Ptr, Ptr]
        scan = lib.mgbfs_csr_frontier_locality_v2
        scan.argtypes = [Ptr, U32, Ptr, U64, U64, Ptr, Ptr, Ptr, Ptr]
        compact = lib.mgbfs_segmented_compact_csr_remote_only_v2
        compact.argtypes = route.argtypes
        adj = [64 if i in (0, 2, 17, 33) else 3 for i in range(37)] + [64] * 65536
        offsets = array(U64, [0, 13, 13, 37] + [len(adj)] * 61)
        destinations = array(U64, adj)
        directory = array(c.c_uint16, [0] * 64)
        prefix = array(U64, [0] * 5)
        error[:] = [0, 0]
        assert mark(address(offsets), address(destinations), len(adj), 0, 64, address(directory), None) == 0
        assert scan(address(parents), 3, address(offsets), 64, len(adj), address(prefix),
                    address(error), address(directory), None) == 0
        assert rt.cudaDeviceSynchronize() == 0
        assert directory[:4] == [2, 0, 2, 65535] and prefix[:] == [0, 13, 13, 37, 4]
        assert error[:] == [0, 4]
        ends = array(U64, [64, 65])
        records = array(U64, [0] * 16)
        args = Args(address(parents), None, 65, 64, 37, 0, 2, 0, 1, 4,
                    1 << 28, address(counts), address(error), address(records))
        view = View(address(parents), address(offsets), address(destinations),
                    address(prefix), 0, 3, 4)
        future[0] = visited[0] = accepted[0] = 0
        error[:] = [0, 0]
        assert run(limit=4) != 0  # v1 never interprets v2 metadata
        route = compact
        assert run(limit=3) != 0
        view.reserved = 3
        assert run(limit=4) == 0 and error[0] != 0  # stale proof, no claims
        assert (visited[0], future[0], accepted[0]) == (0, 0, 0)
        view.reserved, error[0] = 4, 0
        assert run(limit=4) == 0 and error[:] == [0, 0]
        assert counts[:2] == [0, 4] and records[::4] == [64] * 4
        assert (visited[0], future[0], accepted[0]) == (8, 8, 1)
    finally:
        for ptr in allocations:
            rt.cudaFree(ptr)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    check(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "libcudart.so.12")
    print("CSR remote-only multi-peer ABI OK")

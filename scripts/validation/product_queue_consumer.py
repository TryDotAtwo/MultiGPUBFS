"""Consume the compact rank ABI outside any timed BFS process.

Exercise binary and mixed domains, a partial warp, repeated labels and
unbalanced weighted intervals. Check queue contents modulo order, including
the wire representation. The capacity failure case must fit the N-row slab.
"""

import ctypes as C
import json
import sys
from collections import Counter

ptr, u32, u64, size = C.c_void_p, C.c_uint32, C.c_uint64, C.c_size_t
MASK = (1 << 64) - 1


class Base(C.Structure):
    _fields_ = ([("local", ptr), ("mapping", ptr), ("domain", u64), ("owner_rows", u64)]
                + [(k, u32) for k in ("parents", "degree", "world", "owner", "shards", "capacity", "layout")]
                + [(k, ptr) for k in ("counts", "error", "output")])


class Product(C.Structure):
    _fields_ = [("base", Base), ("program", ptr), ("generators", u32)]


def shard(x, shards):
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK
    return (((x ^ (x >> 31)) & 0xffffffff) * shards) >> 32


def fixture(kind, world, owner, shards):
    # Identity and two distinct labels with the same high-digit shift.
    program = [4, 4, 7, 10, 27, 3, 10, 27, 3, 10, 1, 2, 0]
    domain = 81
    if kind == 'binary':
        program = [0, 1, 1]
        domain = 128
    ends = [25, domain] if kind == "weighted" else [
        len(range(i, domain, world)) for i in range(world)]
    if kind != "weighted":
        ends = [sum(ends[:i+1]) for i in range(world)]
    first = ends[owner-1] if owner else 0
    inputs = list(range(owner, domain, world) if kind in ("cyclic", "binary") else range(first, ends[owner]))
    mapping = list(reversed(range(world))) if kind != "weighted" else None
    queues = [Counter() for _ in range(world * shards)]
    for x in inputs:
        moved = x ^ 1 if kind == "binary" else (x + 27) % domain
        for y in (x, moved, moved):
            identity = y
            if kind in ("cyclic", "binary"):
                logical = y % world
            else:
                logical = next(i for i, end in enumerate(ends) if y < end)
                if kind == "interval":
                    identity = (y - (ends[logical - 1] if logical else 0)) * world + logical
            rank = logical if mapping is None else mapping[logical]
            queues[rank * shards + shard(identity, shards)][identity] += 1
    return program, mapping, ends, len(inputs), queues


def check(code):
    if code:
        raise RuntimeError(f"CUDA route status {code}")


def run(so, gpu):
    if C.sizeof(Base) != 88 or C.sizeof(Product) != 104:
        raise RuntimeError("compact rank ABI layout")
    lib = C.CDLL(so)
    cudart = C.CDLL("libcudart.so.12")
    scratch = lib.mgbfs_segmented_batch_route_scratch_bytes
    scratch.argtypes = [u32, u32, C.POINTER(size)]
    class Geometry(C.Structure):
        _fields_ = [(name, u32) for name in (
            "sm", "warp", "grid_limit", "thread_limit", "regs", "shared", "local",
            "compact", "compact_active", "wide", "wide_active", "threads", "blocks")]

    launch = lib.mgbfs_segmented_endpoint_launch_v1
    launch.argtypes = [C.POINTER(Product), ptr, u32, ptr, size, u32, ptr, u32, C.POINTER(Geometry)]
    cudart.cudaMalloc.argtypes = [C.POINTER(ptr), size]
    cudart.cudaMemcpy.argtypes = [ptr, ptr, size, C.c_int]
    cudart.cudaFree.argtypes = [ptr]
    allocations = []

    def upload(typ, vals):
        buf = (typ * len(vals))(*vals)
        p = ptr()
        check(cudart.cudaMalloc(C.byref(p), C.sizeof(buf)))
        allocations.append(p)
        check(cudart.cudaMemcpy(p, buf, C.sizeof(buf), 1))
        return p.value

    def download(typ, n, p):
        buf = (typ * n)()
        check(cudart.cudaMemcpy(buf, p, C.sizeof(buf), 2))
        return list(buf)

    class Claim(C.Structure):
        _fields_ = [("visited", ptr), ("frontier", ptr), ("accepted", ptr),
                    ("banks", u32), ("rank", u32)]

    direct = lib.mgbfs_segmented_endpoint_claim_v1
    direct.argtypes = launch.argtypes + [C.POINTER(Claim)]
    result, launched, claimed = [], [], []
    for mode, world, owner, shards, fail in (
            ("binary", 2, 0, 1, False),
            ("cyclic", 1, 0, 1, False), ("cyclic", 1, 0, 2, False),
            ("cyclic", 2, 1, 1, False), ("interval", 2, 0, 1, False),
            ("weighted", 2, 1, 1, False), ("interval", 2, 1, 1, True)):
        program, mapping, ends, n, queues = fixture(mode, world, owner, shards)
        counts = [sum(q.values()) for q in queues]
        rows = n * 3
        assert sum(counts) == rows
        tag = [mode, world, owner, shards, counts, fail]
        result.append(tag)
        if not gpu:
            continue
        try:
            sz = size()
            check(scratch(rows, len(queues), C.byref(sz)))
            work = ptr()
            check(cudart.cudaMalloc(C.byref(work), sz.value))
            allocations.append(work)
            guard = [MASK] * 4
            output = upload(u64, guard + [MASK] * (4 * rows) + guard)
            layout = {"binary": 0, "cyclic": 0, "interval": 1 << 29, "weighted": 1 << 28}[mode]
            base = Base(upload(u64, range(n)), upload(u32, mapping) if mapping else None, ends[-1], n,
                        n, 0, world, owner, shards, max(counts) - fail, layout, upload(u32, [0] * len(queues)),
                        upload(u32, [0]), output + C.sizeof(u64) * 4)
            args = Product(base, upload(u64, program), 3)
            receipt = Geometry()
            bound = upload(u64, ends) if mode == "weighted" else None
            check(launch(C.byref(args), bound, mode != "binary", work, sz, rows, None,
                         1, C.byref(receipt)))
            assert receipt.sm and receipt.regs and receipt.warp
            assert receipt.compact_active and receipt.wide_active
            assert 0 < receipt.compact <= receipt.wide == receipt.threads <= receipt.thread_limit
            assert receipt.threads % receipt.warp == receipt.compact % receipt.warp == 0
            assert receipt.blocks == min(1 + (n - 1) // receipt.threads, receipt.grid_limit)
            launched.append([mode, receipt.regs, receipt.compact, receipt.wide, receipt.blocks])
            check(cudart.cudaDeviceSynchronize())
            error, = download(u32, 1, base.error)
            assert error == int(fail), (tag, error)
            raw = download(u64, 4 * (rows + 2), output)
            assert raw[:4] == raw[-4:] == guard, tag
            if not fail:
                assert download(u32, len(queues), base.counts) == counts, tag
                ids = raw[4:-4:4]
                start = 0
                for expected, count in zip(queues, counts):
                    assert Counter(ids[start:start + count]) == expected, tag
                    start += count
            # New storage only for this independent ABI consumer. The actual
            # runtime uses the existing two status words and private bitmap.
            rank = owner if mapping is None else mapping[owner]
            words = (n + 63) // 64
            initial = [1] + [0] * (words - 1)
            capture = Claim(upload(u64, initial), upload(u64, [0] * words),
                            upload(u32, [0]), 0, rank)
            raw_out = upload(u64, guard + [MASK] * (4 * rows) + guard)
            args.base.output = raw_out + C.sizeof(u64) * 4
            if not fail:
                args.base.capacity = rows
            args.base.error = upload(u32, [0])
            status = direct(C.byref(args), bound, mode != "binary", work, sz, rows, None,
                            0, C.byref(receipt), C.byref(capture))
            if fail or shards != 1:
                assert status != 0, tag
                assert download(u64, words, capture.visited) == initial
                assert not any(download(u64, words, capture.frontier))
                assert download(u32, 1, capture.accepted) == [0]
                assert all(z == MASK for z in download(u64, 4 * (rows + 2), raw_out))
                claimed.append([mode, "declined_without_writes"])
                continue
            check(status)
            check(cudart.cudaDeviceSynchronize())
            assert download(u32, 1, args.base.error) == [0]
            assert download(u32, len(queues), args.base.counts) == counts
            raw = download(u64, 4 * (rows + 2), raw_out)
            assert raw[:4] == raw[-4:] == guard
            start = 0
            for dest, (expected, count) in enumerate(zip(queues, counts)):
                records = raw[4 + 4 * start:4 + 4 * (start + count)]
                if dest == rank:
                    assert all(z == MASK for z in records), tag
                else:
                    assert Counter(records[::4]) == expected, tag
                start += count
            begin = ends[owner - 1] if owner else 0
            ids = {y - begin if mode == "weighted" else y // world for y in queues[rank]}
            winners = ids - {0}
            bits = [sum(1 << (x % 64) for x in winners if x // 64 == j) for j in range(words)]
            assert download(u64, words, capture.frontier) == bits, tag
            assert download(u64, words, capture.visited) == [x | y for x, y in zip(initial, bits)], tag
            assert download(u32, 1, capture.accepted) == [len(winners)], tag
            claimed.append([mode, counts[rank], len(winners), receipt.threads])
        finally:
            while allocations:
                check(cudart.cudaFree(allocations.pop()))
    return dict(status="GPU_MULTISET_OK" if gpu else "ABI_SYMBOLS_ONLY", cases=result, launches=launched, direct=claimed)


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2] == "gpu")))

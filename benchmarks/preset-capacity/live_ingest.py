"""Measure from_csr only, reconstructing the exact LiveJournal arrays from disk."""
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from multigpubfs import CsrDataset

arm, = sys.argv[1:]
meta = json.loads(Path("input.json").read_text())
offsets = np.empty(meta["vertices"]+1, dtype=np.int32)
dest = np.empty(meta["directed_edges"], dtype=np.int32)
pos = 0
for i in range(2):
    data = np.memmap(f"dataset/rank-{i}.mgcsr", dtype="<u8", mode="r")
    start, end, arcs = map(int, data[2:5])
    boundary = 5 + end-start+1
    offsets[start:end+1] = data[5:boundary]+pos
    dest[pos:pos+arcs] = data[boundary:]
    pos += arcs
assert pos == len(dest)
for name in ["warm", "timed"]:
    t = perf_counter()
    out = CsrDataset.from_csr(memoryview(offsets), memoryview(dest), f"{name}-{arm}", shards=2)
    seconds = perf_counter()-t
    assert [s.sha256 for s in out.shards] == meta["shards"]
    print(name, arm, seconds, flush=True)
Path(f"ingest-{arm}.json").write_text(json.dumps(dict(seconds=seconds, **meta)))

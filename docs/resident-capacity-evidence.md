# Remote evidence for the resident capacity comparison

[Results and interpretation](resident-capacity-recovery.md) · [Benchmark source](../benchmarks/preset-capacity)

The two public archives were created on their respective GPU workers.
They include the benchmark sources, host and revision metadata in
`provenance.json`, per-call JSON, the checked samples for completed
calls and `independent-checks.json`. Neither archive is a full state dump.
The destinations and checksums below identify the files that were verified
before the workers were released.

| Archive at the verified revision | Bytes | SHA-256 |
|---|---:|---|
| [paired-a.tar](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/blob/890991f60776bede8be5a5a8b71dfa1d2e2e6cf2/runs/ut-capacity-3771828-20261226-a/paired-a.tar) | 481280 | `054f1adbcf894942470b5d7db2ad293cda0a33e43c9e21480d0cb000e552a420` |
| [paired-b.tar](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/blob/388ce0224311ff4ca9b75f7f0901910679c9a6f7/runs/ut-capacity-3771828-20261226-b/paired-b.tar) | 153600 | `fc291dd4603ff61d0bcc58b4a1126afa55b8955cdb38d21be34d94f1478f8a38` |

## Replay from the public archives

Use a separate directory on a remote worker for each archive. After
extracting the archive there, use an installed project environment.
The replay works from the saved measurements without allocating GPUs.

```sh
python bench/verify_unitriangular.py 41 before/ut-4-41-maxmemory.json after/ut-4-41-maxmemory.json  # A only
python bench/verify_unitriangular.py 53 public-balanced/ut-4-53-balanced.json final-balanced/ut-4-53-balanced.json after/ut-4-53-maxmemory.json  # A only
python bench/verify_unitriangular.py 53 before/ut-4-53-maxmemory.json after/ut-4-53-maxmemory.json  # B only
```

Compare the reported sample digests and projection bounds against
`independent-checks.json`. An incomplete traversal has only a prefix.
The original m=53 baseline on A is retained solely for diagnostics.
Use B for the isolated version comparison on that input.

## Historical packing procedure

These are the Python bodies executed on the workers on 26 December 2026.
They document how the original run directories were reduced. They refer to
ephemeral machine inputs such as `devices.csv`, `host.txt` and
`revision.txt`. Replay above uses the saved public subset instead.
The cases, device count and deadline describe this experiment only.
The string filter was an additional precaution for the selected public
fields. It cannot establish that an arbitrary report is safe to publish.
Keep provider credentials, lease records and private material outside the
public archive.

<details>
<summary>Worker A</summary>

```python
from pathlib import Path
import io, json, os, sys, re, tarfile
sys.path.insert(0, "bench")
from verify_unitriangular import verify
jobs=[("before",41,"maxmemory"),("after",41,"maxmemory"),("before",53,"maxmemory"),("public-balanced",53,"balanced"),("after",53,"maxmemory"),("final-balanced",53,"balanced")]
rows={}
result={}
def emit(tar,filename,obj):
 raw=json.dumps(obj,separators=(',',':')).encode()
 assert not re.search(rb'(?i)(hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|github_pat_|Bearer |ssh-rsa|/root/|@vast|GPU-[a-z0-9]{8}-|https?://|private_key)',raw),filename
 info=tarfile.TarInfo(filename)
 info.size=len(raw)
 tar.addfile(info, io.BytesIO(raw))
with tarfile.open("paired-a.tar","w") as tar:
 for k in ('pilot_transfer','unitriangular','verify_unitriangular','rapaport_auto'):
  tar.add("bench/"+k+".py")
 hostdata=Path("devices.csv").read_text().splitlines()
 meta=dict(gpu=[dict(name=line.split(",")[0],memory=line.split(",")[2],capability=line.split(",")[3],driver=line.split(",")[4]) for line in hostdata[1:]],
    connection=next(line.split()[2] for line in Path("host.txt").read_text().splitlines() if line.startswith("GPU0")),
    before=Path("before/revision.txt").read_text().strip(),after=Path("after/revision.txt").read_text().strip(),
    final_balanced=Path("final-balanced/revision.txt").read_text().strip(),
    validator="fe4cf3b0896c50fe48506bfa885c14566557f22a",note="before/ut-4-53-maxmemory is diagnostic only. An unrelated test tried GPU admission during baseline screening. Use paired-b for the version comparison at m=53. public-balanced and after compare presets with the same new install. final-balanced measures the follow-up policy on that host.")
 print(meta)
 emit(tar,"provenance.json",meta)
 for dirname,m,preset in jobs:
  f=Path(dirname)/f"ut-4-{m}-{preset}.json"
  row=json.loads(f.read_text())
  assert row['preset']==preset and row['seconds']==600 and row['gpus']==2 and not row['peak'].get('error')
  v=verify(f,4,m)
  result[str(f)]=v
  prev=rows.get(m)
  if prev:
   size=min(len(prev['layer_sizes']),len(row['layer_sizes']))
   assert all(row[k] and row[k]==prev[k] for k in ('native_sha256','cuda_library_sha256','graph'))
   assert row['layer_sizes'][:size]==prev['layer_sizes'][:size]
   if prev['status']==row['status']=='COMPLETE':
    assert row['layer_sizes']==prev['layer_sizes']
  if not prev or len(row['layer_sizes'])>len(prev['layer_sizes']):rows[m]=row
  emit(tar,str(f),row)
  if v['status']=='COMPLETE':
   for a in f.with_suffix('').glob("run-*/result/report.json"):
    actual=json.loads(a.read_text())
    if actual['graph_digest']==row['graph']:
     subdir=f.with_suffix('')/'run-sample/result'
     emit(tar,str(subdir/'report.json'),{k:actual[k] for k in ('graph_digest','layer_sizes','status')})
     emit(tar,str(subdir/'states.json'),{'current':json.loads(a.with_name('states.json').read_text())['current']})
  e=row['execution_selection']
  print(f,row['status'],row['reason'],len(row['layer_sizes'])-1,sum(row['layer_sizes']),row['api_s'],row['pilot_s'],row['bfs_seconds'],e['selected'],e.get('production_resident_planes_confirmed'),e.get('production_prefix_confirmed'),row['peak'],row['traversal_traffic'].get('totals'))
  print([(x['candidate'],x.get("reason"),x.get("capacity_stop"),x.get("last_depth")) for x in e['attempts']])
  print('strategy',e.get('bayesian_challengers') or (e.get('screening') or {}).get('bayesian_challengers'))
 emit(tar,"independent-checks.json",result)
 print(result)
```

</details>

<details>
<summary>Worker B</summary>

```python
from pathlib import Path
import io, json, os, sys, re, tarfile
sys.path.insert(0, "bench")
from verify_unitriangular import verify
jobs=[("before",53,"maxmemory"),("after",53,"maxmemory")]
rows={}
result={}
def emit(tar,filename,obj):
 raw=json.dumps(obj,separators=(',',':')).encode()
 assert not re.search(rb'(?i)(hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|github_pat_|Bearer |ssh-rsa|/root/|@vast|GPU-[a-z0-9]{8}-|https?://|private_key)',raw),filename
 info=tarfile.TarInfo(filename)
 info.size=len(raw)
 tar.addfile(info, io.BytesIO(raw))
with tarfile.open("paired-b.tar","w") as tar:
 for k in ('pilot_transfer','unitriangular','verify_unitriangular','rapaport_auto'):
  tar.add("bench/"+k+".py")
 hostdata=Path("devices.csv").read_text().splitlines()
 meta=dict(gpu=[dict(name=line.split(",")[0],memory=line.split(",")[2],capability=line.split(",")[3],driver=line.split(",")[4]) for line in hostdata[1:]],
    connection=next(line.split()[2] for line in Path("host.txt").read_text().splitlines() if line.startswith("GPU0")),
    before=Path("before/revision.txt").read_text().strip(),after=Path("after/revision.txt").read_text().strip(),
    validator="fe4cf3b0896c50fe48506bfa885c14566557f22a",note="Time-isolated version pair. No concurrent test.")
 print(meta)
 emit(tar,"provenance.json",meta)
 for dirname,m,preset in jobs:
  f=Path(dirname)/f"ut-4-{m}-{preset}.json"
  row=json.loads(f.read_text())
  assert row['preset']==preset and row['seconds']==600 and row['gpus']==2 and not row['peak'].get('error')
  v=verify(f,4,m)
  result[str(f)]=v
  prev=rows.get(m)
  if prev:
   size=min(len(prev['layer_sizes']),len(row['layer_sizes']))
   assert all(row[k] and row[k]==prev[k] for k in ('native_sha256','cuda_library_sha256','graph'))
   assert row['layer_sizes'][:size]==prev['layer_sizes'][:size]
   if prev['status']==row['status']=='COMPLETE':
    assert row['layer_sizes']==prev['layer_sizes']
  if not prev or len(row['layer_sizes'])>len(prev['layer_sizes']):rows[m]=row
  emit(tar,str(f),row)
  if v['status']=='COMPLETE':
   for a in f.with_suffix('').glob("run-*/result/report.json"):
    actual=json.loads(a.read_text())
    if actual['graph_digest']==row['graph']:
     subdir=f.with_suffix('')/'run-sample/result'
     emit(tar,str(subdir/'report.json'),{k:actual[k] for k in ('graph_digest','layer_sizes','status')})
     emit(tar,str(subdir/'states.json'),{'current':json.loads(a.with_name('states.json').read_text())['current']})
  e=row['execution_selection']
  print(f,row['status'],row['reason'],len(row['layer_sizes'])-1,sum(row['layer_sizes']),row['api_s'],row['pilot_s'],row['bfs_seconds'],e['selected'],e.get('production_resident_planes_confirmed'),e.get('production_prefix_confirmed'),row['peak'],row['traversal_traffic'].get('totals'))
  print([(x['candidate'],x.get("reason"),x.get("capacity_stop"),x.get("last_depth")) for x in e['attempts']])
  print('strategy',e.get('bayesian_challengers') or (e.get('screening') or {}).get('bayesian_challengers'))
 emit(tar,"independent-checks.json",result)
 print(result)
```

</details>

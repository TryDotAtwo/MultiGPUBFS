# Install MultiGPUBFS on Linux

For a clean environment, use the [pinned GitHub install](../README.md#run).
All nodes in a cluster should use the same revision.

If only MultiGPUBFS needs CUDA, install CPU PyTorch **before** the GitHub
command to avoid downloading PyTorch's GPU libraries. This combination
[ran CayleyPy on two RTX 3060 GPUs](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/13dc71d393bf1b6879aed731dfaa5598ba73160e/docs/acceptance/2026-12-18-small-maxmemory)
with Python 3.11 and a CPU CayleyPy graph.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0+cpu"
```

## dev91 universal package

Use the [pinned command](../README.md#run) on every node. The
[selector revision](https://github.com/TryDotAtwo/MultiGPUBFS/commit/692caf4d900916c81c01e743fea0eb77016bcf00)
uses the same universal native components as dev89. The
[release check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52129188273)
resolved all supported targets to a shared executable and CUDA library,
checked the packaged selector sources and verified the downloaded wheel digest.
This check covers packaging. GPU completion with dev91 remains unverified.
The [five-device dev90 attempt](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52121206492)
hit its pilot deadline before returning a traversal. In dev91, matched timing
blocks support a conditional upper estimate of the value of switching plans.
A potentially reusable complete answer keeps its opportunity to finish.
The production reserve covers the measured prefix and one more expansion
at projected prices. It does not guarantee the remaining traversal will fit.

 The [single-device traversal](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52099903185)
used dev89. Its timings describe that run only.

## dev77 preview

The [public installer check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51982015366)
installed the [published wheel](https://github.com/TryDotAtwo/MultiGPUBFS/releases/tag/native-runtime-cli-603662d06bf6)
by SHA-256 and fetched the pinned native components from a fresh cache.
Both the SM86 and universal shared libraries loaded the same executable
and reported the required HASH stop and interval capabilities. This
check did not run a GPU traversal. The [measured balanced pair](resident-route-batches.md#native-admission-and-full-comparison)
used that executable with the SM86 library and the Python code from
603662d. The controller supplied the executable explicitly. The
[earlier mapping comparison](affine-owner-intervals.md#measured-full-traversals)
covers both presets before the larger batch policy. These measurements
do not establish a speedup on a different architecture or a cluster.

Use the [wheel command](../README.md#run) for a Git-free installation.
To install the same package from the pinned GitHub source on Linux, run

```bash
python -m pip install "multigpubfs[cayleypy,search] @ git+https://github.com/TryDotAtwo/MultiGPUBFS.git@a60e4c640e2167025355eae14182a57e9a4c9153"
```

## dev73 candidate

The [installed package checks](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51519762201)
cover the wheel and GitHub source installation. The SM86 and universal
runtimes include parallel verification of large CSR files reopened in
the same session. Ordinary files are still read in full. A sealed snapshot
remains opt-in. See [measurements and limits](automatic-counts.md).

For either installation below, if CayleyPy runs on CPU and only the native
workers use CUDA, install CPU PyTorch first to avoid a second CUDA stack.
The dev73 wheel was exercised with this version on Linux and Python 3.11.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.10.0+cpu"
```

For a pinned source install on Linux with Python 3.10 or later, run

```bash
python -m pip install "multigpubfs[cayleypy,search] @ git+https://github.com/TryDotAtwo/MultiGPUBFS.git@c753805ca79b0d5edf951e4a9bf7b11a56773a12"
```

The candidate wheel is also available without Git. Save it under the
standard wheel name before installing.

```bash
wheel=multigpubfs-0.2.0.dev73-py3-none-any.whl
curl -fLsS -o "$wheel" "https://github.com/TryDotAtwo/MultiGPUBFS/releases/download/native-runtime-sm86-20261224-r1/dev73-$wheel" &&
echo "7295f24f8a6ee01bb207d9ed7da69f774fca90aa7424064d7e0393e6b2a8b0bf  $wheel" | sha256sum -c - &&
python -m pip install "./${wheel}[cayleypy,search]"
```

The release tag identifies the storage location. The wheel selects the
runtime using the visible GPU architecture and cluster placement.

### Installed dev73 results

On [two RTX 3060 GPUs](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/bcf76aa98693d73c42ef2e28f59c6acca44cf782/runs/installed-dev73-c753805-20261224),
the CayleyPy entry point with a borrowed session completed M2(15,4)
without a domain hint. Both calls matched 110 archived layer counts and
returned the same 29 terminal states. Each sent 18,360,483,832 bytes.

| Installation | Preset | API (s) | Selection (s) | Native (s) | Peak bytes per GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| GitHub source | balanced | 99.30 | 23.25 | 71.22 | 11,133,321,216 |
| Candidate wheel | maxmemory | 119.42 | 24.07 | 94.23 | 11,368,202,240 |

These calls exercised different presets. They cannot isolate installation
overhead. Source installation also completed LiveJournal in 1.58 s with
all layer sets checked against SciPy and solved a Pancake nearest query
in 11.61 s with an 11-move witness matching the adjacency lower bound.
The installed wheel matched the Globe(11,1) oracle counts and terminal
sample with CPU PyTorch. Physical execution here covers SM86 only.

## Changes in dev72

With `preset="maxmemory"`, nearest and window searches can use a larger
host hash index during packet reduction or at the smallest legal packet.
This requires a fresh collective RAM allowance at least twice the previous
maximum. The retry budget stays fixed. A cancelled or timed-out retry
reports the interruption while preserving the best committed prefix.
Interrupted window receipts must cover every claimed length with committed
rows or joins. See [path recovery](bfs-session.md) for the report fields.

## Changes in dev71

For a full archive, use `session.bfs(graph, preset="maxmemory", save_all_states=True)`.
On a warm group with too little space for an isolated NCCL pilot, the
selector can start directly with packed affine keys and a bounded hash
index in host RAM. This requires a certified coordinate program and live
admission on every rank. The archive still contains original states.
If a capacity retry succeeds, later calls can reuse the completed plan
after checking live GPU memory, host limits, disk space and the codec.
Replay runs BFS again. It does not reuse previously computed distances.

On two RTX 3060s, the local control refused the request before layer zero.
The updated local session completed all 44,000,006 states in 106.94 s,
then 103.97 s on repeat. In a separate two-rank run on one machine, the
first call fell from 257.24 s to 110.29 s by avoiding two restarts.
Both checks used the installed Python code before the version bump and
verified every archived state across 27 layers. These results cover the
tested graph and memory pressure. See the
[measurements and reproduction steps](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/50e8dece21b61aec1ba8382ae817d41ccd30bbd3/docs/acceptance/2026-12-22-archive-snapshot-replay).
The native binaries and component index are unchanged from dev70.

## Changes in dev70

The Python planner keeps warm workers eligible when the cold reserve
would leave zero bytes for the graph. For permutation graphs, maxmemory
can rule out a retry when even an optimistic storage limit cannot hold
a proven lower bound on the states reachable through the next depth.
The planner uses disjoint move supports and chains of fixed symbols or
symbol sets. It takes the larger bound, since the two counts can overlap.
Disk and VRAM checks share this calculation for the same graph and depth.
Live admission still checks the actual resources for every plan.

Before starting external CSR workers, ranks must agree on the packet
format, TX/RX slot counts and routing policy. For CSR_CLUSTER_WIRE_MISMATCH
check MGBFS_SEGMENT_CSR_HEADERLESS, MGBFS_SEGMENT_PACKET_RING_SLOTS and
MGBFS_SEGMENT_PACKET_RX_SLOTS on the reported rank against rank zero.
For CSR_CLUSTER_ROUTE_POLICY_MISMATCH check the CSR tuning overrides on
each rank. The result records the requested geometry in csr_wire_plan.
These checks do not require identical local edge distributions.

The CUDA binaries and component index are unchanged from dev69.

## Changes in dev69

After a complete external maxmemory recovery, a session can reuse the
selected hash plan even if the next automatic search proposes different
optional batch and shard sizes. The selected plan must remain available,
and each call still checks its resources and produces fresh output.
Counts and full archives use separate profiles. Changes to the selected
recipe, output contract or hardware still invalidate the match.

In the [archive replay experiment](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/1eb0b7f/docs/acceptance/2026-12-22-archive-cache)
on one host with two RTX 3060 GPUs, the second call fell from 14.93 s on
dev68 to 4.31 s with the archive fix. A third call took 4.35 s. Each
archive contained all 1,048,575 expected states. These measurements
precede the shared counts and archive eligibility checks. They do not
establish a counts-only speedup.

A separate [counts-only comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/49efc4c/docs/acceptance/2026-12-22-counts-cache)
used the released wheels on one host with two RTX 3060 GPUs. The repeated
API call took 8.03 s on dev68 and 3.22 s on dev69 (2.49x faster).
Native BFS took 1.94 s in both runs. All 21 layer sizes and returned
terminal samples matched. This comparison did not check full state sets.

## Changes in dev68

When a reference hash pilot stops for lack of memory, external
`maxmemory` sessions can give the first compatible alternative a larger
share of the remaining screening time. The allowance depends on the
observed reference time and stays within the same selection deadline.

In a [warmed two-rank archive comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/efc7bf4/docs/acceptance/2026-12-22-external-budget)
on one host with two RTX 3060 GPUs, the alternative completed in the first
round. API time fell from 63.93 s on dev67 to 14.98 s on the selector
included in dev68. Both archives matched all 1,048,575 states across 21
layers at the same peak VRAM. The native traversal took 3.33 s and 3.39 s
respectively. This comparison measures the time saved by avoiding another
round of selection on this workload.

## Changes in dev67

External `maxmemory` sessions now carry a verified capacity stop into the
final round of automatic selection. A completed packed affine hash trial
can supply the result directly when its coordinate certificate, reference
prefix, rank geometry and requested output all match.

The [installed-code comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/3ab1781/docs/acceptance/2026-12-22-external-archive-recovery)
used two external ranks on one host with two RTX 3060 GPUs. In one warmed
pair with full state export, API time fell from 87.60 s on dev66 to 64.21 s
on the code included in dev67. The returned native traversal took 3.38 s
and 3.41 s respectively. Both archives matched all 1,048,575 expected
states across 21 layers. Peak GPU memory was unchanged. The improvement
came from avoiding repeated work during selection. This measurement does
not cover separate machines or counts-only performance.

## Changes in dev66

With `preset="maxmemory"`, a native capacity stop in the reference hash
pilot can be followed by a complete hash traversal under another admitted
plan. Local and external sessions can now publish that second result without
running BFS again. The completed layers must agree with the reference prefix.
This does not establish a speed comparison with the unfinished run.

With `save_all_states=True`, keep the output directory on each rank available
until publication finishes. Each rank checks its own archive. The coordinator
publishes the combined manifest only after all ranks confirm the same trial.
An incomplete disk export cannot count as a complete archive.

The [external recovery check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50957799746)
used simulated rank launches and real archive files for 131,101 states.
It covers both counts and archive publication. Physical GPU performance
for this recovery path is still unverified. The GPU component index is
unchanged from dev65.

## Changes in dev65

The [installed dev65 check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50953065115)
exercised the public archive and labelled window APIs and loaded both SM86
and universal components on a CPU runner.

Automatic two-rank CSR traversal now reduces the packet window by powers of
two until both ranks have room for the same batch. The selector accounts for
the adjacency, rounded bitmap planes, per-rank reserve and queue workspace.
Small shards and explicit route choices retain their existing behavior.
Local sessions and external ranks use the same calculation. The native
components are unchanged from dev64.

In a [paired run on two RTX 3060 GPUs](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/0891ead5d7882002d82ac0a86089f3a648f552ee/docs/acceptance/2026-12-22-csr-window)
the installed source revision e4f33b5 selected a batch of 32,768 under
pressure where dev64 selected 4,096. All 17 archived vertex sets matched
the construction. BFS took 281 ms versus 713 ms. The public call including
archive completion took 823 ms versus 1,250 ms. This result applies to the
[measured graph and memory conditions](../benchmarks/preset-capacity/csr_windows.py).
The physical pair used the same selector code as dev65.

## Changes in dev64

The [installed package check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50950414353)
ran the public archive and window APIs and loaded both SM86 and universal
components on a CPU runner. Physical GPU measurements below use earlier builds.

Update every rank together. This preview keeps the dev63 native components.
After all ranks retire before the first layer, maxmemory checks the output
directory of the selected retry. A busy directory belonging to a different
plan no longer prevents the restart. The selected plan still needs a free
directory on every rank.

Window retries now charge retained files above the worker's reported peak
against the remaining lineage budget, including for workers without a
committed byte count. A tighter budget can preserve the earlier result
instead of allowing another launch. Check `path_capacity_recovery` for
the selected attempt and `completed_through_length` for output coverage.

The [warmed public path comparisons](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/a3ab7c45d4c1b8e921e3859b84c5f82f7b8f4887/docs/acceptance/2026-12-22-path-presets)
used dev63 on two RTX 3060 GPUs. Both presets completed without restarting.
The [recovery checks](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50948901785)
exercise the changes above with simulated worker observations.

## Changes in dev63

The [installed dev63 wheel check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50944994302)
exercised public API calls and loaded both GPU runtime variants on a
CPU runner. Physical measurements below refer to the indicated builds.

Upgrade every rank together. This version changes the cluster recovery
messages. The native GPU components are unchanged from dev62.

For counts-only maxmemory, a mapped hash index near its RAM limit can
now get one larger allowance after a series stop. This also applies if
an earlier plan ran out of device segments. The lookup bound stays in
force. A restart begins at the seed and preserves the longest committed
prefix. A matching subsequent request can reuse the expanded plan after
fresh admission. Extra free RAM does not require a larger allocation.

The [external rank comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/eedf75b/docs/acceptance/2026-12-22-cluster-snapshot)
reached 44,000,006 states after two stops. Both GPUs were on one node.
The [earlier two-node run](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/eedf75b/docs/acceptance/2026-12-17-multinode-3060)
verified balanced session reuse on four GPUs. It did not exercise the new
maxmemory retry. Both measurements used source installations.
See [capacity recovery](bfs-session.md) for the limits and receipt fields.

## Changes in dev62

The [published wheel check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50934663493)
ran the public archive and labelled window APIs on a CPU runner and
loaded both SM86 and universal components. The GPU timings below apply
to the separate source installations.

Balanced can return a completed reference traversal directly when setup
would dominate another run. On two RTX 3060 GPUs, the
[counts request](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/1944f4c/docs/acceptance/2026-12-22-counts-cutoff)
took 1.08 s instead of 20.37 s despite a slower selected native traversal.
The [archive request](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/d9b470d/docs/acceptance/2026-12-22-archive-cutoff)
took 1.04 s instead of 42.17 s on a separate workload. These comparisons
used source installations before packaging.

Maxmemory now accounts for host index queues, shard reductions and
verified exchange buffers when planning recovery from a capacity stop.
The modular clock solver recognizes actions that provably leave every
reachable state unchanged and preserves original labels for word output.
The GPU binaries are unchanged from dev61.

## Changes in dev61

The [installed package check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50924024630)
exercised the public API and loaded SM86 and universal components on a
CPU runner. The [same published wheel on two RTX 3060 GPUs](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/f6d2390/docs/acceptance/2026-12-22-wheel61)
matched all 135 archived layers and all 60 labelled window words in one
session. Returning to the first graph took 0.872 s including a fresh
archive. The first call took 6.673 s. Native traversal took about 0.55 s
both times. This check did not induce a memory refusal.

A live session can reuse a successful archive communication check for a
matching request on the same warmed workers. A different rank group or
incompatible request still needs admission. Each call creates its own output.
See the [two-GPU source comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/88ef5dd/docs/acceptance/2026-12-22-exchange-reuse).

For nearest and window, maxmemory can move the hash index between GPU
and host memory when all ranks agree on a new budget, even at the minimum
packet size. The [recovery report](bfs-session.md)
records the placement changes. The native component index is unchanged
from dev60. The comparisons above concern the source revisions in the
linked reports.

## Changes in dev60

The [published wheel on two RTX 3060 GPUs](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/890bde7/docs/acceptance/2026-12-22-wheel60)
ran balanced, maxmemory on a second graph, then balanced on the first
graph in a single CayleyPy session. All 135 archived layers matched
independent BFS. On return the session reused the plan, ran a new
communication check, and generated a new archive.

The [installed package check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50918051576)
used the CayleyPy adapter and the same open session for a second graph
and a labelled window search. The workflow loaded both SM86 and
universal components with synthetic device inventories on CPU.

CayleyPy now accepts an open session through `graph.bfs(session=session)`.
The caller closes the session after the last request. Each call produces
a separate result. See the [example](cayleypy-native-integration.md#repeat-calls-in-one-open-session)
and [two-GPU comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/550d635/docs/acceptance/2026-12-22-session-api).

For small permutation domains with a full cold memory reserve on each
GPU, a local balanced archive trial can initialize communication during
the traversal. The domain bounds the work. Completion still requires
the actual traversal and verified rank archives. The [cold worker comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/616a729/docs/acceptance/2026-12-22-cold-archive)
used installed source revisions on two RTX 3060 GPUs. Native components
are unchanged from dev59.

## Changes in dev59

The [package workflow](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50913065070)
checked clean installations and installed APIs on CPU.
The [published wheel on two RTX 3060 GPUs](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/3da5a29/docs/acceptance/2026-12-22-wheel59)
ran both presets through CayleyPy 0.2.0 with CPU Torch 2.8.0+cpu.
All archived layer sets matched the independent traversal for 5,040 and
362,880 vertices. Both dev58 and dev59 returned the completed pilot
in the balanced comparison. The new resident startup condition was
not needed in that run.

This Python update uses the same native GPU components as dev58.
For a short local traversal with an archive, the selector can keep a
completed pilot even when starting another worker becomes cheaper.
If publication fails during maxmemory recovery, check the coverage of
the archive that remains published. A longer unpublished attempt does
not extend that coverage.

For nearest and window, maxmemory refreshes the host memory budget
before another retry with a smaller packet. Ranks on one node share
that budget. If a rank loses its RAM observation, the next attempt can
request a device index. The report records each attempt, including
failed admissions. Recovery can restart from the seed.

The installed source revision was exercised on two RTX 3060 GPUs
with [nearest](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/6c39bde/docs/acceptance/2026-12-22-path-refresh)
and [window](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/8a662ed/docs/acceptance/2026-12-22-window-refresh).
These tests withheld a memory observation on one rank. They cover
one node and do not establish a speed advantage across workloads.

## Changes in dev58

The [published wheel on two RTX 3060 GPUs](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/b393b6d/docs/acceptance/2026-12-21-wheel58)
ran both presets through CayleyPy 0.2.0. All saved states matched an
independent traversal on every layer for 7 and 9 positions. In the tested
Vast image pip downloaded about 3.24 GB of dependencies including GPU
PyTorch, plus 337 MB for native prefetch. Use the CPU PyTorch option
above when only MultiGPUBFS needs CUDA.

For counts-only requests in a warm local session, maxmemory can
[return the first complete traversal](bfs-session.md#when-maxmemory-can-return-a-completed-pilot)
when every rank confirms its actual allocation. Later requests recheck
the plan against current resources and run a fresh BFS. An incomplete
first traversal still goes through capacity recovery.

The [package workflow](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50902856420)
verified installation and API contracts on CPU. Physical acceptance on
two RTX 3060 GPUs covered [first completion](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/9a15e3e/docs/acceptance/2026-12-21-counts-resident)
and [profile reuse](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/c59c116/docs/acceptance/2026-12-21-counts-replay)
on installed source revisions before packaging. The GPU components are unchanged.

## Changes in dev57

Upgrade every rank together. The cluster catalog now accepts the same
certified modular matrix hash plans as local sessions. Automatic
[completed pilot reuse](bfs-session.md#when-maxmemory-can-return-a-completed-pilot)
can avoid running the selected BFS again for counts-only maxmemory queries.

The [installed wheel checks](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50892368329)
ran on CPU. The [two-GPU results](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/53ac376f0563daec1b18ace3d083b50a998e3449/docs/acceptance/2026-12-21-counts-held)
cover the warm first result and the repaired cluster catalog before packaging.
Reuse after comparing several complete candidates has contract tests only.

## Changes in dev56

Local sessions and the cluster coordinator can reuse a certified radix
decoder across traversal and path requests with the same ordered actions
and start. Segmented maxmemory path recovery can move the index back
to the GPUs if a rank loses host memory information. At the minimum
packet size, a change in placement alone can justify another attempt.

[Installed package checks](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/50883600182)
ran on CPU. The [two-GPU nearest comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/077954a01b5bbc63c255e4c6364a1597e67c5b94/docs/acceptance/2026-12-21-path-ram-loss)
used the same implementation before the version bump. It covered transient
VRAM pressure and missing host inventory on one rank, with a 2048-row retry.
The minimum packet case has contract tests only.

## Update an existing environment

Several development revisions share a version number. To update the selector
without reinstalling PyTorch or other existing dependencies, run the following
from outside any checkout in the environment used by your job.

```bash
python -m pip install --force-reinstall --no-deps "multigpubfs @ https://github.com/TryDotAtwo/MultiGPUBFS/releases/download/python-dev72-80b38c1/multigpubfs-0.2.0.dev72-py3-none-any.whl#sha256=3e6bf54eb4de23e6d0f92b650be528591b132a216a6697355b565d64f9933e41"
python -m pip install "multigpubfs[cayleypy]==0.2.0.dev72"
```

For route queries, use `[cayleypy,search]` in the second command to include PyArrow.
Restart the Python process or notebook kernel. To check the installed Python
revision independently of the CUDA build, run

```python
from importlib.resources import files
import json

info = json.loads(files("multigpubfs").joinpath("_package_info.json").read_text())
print(info["source_commit"])
```

The wheel pins Python revision `80b38c126bf21ff7e2c063acaaed4c20b1eddebb`.
For a different revision, install a checkout as shown below.

## Run the current checkout with prebuilt GPU components

On Linux x86_64 with a compatible NVIDIA driver, run this from the repository
root using Python 3.10 or newer. Start the example outside the checkout so
Python imports the installed package.

```bash
python -m pip install --upgrade ".[cayleypy]"
```

On a host where CayleyPy runs on the CPU and MultiGPUBFS owns the CUDA
runtime, you can install a compatible CPU build of PyTorch first. This
avoids downloading a second CUDA toolkit for PyTorch. For example, on a
supported Linux x86_64 Python installation, use the following in a fresh
environment to include the optional Atlas dependencies.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0+cpu"
python -m pip install ".[cayleypy,atlas]"
```

The first native call fetches the matching executable, CUDA kernels and
runtime dependencies into the cache. For offline compute nodes, follow the
[prefetch instructions](#prefetch-on-a-login-host-without-a-gpu) first.

```python
from multigpubfs import GraphDefinition, open_session

graph = GraphDefinition.permutation([[1, 0, 2], [0, 2, 1]], [0, 1, 2])
with open_session(gpus=2) as session:
    result = session.bfs(graph, preset="balanced", save_all_states=True)
print(result.bfs_completed, result.layer_sizes, result.output)
assert result.bfs_completed and list(result.layer_sizes) == [1, 2, 2, 1]
```

Use `gpus=1` on a single GPU. Choose `preset="maxmemory"` to search for
another exact plan when the graph exceeds the available memory. Check
`result.execution_backend` for the actual solver. With `save_all_states=True`, read any committed layer
with `result.iter_states(depth)` even after the session closes. For a CayleyPy
graph, use [the adapter](cayleypy-native-integration.md).

## Build the native runtime from source

When modifying the native code, build the matching Python, Rust and CUDA
sources from this checkout. Use Linux x86_64 with a compatible
NVIDIA driver, CUDA toolkit, CMake 3.22+, a C++17 compiler and Rust 1.75.
Set `MGBFS_NCCL` to an NCCL installation with `include/nccl.h` and
`lib/libnccl.so.2`. Set `MGBFS_CUTLASS` to a CUTLASS checkout at
`ffa119a1255d78998536107466cc7097ecefa393`. Set `MGBFS_CUDA_LIBS`
to the toolkit's CUDA runtime library directory.

```bash
MGBFS_BUILD=$(mktemp -d)
cmake -S cuda -B "$MGBFS_BUILD/cuda" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=OFF \
  -DMGBFS_EXPERIMENTAL_PACK4=ON -DMGBFS_NCCL_ROOT="$MGBFS_NCCL" \
  -DCUTLASS_ROOT="$MGBFS_CUTLASS"
cmake --build "$MGBFS_BUILD/cuda" --parallel 2
MGBFS_CUDA_LIB_DIR="$MGBFS_BUILD/cuda" MGBFS_CUDART_LIB_DIR="$MGBFS_CUDA_LIBS" \
  cargo +1.75.0 build --target-dir "$MGBFS_BUILD/target" --locked --release \
  -p mgbfs-cli --features cuda
export MGBFS_EXECUTABLE="$MGBFS_BUILD/target/release/mgbfs"
export LD_LIBRARY_PATH="$MGBFS_BUILD/cuda:$MGBFS_CUDA_LIBS:$MGBFS_NCCL/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install .
"$MGBFS_EXECUTABLE" key-info
```

Set the architecture to `75` for T4 or `86` for RTX 3060. Use a quoted
semicolon-separated list for a common build across different GPU models.
Run the example above in the shell where you exported the executable path.

Install `pyarrow>=14` to run the native route examples in the
[session guide](bfs-session.md). The packaged Linux wheel build is defined in
[`package-native.yml`](../.github/workflows/package-native.yml).

For maintainers, pushing a source candidate to `codex/package-native/**` builds
the universal wheel and checks its installed Python/native interface outside
the checkout. Python-only candidates reuse a compatible unexpired production
bundle after checking its native inputs and payload; native changes use a fresh
build. Manual workflow dispatch retains the other target architectures.
This produces an Actions artifact, not a release. A diagnostic CUDA component
built without Pack4 is not a replacement for the complete production bundle.

## Published native component identity

An ordinary source installation resolves the installed component index for the
allocated GPUs. In dev91 every supported target resolves to the same
CLI and CUDA library. Historical indexes may contain dedicated pairs.
The package verifies shared runtime files by checksum.
The installed package metadata and resolved native manifest
record the Python package, native CLI and CUDA source revisions separately.

Historically, the dedicated SM86 pair and the [universal build](https://github.com/TryDotAtwo/MultiGPUBFS/releases/tag/native-runtime-universal-20261220-r16) both included the codec for the [quadratic state export example](bfs-session.md#quadratic-state-export).
The [two RTX 3060 measurements](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/58ae8e6/docs/acceptance/2026-12-20-quadratic)
used Python revision `4ce2b63`. Later Python changes include archive publication
and pilot reuse. Check the rank reports for the codec actually executed.

`python -m multigpubfs prefetch --sm 86` prepares the components selected by that
installed index. This checks files and hashes; successful GPU execution must be
confirmed separately. The managed cluster launcher compares the installed
index digest and each rank's compatible component before downloading files.
Matching ranks can use the same dedicated pair as a local run. Different
index digests stop preparation. Different component choices on the same
index require the universal build, as do external ranks outside the managed
launcher. For these jobs prepare each node with
`python -m multigpubfs prefetch --sm universal --timeout 1200`.
A successful local SM86 run provides
no execution evidence for another architecture or a multi-node deployment.

## Install the pinned dev44 release

Use this historical version only to reproduce dev44 experiments. It predates
the current automatic recovery policy. For a new job, use the [current installation](../README.md#run).

This is an experimental release for Linux x86_64 NVIDIA GPU jobs. The same
command works on a login host and a GPU worker; no target-host compilation is
required. After upgrading, start a new Python process.

```bash
python -m pip install --upgrade "multigpubfs[cayleypy] @ https://raw.githubusercontent.com/TryDotAtwo/MultiGPUBFS/b2ed1712e6c79f7402b45f961355899cb2e80c3f/wheels/multigpubfs-0.2.0.dev44-py3-none-any.whl#sha256=29b1ffdf6d31b194184e0d377e83e22b0f8b8c7b1355b36ff7b09eda5bdfd10b"
```

For Kaggle use the same quoted argument after `%pip install --upgrade`,
with Internet and GPU enabled. Import alone does not download native files.

## Prefetch on a login host without a GPU

Select all SM versions you expect, or use `--all` for every target including
the universal fallback. The shared location must be visible and writable to
the later GPU jobs.

```bash
export MGBFS_NATIVE_CACHE=/path/to/shared/multigpubfs-cache
python -m multigpubfs prefetch --sm 86,100,120
# Alternatively: python -m multigpubfs prefetch --all
```

Use `--all --dry-run` to inspect download sizes. The shared CUDA/NCCL archive
is content-addressed and reused if already cached from the prior package.
On every job set the same cache path and `MGBFS_NATIVE_OFFLINE=1` to forbid
downloads; missing preloaded components fail explicitly.

## CayleyPy persistent BFS

```python
import cayleypy
import multigpubfs
from multigpubfs.generic_session import persistent_graph_workers

multigpubfs.enable_native(multigpubfs.NativeOptions(
    devices=(0, 1),  # set to the logical devices allocated to this job
    memory_backend="segmented",
    segment_rows=2**32,  # maximum rows per bank, configurable
))
try:
    with persistent_graph_workers():
        for n in (4, 5, 6):
            graph = cayleypy.CayleyGraph(cayleypy.PermutationGroups.coxeter(n), device="cpu")
            result = graph.bfs()
            print(n, result.bfs_completed, result.layer_sizes)
            if result.bfs_completed:
                print("diameter:", result.diameter())
            else:
                print("last completed depth:", result.completed_depth)
finally:
    multigpubfs.disable_native()
```

`device="cpu"` constructs a CayleyPy graph definition; the native BFS uses
the GPUs specified in `NativeOptions`. The alternate exact
`permutation_bitmap` backend supports permutation actions only. The existing
`legacy` backend remains the default for compatibility. The CLI accepts `--memory-backend segmented --segment-rows 4294967296`
or `--memory-backend permutation_bitmap`. Changing the configured maximum
does not force allocation of a full segment on a smaller GPU.

`INCOMPLETE` is not a completed graph or diameter. Segmented storage does
not guarantee that a graph fits. The bitmap covers a closed multiset domain
derived from the start state; positional orbits reduce that domain where
supported. The domain may still be larger than the reachable set.

The segmented and permutation-bitmap CayleyPy paths return exact layer counts
and limited state samples, not a full archive of all layers, edges, hashes or
paths. `get_layer` is available only for layers retained in full. A cache
hit, successful compilation, or a reported SM does not establish correctness
or speed on a target GPU.

## Diagnosis and limits

```bash
python -m multigpubfs doctor
python -m multigpubfs doctor --deep --total-timeout 1800
```

The new backends have exact small-oracle and S12/S13 evidence on RTX GPUs;
SM100/B200 and SM103/B300 were compiled but have not been hardware-accepted
for this release. More than 2^32 simultaneously resident states on one GPU
and complete S14 remain unverified. Python 3.10+, Linux x86_64, a compatible
NVIDIA driver and the GLIBC/GLIBCXX versions in the native manifest are
required. [Architecture, timings and limitations](experimental-memory-backends.md).

[Pinned dev44 wheel and SHA-256](experimental-segmented.md) Р вЂ™Р’В· [GPU acceptance and limitations](https://github.com/TryDotAtwo/MultiGPUBFS/blob/72a3e2a0b0521985229823cc6c4c959ec22d81fd/docs/acceptance/2026-11-22-dev44-advisory.md)

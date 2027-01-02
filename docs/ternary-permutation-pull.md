# In-place ternary pull, including undirected graphs with same-layer edges

For an arbitrary undirected graph rooted at a vertex, an edge goes
between levels whose distances differ by at most one. Therefore
`F[t+1] = N(F[t]) \\ (F[t-1] union F[t])`.
Unlike bipartite retirement, this identity allows same-level edges.

Use the three stored states neutral, current, previous. During a
pull step, *keep every current digit unchanged*. Clear old previous
digits to neutral. For each old neutral vertex, mark previous-colour
if and only if a neighbor has current-colour. All reads of other words
test only current-colour membership, which is invariant throughout
the step. One owner writes each packed word once. After all word
updates complete, exchange the meanings of current and previous.
This proves the exact transition for arbitrary word update order;
earlier neutral retired vertices cannot be neighbors of the current
layer. Identity edges do not matter. It does not apply to arbitrary
directed graphs whose reverse distances are unbounded.

A uint32 stores 20 trits since 3^20 <= 2^32 < 3^21. Therefore a full
ambient domain of D vertices needs exactly 4*ceil(D/20) bytes, or
1.6 bits per vertex up to word padding. This is 20% less than a
two-bit arena, without an extra generation bitplane. It is not a proof
of fast push, nor does it exclude more compressed representations.

## Native permutation candidate

The generic multiset rank codec stores arbitrary contiguous physical
symbol ordinals including repeats. At a suffix with m positions and
M arrangements, the prefix block for token a has exactly M*c[a]/m
arrangements; the quotient/remainder split prevents uint64 overflow.
The root can have arbitrary rank. All actual nonidentity action rows
are checked for inverse closure before allocating. No specific graph,
permutation or label count is assumed beyond the native rank bounds
(20! fits uint64, 21! does not). The Python certificate removes only
globally fixed coordinates, derives the multiset domain, and can
certify full reachability through actual transposition conjugates.

CUDA uses one warp per 20-trit word, ballot and reduction to form
the new word and count new states. In-place reads and writes of an
atomic word require the correct CUDA scope despite the logical
invariance; ordinary concurrent loads/stores would be a data race.
Use device-scope relaxed atomics on one device, or system-scope on
multiple devices only after both directed peer access and native
peer atomics have been verified at the actual GPU pair. The official
[CUDA memory model, sections Atomicity and Data Races](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html)
specifies this scope requirement. All devices synchronize before
switching colours and before freeing storage, including on failure.
Direct peer read traffic is not measured by explicit send counters.

## Evidence

- 144,555 independent C++ multiset rank controls over degrees 2..20:
  small domains use lexicographic enumeration; large-domain ranks
  are also checked by a separate widened-integer counting formula.
- 400 arbitrary finite undirected graph controls, including loops and
  disconnected components, randomly ordered word updates. Every
  complete layer matches ordinary visited BFS. Complete actual
  Rapaport M2(7,1), M2(7,2), M2(8,2) also match every exact layer.
- Actual graph certificates for M2(14,1), M2(15,1), M2(15,4) all
  prove full multiset reachability and inverse closure. Exact arena
  geometry, in GiB:

| Graph | Vertices | Ternary | Two-bit |
|---|---:|---:|---:|
| M2(14,1) | 87,178,291,200 | 16.238 | 20.298 |
| M2(15,1) | 1,307,674,368,000 | 243.573 | 304.467 |
| M2(15,4) | 54,486,432,000 | 10.149 | 12.686 |

For M2(15,1), the separate certified one-bit bipartite method remains
smaller. On M2(15,4), a synthetic 12-GiB usable inventory fits this
arena including the existing context guard, labels, counter and
sample capacity. The two-bit arena alone cannot fit. Concurrent multi-rank
estimates require native atomic-link evidence; direct-only serialized
owner sweeps are separately described below.

- CUDA is compiled and linked. Physical GPU execution, throughput
  and memory peaks have not been measured. The native backend and
  host capacity assessment are a narrowly admitted ordinary local
  capacity fallback, as described below. Pull scans the entire ambient domain at each
  layer, and terminal extraction and remote reads may be expensive.
  A fitting measured push or one-bit alternative remains preferred
  unless comparison or witnessed capacity establishes otherwise.

## Ordinary local capacity admission

The normal count-only local session now considers this alternative after
the old default and all other exact arms refused ordinary admission.
The one-bit certified grade is tried first when it fits, and explicit
arena overrides or a full archive contract are preserved. Independently
proved reachability and actual usable memory must place the full arena
below the two-bit necessary floor. For multi-device placement a separate
native probe checks both access and atomic-link capability for every
ordered GPU pair; the execution repeats the checks before allocating.
The direct-only serialized alternative below preserves the same memory
geometry without concurrent remote mutation.
No peer probe is needed when a single GPU suffices. The worker verifies
array bytes and restores exact multiset lexicographic terminal ranks,
including arbitrary repeated/non-sorted root labels. The receipt records
20 trits per word explicitly, and leaves timing and peer traffic
unmeasured. This is a capacity-only option; existing layered performance
reviews and external worker paths are unchanged.

## Direct peer reads without native peer atomics

The original concurrent owner sweeps require system-scope atomics on
all participating directed links. This is not a necessary condition
for the mathematical recurrence. If reciprocal direct access exists
but native atomic support is missing, process one physical owner
at a time. During a given launch only that owner's words change:
use device-scope atomic accesses to its own arena and ordinary
read-only accesses to every other owner's immutable arena. Synchronize
the active owner before launching the next. The current-colour
predicate remains unchanged even on previously updated owners, so
the order of owner sweeps has no effect on the next layer. This is a
capacity alternative, not a claim that serialized devices are fast.

The new native probe distinguishes direct read access from native
atomic support on the actual directed pairs. The ordinary capacity
selector prefers an independently admitted atomic placement; only
if that is unavailable does it consider direct-only owner sweeps.
The native execution rechecks the topology and reports the actual
parallel-atomic or serialized-immutable-remote mode. The distributed
sparse push cache is not offered for a direct-only topology, because
its concurrent remote first-discovery and list appends require
system-scope atomics. No access to a non-peer GPU is assumed.
The original CPU arbitrary word order tests also cover every
serialized owner ordering; the new host tests check direct-only
admission, missing reciprocal link refusal and atomic-plan priority.
No physical GPU timing or traffic measurement is available.

## Recovery after a witnessed growing-history memory stop

A successful streaming admission is not evidence that all later BFS
layers fit. For an ordinary local count-only maxmemory request that
has already exhausted the existing memory-recovery portfolio, a
recognized, committed memory stop now permits a separate low-bit
full-arena restart. The selector releases the old resident workspace,
reads live capacity and native capabilities, and establishes the
same independent grade, inverse-closure, reachability and peer
proofs. An actual memory failure of the ordinary portfolio can
justify offering the low-bit fixed arena even when the aggregate
two-bit lower floor alone was not a proof of impossibility.

The old sealed output remains visible. The candidate runs in a
private generation and may replace it only after matching the
common exact layer prefix (and any already known complete reference)
and supplying strictly longer coverage or completion. A native
admission refusal or a shorter attempt leaves the original output
intact; a disagreement is a fatal correctness error with the previous
prefix retained, not mistaken for permission to try another method.
Sequential attempts are included in the capacity recovery receipt,
without transferring prior timings or claiming a speed comparison.
Layer-count-limit, explicit settings, archive contracts and
unverified ordinary errors do not justify this memory recovery.

A finite remaining deadline is conservatively not spent on an
unpriced full restart. The receipt records this deferral rather than
calling the candidate impossible; the unbounded ordinary
maxmemory path can attempt the independently admitted exact arena.
This is not a native checkpoint conversion. Tests exercise the
normal session wiring, private replacement, refusal, finite
deferral, and preservation of the previous result on a mismatch.

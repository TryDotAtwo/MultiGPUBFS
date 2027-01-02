# Lossless sparse frontier cache over the in-place ternary arena

A neutral digit can be marked as next with a single atomic compare and
swap while the old current and previous layers remain present. The
same colour can represent both old previous and new next during push,
provided there is an exact immutable list of old previous vertices.
After all generation completes, clear precisely that list, then swap
the colour meanings. This avoids a fourth dense status. Atomic first
discovery deduplicates all edges, including multiple writes to the
same packed word. Clearing old previous cannot clear a newly discovered
vertex. It is valid for the same undirected recurrence; it does not
extend the claim to arbitrary directed graphs.

Keep previous, current and next IDs in a circular array. Before push,
the first two lists are complete and their sizes are known. Successful
discoveries append unique next IDs in the remaining span. If that span
overflows, **continue committing all discoveries to the ternary arena
and counting them**, then clear the still-available old previous list.
Only the list cache becomes unavailable; no result, vertex or layer
needs replay. A later pure pull layer is exact and can rebuild both
lists from the arena when their actual sizes fit. All list storage is
reused, including wraparound; one allocation rather than compaction
or multiple temporary buffers. Complete small terminal lists can be
read directly rather than scanning the entire resident domain.

## Adaptive capacity and work

The initial optional CUDA implementation admitted a single active
rank; the owner-distributed extension below admits multiple local GPUs.
Ordinary local selection proposes the list only after the exact ternary
capacity fallback has already qualified. Choose 32-bit IDs if the largest physical rank fits,
and 64-bit otherwise. Derive list capacity from actual unused usable
memory after the base arena, existing context guard and reservations,
plus two uint64 counters. Native live free memory can reduce this
proposal. Optional allocation or launch-resource refusal retains the
pure pull path; no graph-sized mutation has occurred at that point.
The exact allocation/peak receipt includes scratch bytes in addition
to the 1.6-bit main arena.

With live current count f, previous count p, domain D and number of
actual nonidentity unique labels k, pure pull must decode D-f-p neutral
destinations; push decodes f source states and encodes k*f candidates.
The intervention is offered only with complete lists and strict
k*f < D-f-p (and nonzero k). This compares actual rank-work counts,
not measured seconds or a hardware-independent speed ordering.
Rebuild only when p+f fits the actual ring and the same inequality
holds. The count comparison omits unknown CAS contention and memory
traffic from any speed claim; future native timing can inform a richer
selector. No graph identifiers or archive histograms are used to
choose execution.

## Evidence

- 1,600 small arbitrary undirected graph/capacity controls, including
  disconnected graphs, loops, ring overflow and later rebuild. Every
  layer agrees with an independent visited-set BFS.
- Complete actual M2(8,2), 20,160 vertices and 29 expansions in the
  reference model: a 2,048-ID cache performs 20 sparse push and nine
  pure pull expansions, with two lossless overflows and two rebuilds.
  Pure pull decodes 544,342 neutral ranks; hybrid pulls decode 149,944
  and the pushes evaluate 13,542 labelled edges. With an 8,192-ID cache
  all 29 layers use push (60,480 labelled edges). These are CPU work
  counts, not GPU throughput.
- Replay of the repository's *already known full* M2(15,4) layer
  histogram, solely as a held result for evaluating the generic
  policy: a synthetic 12-GiB usable single rank has guarded base
  bytes 10,964,428,085 and fits 240,059,223 64-bit IDs plus
  counters. 64 of 109 expansions use push, 45 pull; four overflows
  and four rebuilds. Pure pull neutral decodes 5,830,048,230,906;
  hybrid pull neutral decodes 2,344,626,207,889 (59.78% fewer),
  plus 2,535,041,436 push-labelled edges and their source decodes.
  This is an exact work-count replay assuming the stated scratch
  capacity, not a physical allocation, measured execution, speedup,
  or a forecast of how another graph's layers grow.
- CUDA and native ABI are compiled; no physical device execution.
  The work-count comparison and memory lease are separate from
  kernel throughput, peer communication, extraction cost and runtime
  occupancy measurements. Do not use the modeled count ratio as a
  speed ratio.

## Multiple local GPU owners

The owner-distributed native variant retains the original one-rank
ABI. The physical rank's packed word already chooses its owner.
Keep every previous/current/next list on that same owner, even when
a source on another GPU first discovers the target. A device-scoped
single-owner CAS remains sufficient on one GPU; multiple GPUs use
system-scoped CAS, counter reservation and next-ID stores only after
the existing reciprocal native atomic-link checks. The target's
counter is zeroed and all ranks synchronized before any remote
append. Source list and target tail occupy disjoint ring intervals;
each atomically reserved tail slot has one writer. Then synchronize
all generation, clear the exact old previous lists on their own
owners, and switch colour meanings. Current and next cardinalities
are collected from the physical owner, so after a pull the known
per-owner previous/current sizes suffice to rebuild both lists.

The optional remote metadata uses a versioned native byte-size
capability (56 bytes per device entry in this build). Each rank
with a list allocates its own local metadata array, two counters
and a ring according to its actual spare memory and local domain;
the receipt separately charges all actual bytes. A rank may have
zero scratch capacity. A target's successful CAS still counts and
commits the vertex in its arena, even if there is no room for a list
entry. Any overflow invalidates the complete family of lists only,
and the ordinary exact pull remains valid. Optional resource
refusal shrinks the cache; there is no fabricated perfect balance
or transfer rate. Direct remote loads, atomics and append traffic
are unmeasured.

Independent reference controls: 1,185 heterogeneous random
owner partitions/capacity combinations, including zero-capacity
and empty owners. All exact layers agree with visited BFS, with
overflow and later rebuild. For full actual M2(8,2) and contiguous
20-state word boundaries, illustrative local scratch capacities
[1024,1025], [682,683,684], and [409,410,411,412,413] on 2, 3 and
5 owners yield respectively 20, 19, 19 push expansions out of 29.
The pure-pull neutral rank-decode count 544,342 becomes respectively
149,944, 168,288, 168,288, plus the separately counted push edges.
These are CPU work-count controls, not GPU execution and not an
assumption of uniform owner occupancy in a larger M2. The ordinary
local selector automatically offers only the borrowed scratch from
actual capacities, with the base ternary proof and topology intact.

## Independent destination-owner mode

A cache overflow no longer invalidates other owners' complete lists. At a
layer boundary, form the set S of nonempty physical owner intervals whose
actual previous and current lists fit the allocated ring. For owners in S
without a complete cache, rebuild exactly those two lists from the local
arena, but only if the joint push screen passes. Let D_r be the actual
number of vertex IDs in owner r, p_r and f_r its previous and current
counts, and k the actual number of distinct nonidentity labels. Enable
push on S when

    k * sum_r f_r < sum_{r in S} (D_r - p_r - f_r).

The left side is a **shared** worst-case count of edge generations; it must
not be charged once per destination. This is a rank-work screen, not an
end-to-end time estimate. It does not price contention, peer traffic,
list rebuilding, scan-only sources, or kernel synchronization. The
low-bit capacity backend remains a fallback, not a proven fastest path.

Every current source participates, using its complete current list if
available and otherwise enumerating current-colored trits from its own
packed words. Rank decoding applies only to actual current vertices in
that scan. Remote CAS and target counting/append touch only owners in S;
every source sees one immutable metadata table (a source without local
scratch borrows a peer-accessible copy). After synchronizing every
generation, clear only the witnessed old previous IDs in S. On the
complement use ordinary pull, which reads only the unchanged current
predicate. The target sets are disjoint, hence the resulting next layer
is precisely N(F) minus the previous/current layers. The proof does not
depend on owner sizes or frontier distribution. No additional arena,
ring, metadata allocation, or change in ownership is required; zero
scratch is legal for scan-only source owners. If an actual scan launch
shape is unavailable, fall back to pure pull before modifying the arena.
Direct-only peer topology still uses serialized pull.

Only the overflowing push owner loses its list validity. A pull owner
can recover its lists later using its own actual counts. The new optional native mixed ABI adds a seventh counter for the exact
overlap. In this receipt push_layers and pull_layers count layers with at
least one owner in the corresponding mode and therefore can overlap;
pull_neutral counts only neutral vertices of pull-owned intervals,
push_edges counts all generated labels once per source (including
those discarded by target routing), and rebuilt_lists/overflow_layers
count layers in which at least one owner rebuilt/overflowed. The older ABIs
retain mutually exclusive modes and six counters; Python validates the
new overlap before accepting the receipt.

Independent CPU reference: 3,160 random graph/partition/capacity cases,
including empty owner intervals and zero scratch, matched every exact
BFS layer (628 mixed layers, 495 nonempty scan-only source uses, 397
overflow layers). On the complete M2(8,2) graph with deliberately unequal
ring capacities including a zero-capacity owner, 2/3/5 contiguous word
owners had old all-owner pull-neutral counts 463728/483875/483875,
versus mixed 306623/232460/158106. Mixed generated
13542/34536/40572 push edges (separate work), and used 16/22/23 mixed
layers. These are exact CPU-reference work counts, not GPU timings or
large-M2 layer-distribution measurements. Native CUDA compilation is
separate from physical execution.

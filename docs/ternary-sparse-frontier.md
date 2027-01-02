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

The optional native CUDA path currently admits a single active arena
rank. The existing exact multi-GPU ternary pull remains unchanged,
including its atomic-link restrictions. Ordinary local selection
proposes the list only when the one-rank ternary capacity fallback has
already qualified. Choose 32-bit IDs if the largest physical rank fits,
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

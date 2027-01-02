# Lossless previous-only frontier snapshots

The ternary arena represents the previous and current layers with distinct
colors. A neutral vertex discovered by push receives the previous color.
Old previous membership must stay distinguishable until generation finishes;
without that witness it is impossible to clear old previous and retain the
new layer after the colors coincide.

Instead of storing three streams of vertex IDs, preserve **only** the old
previous membership, as a sorted Elias–Fano set of owner-local IDs. Current
sources without a valid list are enumerated directly from packed current
trits, and next vertices commit directly in the arena. No next list is
written into an owner whose old list storage is reused as this snapshot.

For owner domain D and exact previous count p, encode the ith sorted ID u_i
by its L low bits and a set bit at (u_i >> L) + i. The payload has
ceil(p L / 32) low words and ceil(((D >> L) + p) / 32) high words. Select the
integer L by exact aligned payload minimization over all representable widths.
An empty previous set needs no payload. The prefix table costs eight bytes
per tile boundary and is included in the actual leased ring budget. The
native tile limit derives from actual count, encode and clear occupancy
launches, not a graph-specific constant.

## Parallel order and correctness

Partition the owner's packed arena words into contiguous tiles. Count old
previous trits per tile, form the exact exclusive ordinal prefix o_t, then
encode the IDs in word order using a warp scan within each successive chunk.
Low and high output words can straddle tile boundaries; bitwise atomic OR
writes independent bit positions. The count, prefix, encode and their
consistency checks complete before any arena mutation.

If a tile has local ID interval [a,b), then its high set positions are
contained in

    [(a >> L) + o_t, (b >> L) + o_(t+1)).

For an ID u_i in the tile, a <= u_i < b and
o_t <= i < o_(t+1), which proves the interval claim. Neighboring intervals
share an endpoint but do not overlap, including when adjacent ID bounds
have the same high part or a tile is empty. Thus the clear pass needs no
second global prefix scan: each warp scans only its own high interval,
takes the exclusive count of preceding set bits, adds o_t, and reconstructs
u_i from (high_position - i, low_i). Atomically clearing precisely those
old previous trits after all push generation preserves the next layer.
It also checks reconstructed ID bounds, old color and exact tile cardinality.

The same semantics apply to disjoint mixed push/pull target owners.
Compressed owners use the existing borrowed scratch allocation and receive
no next-list writes; arbitrary source owner partitions and incomplete caches
remain admissible. The old and mixed ring-only ABIs stay available. A fresh
8-counter ABI witnesses compressed layers separately from the exact mixed
layer overlap; the worker negotiates the actual loaded symbol. Pure pull
remains available on scratch/shape refusal, and the direct-only peer mode
does not attempt native remote atomic push.

## Selection and measured evidence

This is an exact capacity option, not a GPU speed measurement. The existing
rank-work screen compares the shared k*f generated labels against the
aggregate neutral destination count. Compressed owners are considered
when complete previous/current rings do not fit. Construction, source
enumeration, atomic writes, communication, synchronization and host
prefix transfer are additional costs; an end-to-end timing comparison
requires real hardware. No distribution is assumed and no histogram is
consulted in live admission.

- Portable C++ controls: 131,796 exhaustive/random/wide ID cases,
  990,655 actual encoded IDs; aligned geometry, wide IDs, tile boundaries,
  exact decoded set and tight budget all checked.
- Independent BFS reference: 1,188 random graph/partition/capacity cases;
  790 compressed push layers and 965 mixed layers, with actual low/high
  bitstreams preserved across arena updates. Every layer matches visited
  BFS, including zero scratch and empty owner intervals.
- Actual archived M2(15,4) exact histogram (54,486,432,000 vertices, 110
  layers), replayed with a **synthetic** 12 GiB single-device inventory
  and independently detected dihedral chart: guarded base 10,964,428,094
  B, existing ring 1,920,473,776 B, plus 16 B counters. Maximum compressed
  snapshot including 100,000 tile-offset limit is 1,846,662,708 B; with
  one tile or a 32-tile limit it fits as well. Old ring-only selection
  has 64 push and 45 pull expansions; with snapshots all 109 expansions
  use push, 45 via compression. Neutral-state pull rank decodes fall
  from 2,344,626,207,889 to zero, but bounded generated labels rise from
  2,535,041,436 to 163,459,295,913. For the compressed layers alone,
  the count, encode and current-source scans each read the arena words
  (45 * 3 * 2,724,321,600 = 367,783,416,000 word reads; 1,471,133,664,000
  bytes), excluding snapshot output, clear, atomic and peer accesses.
  No claim about actual GPU time or physical allocation follows.
- Native CUDA built and linked, optional ABI counter length verified from
  the loaded library and invalid generator reciprocity rejected before
  device access. CPU reference and receipt/dispatch tests are distinct
  from device execution, which has not been measured.

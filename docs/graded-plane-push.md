# Exact sparse push using one old grade-plane snapshot

The one-bit graded BFS proof (parity for inverse-closed odd
permutations, or the cyclic affine grade and short return witness)
implies

    F_(t+1) = N(F_t) minus F_(t+1-m).

Each grade's latest layer is a bit plane of class size C=D/m.
For a push, the old target plane is the only exclusion set.
If this old layer is nonempty, copy that single plane into a separate
immutable bitmap, then zero the target plane. Enumerate current
bits in their distinct immutable source plane, generate all actual
forward-labelled neighbors, reject those found in the old target
bitmap, and atomically set new target bits. First discovery alone
increments the owner's cardinality. The old and new memberships are
never conflated. If old count is zero before a grade's first visit,
the initially clear target remains clear: no snapshot or zeroing is
required.

The previous bitmap adds at most 1/m semantic bits per state (word
padding is separately charged), not a second full visited arena.
All owner word cuts are unchanged. Distinct active devices use
the actual reciprocal native peer atomic capability for system-scope
OR and counter increment; the old copied bitmap is immutable.
A direct-only topology still has the exact pure pull path.
A single owner needs no peer metadata. Zero-length intervals are
excluded from the ownership lookup.

## Independent optional leases

The native marker supplies the actual metadata size (32 bytes per
entry). The core push lease comprises owner metadata for multi-device
runs and, for directed affine charts, actual forward descriptors
(the base pull uses independently verified inverses). Inverse-closed
permutation labels already supply forward actions. Core admission and
old target bitmap admission are independent; each counts only actual
live memory after the base arena and existing reserve. Query actual
occupancy for the compiled push kernel. Partial lease failure releases
the optional allocations while retaining the exact base arena.
No snapshot allocation is necessary for early zero-old expansions.
The optional full snapshot is all-or-none across owners in this ABI;
a refusal is not exclusion of a future smaller or mixed-owner method.

The exact old target count comes from already committed layer sizes.
Push is offered when k*f is strictly less than C minus that old count,
and the core and required snapshot fit. This is a rank-work estimate,
not a GPU time claim. Push enumerates the current bit plane and adds
snapshot copy/zero, atomic, metadata and synchronization costs.
Keep the earlier exact pull on refusal, and in finite cooperative
mode while unbounded generation stages are not priceable.

The optional push ABI retains the actual native clock and mode
receipts; reports independently validate actual core/snapshot bytes,
zero-old versus snapshot push counts, generated labelled edges, pull
neutral candidates, copied old words and source scan words. A final
empty expansion is explicitly marked when the reachable orbit does
not fill the ambient class domain. Per-layer committed modes remain
root=0, pull=1, push=2. Legacy libraries retain pure pull and no
unproved optional allocation.

## Evidence

Independent reference controls constructed actual arbitrary directed
cycles per label over 2–10 grades and varying class size, 2,160
graph/lease cases, with 5,358 zero-old push, 616 snapshot push, and
13,372 pull expansions. All exact layers agree with visited BFS;
source order was shuffled and no independent graph-family constants
are consulted. Complete M2(7,1) gives one zero-old push and either
22 pull expansions with no snapshot, or 20 snapshot push and two
pull expansions with a full extra plane (includes terminal empty
check in the reference).

For actual M2(15,1) (distinct, inverse-closed odd labels), the exact
synthetic inventory plan is 163,526,437,685 B guarded base, with
81,729,648,000 B extra target bitmap. On an illustrative 160 GiB
single-device inventory the core is still admissible (zero extra
descriptor bytes) but the old bitmap is not; on 256 GiB it fits.
A synthetic four-device 64 GiB each direct-peer inventory also fits
the bitmap/core lease, conditional on actual native atomic links.
These are capacity calculations only, not actual GPU allocation or
time, and do not apply the parity proof to the nonbipartite M2 variants.

CUDA and the CLI capability are built; test code checks actual native
entrypoint/invalid proof refusals, lease accounting, old ABI fallback,
physical output and ordinary-session recovery. GPU execution is not
measured here.

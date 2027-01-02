# Actual per-expansion cost receipts and same-run empirical selection

The optional native ternary cost ABI returns a 29-field row for each
committed layer, with an all-zero root. The row belongs to the expansion
that produced that layer, and is checked against the separately returned
committed-layer clock and mode word. No uncommitted partial expansion
is assigned a completed cost row.

The actual host steady-clock phases are preparation/selection, sample
collection, push generation with synchronization, old-previous clearing,
pull with synchronization and count collection, and total expansion.
The existing synchronization boundaries are reused; no extra GPU timing
synchronization is bought. The total includes unclassified launch and
bookkeeping overhead, and the difference between committed timestamps
also covers the remaining inter-phase/commit overhead. Startup and
retirement remain distinct in the outer API wall time.

For each expansion the receipt also includes exact logical arena word
reads during preparation and scan-only current enumeration, complete
generated labelled edges, pull words and neutral rank decodes, old
previous vertices cleared, actual previous/current/following counts,
the snapshot's *occupied encoded representation bytes* (not physical
traffic), and exact 128-bit push/pull/scan owner masks. A two-pass
snapshot counts two arena reads; a one-pass chunk counts one; a list
rebuild counts one. The independently checked owner intervals determine
the exact pull/scan word counts. Aggregate mode/work counters must
match the committed rows. These metrics are not CAS-attempt counts,
actual memory transactions, or network throughput.

## Observational mode comparison

Use naturally executed expansions first instead of buying an unmatched
pilot. The first measured override is deliberately restricted to a
single active owner, a complete resident previous/current ring, no
output sample to extract (current count exceeds the caller's actual
sample capacity), and no preparation/rebuild. Within one traversal the
rank representation, graph, labels, device, arena and ring allocation
are fixed. Mixed-owner and compressed preparation modes are distinct,
not falsely transferable to this model.

For this context record the **full completed expansion time** and two
unweighted shape/work coordinates: push=(generated labelled edges,
old previous count), pull=(neutral candidates, complement of current
membership). The latter is a shape feature, not a proven count of
adjacency probes. Unknown collisions, early exits, contention and
state distribution remain part of the empirical variability.

An optional observational envelope is available only when the proposed
two-coordinate point has actual completed observations on both sides
of every coordinate. Use the minimum of all dominated durations and
the maximum of all dominating durations, and abstain if the local
monotone model is contradicted (largest dominated duration exceeds
smallest dominating duration). No extrapolation, fabricated samples,
probabilities, speed coefficients or hardware-specific thresholds.
This is a conditional empirical forecast, not a theorem that runtime
is monotone in these coordinates. Overlap or missing evidence retains
the documented rank-work heuristic.

A fully bracketed push interval wholly below pull may override the
heuristic: a push retains a complete ring or overflows and invalidates
it, so its future cache state is no worse than a pull that discards
the ring. The converse is allowed only when the ring is already full:
any nonempty next layer would invalidate it even under push, so the
future rebuild obligation is not silently ignored. Otherwise the
unpriced future value of the complete ring prevents a pull override.
No separate calibration experiment or duplicated layer is required.
Native allocation failure for optional observation storage disables
the comparison and retains exact ordinary behavior.

The worker reconstructs the single-owner cache state and prior measured
observations, recalculates any claimed envelope and choice, and rejects
inconsistent evidence. The current mode and phase row, not a predicted
mode, are returned. Older loaded clock and traversal ABIs remain usable
without claiming a phase receipt or measured override.

These are implementations and CPU/reference checks. There are no
physical GPU measurements here. Synthetic times in tests exercise
missing data, overlap, contradiction, strict separation, future cache
cost and receipt refusal; they are never used by production selection.

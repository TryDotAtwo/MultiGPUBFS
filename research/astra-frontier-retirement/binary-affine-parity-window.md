# Exact labelled windows by parity-augmented conjugate metrics

For any fixed subsequence of h shared affine labels, every translation
can be moved through its preceding affine prefix to a conjugate in
the root coordinate. Unlike counting, existence at an exact total
length t only requires the **union** of available conjugate vectors.
Every word of t vectors from that union can be assigned to eligible
gaps and sorted by gap, because the conjugate translations commute.
Conversely every original word gives such a vector word.

To decide exact length t, augment each available vector v to
(v,1) in GF(2)^(r+1). Compute the exact XOR distance to
(residual,t mod 2); existence holds iff the distance is at most t.
Necessity follows from parity and the actual word. Sufficiency follows
by taking a minimum witness and padding it by two copies of any
available translation label, assigned to the same gap. This handles
identities and odd cycles without falsely assuming bipartiteness.

For one common induced shared map, precompute inverse prefix affine
maps and parity metrics on the accumulated union. If a later prefix
has the same inverse affine map, union and shared-step parity, its
shorter representative dominates all exact-length feasibility tests:
there are more translation slots of the same parity. Therefore stop
on the first repeated parity macro state. At every DFS edge use these
profiles for exact suffix existence from the actual compact state.
Equivalent labels share only evaluation; emission preserves all
original IDs, loops, repeats and unique physical target indices.
Optional caching is live-memory bounded; dropping the cache preserves
the exact algorithm.

This is integrated into both permutation and direct matrix charts in
ordinary public nearest/window selection, with the existing
order-bound structural priority and fallback. The independent exact
Fourier total is offered under its own structural admission when
there is no output deadline; the stream remains exact without that
optional count. Every completed length with a count is checked
against actual emission. No time estimates are transferred across
configurations.

80 randomized small affine controls matched every emitted labelled
word (all lengths up to the independently verified nearest+2);
a separate control checked arbitrary initial suffix states, parity
and period compression. 55 related CPU regression tests passed.

Matched public API control with dense hidden binary matrix,
2^30 reachable states: nearest distance 14, extra=1, max_paths=1.
New auto returned the same valid path as the previous matrix-block
route and independently proved exactly 87,178,291,200 = 14! words at
length 14 and zero at 15. Seven suffix profiles suffice. Observed
full time 0.801 s CPU versus 4.730 s with the new matrix chart
proposal disabled; both intentionally INCOMPLETE due to the output
limit, baseline had no exact count. This is one matched CPU control,
not a physical GPU or full enumeration benchmark.

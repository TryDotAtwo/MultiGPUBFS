# Eliminate repeated packed-range validation across cover branches

The packed future scanner already checks each stored key is canonical,
including every digit in [0,q), its bit padding, and the implicit
homogeneous unit. The generic physical cover scan nevertheless reread
the entire digit vector separately for every label-image branch whose
physical bound equalled q. With sparse branches this unnecessary work
can dominate membership, especially when a key is excluded by many
branches. Alternative: deduplicate constraints or reorder label branches
using measured hit rates; those may help but still retain the repeated
range pass. Instead use the exact packed domain contract.

For every canonical key the branch range predicate is automatically
true if its physical bound is 0 (no bound) or at least q. A genuinely
smaller positive bound is checked exactly as before; a bound greater
than UINT32_MAX still returns invalid. Congruence evaluation, short
circuiting, error order and the original physical scanner are unchanged.
Apply only after the actual packed canonical validation, not to arbitrary
vectors or hypothetical codec geometry. Runtime does not select by graph
name, number of branches, rank or GPU model. This removes O(r) redundant
reads per such visited branch; the initial canonical validation remains.

## Actual host checks

720 mixed-bound cases (5 rings, 3 ranks, 6 branch bounds, 8 actual
packed keys) match the previous generic membership, including bounds
smaller than q, no bound, larger bound and invalid bound. Previous C++
proper-divisor, disjunctive, canonical-padding and wide-key tests pass.

An illustrative rank-80 binary control with 80 one-congruence branches
and excluded keys records exactly 6,640 getter calls before and 160
after for the branch phase (41.5x fewer). Complete matched host scans
of 4,096 packed keys include canonical validation once per key, in
ABBA order: 37.9003 and 39.9848 ms before vs 3.40969 and 3.57486 ms after.
These are actual CPU measurements of the shared membership code, not
whole BFS or physical GPU performance. Other graphs with early hits or
more complex constraints will see different effects.

Actual CUDA `segmented_future.cu` rebuilt and shared library linked.
The complete verified CUDA library SHA256 is
`059ea18e72c5771a3c8dc373adafbcbf549ab4991505f4a624ca7bff88ce6c94`.
The packed scan symbol is exported, and the production CLI repeated
all previous synthetic 1/2/3/5 rank graph-plan geometry. GPU execution
and performance remain unverified.

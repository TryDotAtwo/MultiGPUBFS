# Separate synchronization components before min-plus profile closure

The previous deterministic-factor proof could still construct a product
of independent profile families. This is unnecessary: if label supports
split the factors, the global shortest distance is additive across those
components. It also unnecessarily declined all-shared labels even when
several independently controlled synchronized components existed.

## Certificate and execution

For each physical dependency factor, enumerate its exact local reachable
set and original-label transition maps as before. Obtain the active support
of label g by testing its map against identity on *every* reachable local
state. This support test is necessary for mixed final moduli: a written
diagonal identity can reduce a different factor after a prior label.
Root-change witnesses are lower bounds on supports, not the final partition.
Only when every possible non-loop label is already witnessed shared and
the witnessed hypergraph connects every factor can the pure-synchronization
case be declined before acquiring local maps.

Join factors by actual active label supports. In every resulting component,
all labels assigned to another component act as identity on its whole local
support. Thus projecting a global path yields a lower bound equal to the
sum of component distances; concatenating independent component shortest
words attains it. Each component's reachable set, not the product of its
individual factor orbits, is the relevant factor in the global product.
Convolve exact distance histograms. For output, iterate depth decompositions
and the original physical rows with an explicit stack; no recursion-depth
or contiguous-coordinate assumption.

Inside each synchronization component:
- partial synchrony: exact min-plus shared-word profiles with private
  closure, previous distance bounds and all-preimage minima;
- one factor or pure synchronization: exact local joined index-tuple BFS,
  **only** if a disjoint other component still gives product reduction;
- if one connected component has no private label, preserve the normal
  fallback instead of reimplementing its full joined BFS.

Independent profile families of sizes P_i thus cost separate closures
rather than the product of their sizes; the final exact polynomial
convolution determines counts. This is an algebraic separation, not an
assumption of inter-factor statistical independence. No upper bound on
each P_i beyond the earlier finite-search proof is claimed.

The existing matrix-block compiler tries its cheaper verified
formula-only routes first. When these fail, the new proof is attempted
before a hidden-summand/materialized fallback can construct a huge
joined block; its static dependency/identity tests quickly reject the
absence of useful separability. A single per-request memo shares the
acquisition between the block compiler and the ordinary portfolio
candidate. The fallback is unchanged; no cross-request cache of proof
failure, no new GPU assumption, no change to path/lineage API.
The policy receipt now distinguishes local factor counts, actual group
domains, number of shared profiles and locally enumerated group states.

Memory accounting prices local tables against real host availability,
the polynomial output against the certified product-domain integer
width, and the actual remaining proof work with per-phase observations.
The selector does not assert universal speed or buy a GPU probe here.

## Evidence

- 180 existing independent directed-matrix full-oracle controls and new
  exact interleaved-coordinate archive, mixed-modulus actual-support,
  pure-synchrony and mixed pure/profile component controls.
- Four independent groups of eight 5-state factors, each with private
  increments and its own shared reset. Actual ordinary API: exact
  5^32 states, 8 profiles in total (2 each), no joined group states.
  Separate independent DP on two route-length histograms, then
  convolution, agrees with every count. The acquisition is called once.
- Matched whole-API remote CPU observation, one fresh process per arm,
  same 6 independent groups of six 5-state factors, same count/terminal
  sample output contract, same host, no GPU. Parent revision
  d958065012d5b02b927979aa9a5ada974fad0f01:
  analytic_matrix_block_product, 3.814886 s, 143488 KiB process peak.
  New revision:
  analytic_coupled_matrix, 0.433834 s, 32196 KiB peak. All 115 counts
  match exactly; total 14,551,915,228,366,851,806,640,625.
  This is an observed 8.79x full-API CPU ratio and 4.46x RSS ratio on
  one constructed input, not a GPU result or universal scaling claim.
  New certificate uses 180 local states, 12 profiles, six independent
  components, no joined tables. Reproduce with
  tests/test_matrix_coupled_layers.py::_reset_groups([6]*6) and fresh
  open_session(gpus=1).bfs(graph), save_all_states=False.
- Another direct actual API control, groups [10]*4: 5^40 =
  9,094,947,017,729,282,379,150,390,625 states, 129 layers in 0.184 s
  on the remote CPU (single observation before final accounting change).
  Previously attempted ordinary path was cancelled, so no claimed
  full ratio for that example.
- 27 focused structural tests passed; 18 related session/path/selection
  regressions passed and one skipped. Explicit mixed-support assertion
  passed after the additional test-only change.

This is a distinct exponential separator in the shared-profile search;
no need to keep varying the reset construction. Move next to another
graph-class or native memory/transport bottleneck. Physical 1/2/3/5-GPU
acceptance remains unresolved; no additional paid resources were used.

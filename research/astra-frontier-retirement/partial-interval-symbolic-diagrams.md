# Exact interval-valued edges for finite product-map diagrams

A diagram node is a map from local values to exact suffix-set IDs. A full
cylinder is only one case of many adjacent values sharing a suffix. Represent
maximal adjacent equal-child runs as half-open intervals [a,b) with a single
child. For arbitrary local alphabets and arbitrary deterministic maps, this
is lossless. Canonicalize from the actual edges; use full cylinder notation
for the full-domain single run, the interval representation only if its
recorded Python object geometry is smaller than the ordinary sorted sparse
tuple, otherwise retain the exact sparse form.

For two maps, sweep the actual interval endpoints. On each intersection,
apply the same recursive union/difference to the child IDs. Unmatched
intervals preserve the relevant operand; merge adjacent equal results.
For multiple maps, if endpoint event construction/sorting is structurally
cheaper than expanded per-value iteration, sweep the multiset of active
child IDs (multiplicity prevents removing a child still present in another
operand), recursively union the active set. Cardinality is
sum((b-a)*cardinality(child)). Membership uses interval search. Mark/sweep,
compact and remap traverse distinct interval references, not all represented
local values. An arbitrary non-injective image still uses the actual maps,
unions their colliding suffixes and then canonicalizes. Physical traversal
and archive enumeration are unchanged. Work, retained-object accounting,
live storage and exact fallback remain in force.

## Matched operation/control evidence

At the previously published exact source (blob 6bd40cd73be0f4459d09fc05762f1a7478e70b97)
and the interval implementation, construct three overlapping rectangular
sets on four local domains of size 10,000, with supports [0,5000),
[2500,7500), and [5000,10000) in every coordinate. The intervals are only
a benchmark input; the diagram representation is derived from actual
adjacent equal suffix IDs. Both implementations computed exactly:
* A union B: 1,210,937,500,000,000 states.
* A minus B: 585,937,500,000,000 states.
* A union B union C: 1,796,875,000,000,000 states.

Single matched CPU run:
| quantity | previous | interval |
|---|---:|---:|
| preparation accounted work | 110000 | 110012 |
| union/diff/multiunion accounted work | 237515 | 244 |
| edge-object bytes retained over all allocated nodes | 8960960 | 7904 |
| preparation seconds | 0.04570 | 0.02283 |
| set-operation seconds | 0.21328 | 0.000431 |
| total seconds incl. setup | 0.25898 | 0.02326 |

This is a synthetic set-algebra workload, not whole BFS time, measured
RSS, physical GPU throughput or a universal speedup. It reports both
mandatory preparation and the actual set operations. The general finite
map path remains unchanged. 50 random interval/multi-suffix controls
compared union, difference, multiunion, arbitrary non-injective image,
membership, canonical IDs and compacted physical sets to independent
explicit sets. A large direct count/control verifies the above geometry.
13 symbolic regression tests passed, including public archive, noncommuting
matrix, liveness/refusal recovery and arbitrary full BFS. One previous
long explicit oracle test was not rerun in this batch.

Eight related symbolic nearest/window regressions also passed.

# Exact cross-commuting components with arbitrary internal actions (Jan 1 22:57 UTC)

## General mechanism

The previous route isolated individual central labels from an arbitrary
core. The general invariant is a partition of labels into groups
C_1,...,C_k such that every label in different groups commutes. Labels
inside one group need not commute. Build the graph of all unproved
pairwise commutations (a proven conflict or an unknown relation are
both edges). Its connected components certify a sound partition;
there is no inference of commutation from a failure to find a conflict.

A physical factor is exclusive to C_i if all labels with nonidentity
maps on it belong to C_i. Other factors form the shared interface.
Any path word can reorder entire component subwords into a fixed
component order, preserving internal order, endpoint and cost. For
each component explore its shortest root orbit on its actual support,
and retain one shortest representative per distinct physical root
tuple. If u(r)=v(r) for two words of one component, applying any
word w from other components gives u(w(r))=w(u(r))=w(v(r))=v(w(r)).
Thus replacing u by the shortest such representative remains sound
under every external word. Neither inverse nor group action is
assumed; maps may merge states.

A component root BFS parent/label table is also a circuit for
evaluating the shared-interface effect of every representative on
one incoming shared state: evaluate root, then each child's chosen
edge on its parent's already evaluated shared state. This avoids
replaying each whole word separately. Partition representatives by
their exclusive output tuple. For each distinct incoming min-plus
profile, extend by one of the component's exclusive choices and
take exact minima over all compatible representatives and previous
shared states, adding shortest representative lengths. As before,
normalize costs by their common scalar offset; equal normalized
profiles merge with a multiplicity histogram of offsets and physical
backlinks. Exact final counts and unique original-state decoding
follow by induction on the component order. Core labels not
extracted are still traversed exactly on the remaining shared
interface. Singleton components use the existing finite-power
implementation without a BFS parent circuit. Path multiplicity
is not claimed.

## Automatic structural admission

Cross-component evidence comes first from already shared local-map
aliases/disjoint effects. If it does not yet establish a usable
partition, exact full local compositions may be purchased under a
more general concrete lower bound on ordinary joined work.

Any family of physical factors with pairwise disjoint sets of active
labels has a Cartesian reachability lower bound: for each requested
local value, use a word only in that factor's active labels; no other
selected factor is changed. This holds even if those words fail to
commute on unselected factors. Multiply their exact local orbit
cardinalities. Greedy packing in decreasing domain-size order, and
in increasing active-label-count order, gives two *valid* lower
bounds; use the larger. The latter retains the old exclusive-singleton
floor when all private factors are small. Neither packing claims
optimality. A single size-first packing failed the previous
distinct-shared-powers regression by choosing the small universal
shared factor instead of all private factors; the final two orders
preserve both witnessed bounds. Generic closed supersets are not
mistaken for exact root orbits: their selected projected orbit
sizes are evaluated exactly and cached. Compare the resulting
unavoidable joined map-read count with the upper count of reads in
the missing composition checks, always inside actual memory/lease.
This is a work allowance, not a predicted wall-time or a blanket
claim of speedup. Exact comparisons refuse genuinely unproved
cross-component commutation and keep all unresolved labels in a core.

If one noncentral core and useful central labels already suffice,
keep the previous route: its core is explored once, avoiding another
representative circuit. Separate noncentral components when at least
two have exclusive outputs, or when no central-private extraction
is available and a noncentral exclusive component can be separated
from another (possibly shared-only) core. A single conflict component
does not justify re-enumerating a whole joined graph as a structural
proof. This is an implementation choice between valid mechanisms,
not a theorem forbidding other decompositions.

The old all-shared root preflight was generalized: if every
effective nonidentity label demonstrably changes every factor at
root, no proper component can own a factor. Otherwise multiple
root-moving labels per factor do **not** exclude component-exclusive
outputs; permit real local closures within the existing selection
lease. Permutation local closures now also price their forced
unfinished expansions in the live lease, matching matrix closures.
No arbitrary size/device threshold was added.

## Reproducible evidence

Exact previous revision d2b2254c0289b65654a59448bc4f874d435e7657
of the two compiler modules and the central profile module was
retrieved (all file SHA matched). It declined all three controls
below. The new ordinary public CPU API completes the following
distance counts without enumerating the full physical orbit:

| Control | Exact distinct states | Layers | Component root representatives | Root label applications | Interface transitions | Full API |
|---|---:|---:|---:|---:|---:|---:|
| 24 noncommuting permutation components, shared parity | 4,738,381,338,321,616,896 | 73 | 144 | 288 | 282 | .20352 s |
| 24 noncommuting GF(3) matrix components, shared sign | 9,444,732,965,739,290,427,392 | 122 | 384 | 768 | 2224 | .45771 s |
| 12 noncommuting GF(5) components, distinct shared map classes | 137,438,953,472 | 51 | 192 | 384 | 1424 | .06388 s |

The shared interface begins with a one-state core in each control.
The first is a direct product of S3 component choices with shared
parity determined by all component parities, so its independent
histogram is (1+2x+2x^2+x^3)^24. The matrix case independently
enumerates each component's 16 states and uses two-parity circular
min-plus composition of the eight private vector distance tables.
The GF(5) case has genuinely distinct shared multiplier maps, 2 and
4; alias evidence alone connects all labels. Packing on actual
disjoint private supports justifies the finite composition proof;
independent reference uses circular min-plus composition over the
four shared phase values. All layer counts match, also independently
exact full physical layer sets on small scrambled/coupled controls
and actual original-coordinate public archives.

160 varied total-map component constructions (including
noninvertible maps) match independent whole BFS layer sets. A
separate noncentral private component plus shared-only core is
also checked. 44 focused/related tests pass, including prior
commuting, central, noncommuting rejection, duplicate labels, archive
and cancellation controls. CPU results are scope-limited; prior
compiler decline is not a measured total-speed comparison. No
GPU acceptance is claimed. No new rental. The reported exponent
transition field is retained for compatibility and now also covers
general root-word representative transitions; separate component
count/state/application fields distinguish actual work.

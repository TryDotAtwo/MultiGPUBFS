# Exact rectangular preimage search beyond reversible or commuting actions

## General theorem

Let the actual physical action be certified as a product of deterministic
local maps f_g,i on closed local domains D_i. For any Cartesian rectangle
R=product_i S_i, the exact preimage for original label g is

    f_g^-1(R) = product_i f_g,i^-1(S_i).

No injectivity, inverse generator, cross-commutation, synchronized
translation or exclusive factor is assumed. A suffix word induces exactly
one such rectangle of possible starting tuples for its (fixed) target.
Reverse BFS begins at the singleton rectangle of each actual target and
prepends original labels. It need not enumerate their Cartesian preimages.
The root belongs to the first rectangle that certifies a shortest path.

If an earlier rectangle contains a candidate coordinatewise, every prefix
ending in the candidate can use the earlier suffix instead at no greater
length. Monotonicity of inverse images preserves containment under any
further prepend. The earlier receipt is ordered by (suffix depth,
original target index); equality in depth requires the earlier target
index, preserving nearest ties. Every layer is processed in that order.
Exact duplicates are also removed at that priority. Earlier smaller
rectangles are never retrospectively removed merely because a later
larger rectangle exists. The first successful child is exact only
after all current-depth rectangles have been tested for the root.
The output word consists solely of original labels and is independently
replayed by the existing public writer.

The containment index stores, for each factor and local value, a bitset
of retained rectangle IDs containing it. Intersect all the required
value postings. A nonempty intersection certifies an actual older
superset; it is not a volume estimate or a guessed pair. No containment
dominance is used for path-window counts or per-target independent
distance queries.

Related established methods: Kisielewicz et al., *Computing shortest
reset words of synchronizing automata*, DOI
10.1007/s10878-013-9682-0 (inverse search and inclusion); Doyen and
Raskin, *Antichains in automata algorithms*,
https://www.lsv.fr/~doyen/papers/Antichains_Algorithms_Finite_Automata.pdf.
The product-rectangle application is a certified adaptation, not a
claim of inventing antichain algorithms.

## Adaptive admission and resource contract

Keep the already certified separator or cross-commuting reversible
split first. The new candidate is offered only with a genuinely
nonbijective local map, after verifying exact closed local catalogues.
If all labels are nonbijective and every factor is shared, neither
separator finalization nor the reversible split can be acquired:
skip costly pair proofs. Use inverse fibres of the actual local maps.
For a total map compute a preimage or its complement by the exact
count of selected destinations and their incoming sources; do not
assume a fixed density penalty.

Before witnessing a non-singleton Cartesian preimage, permit one
additional pass worth of the actual inverse catalogue entries as
a cold acquisition lease; an atomic candidate may finish to supply
the observation. Without a complete short proof or witnessed
compression, decline rather than enumerate singleton rectangles
indefinitely. Bound accounted local reads and integer-digit posting
operations by the finite Cartesian product's ordinary forward
map-read ceiling, not a measured runtime or probability. Both are
explicit operation-geometry policies and may conservatively defer
a real win; they do not bound all programs or prove unreachability.
Use the same live memory checks, host proof progress and query
deadline. No magic branching cutoff or graph/device identifier.
A refused lease retains the ordinary exact selector fallback.

## Evidence

- Independent full Cartesian BFS on 180 random finite action
  catalogues, two indexed target sets each (360 controls), arbitrary
  noninvertible and noncommuting maps. Independently replayed every
  accepted shortest word; 197 exact containment discards, 262
  controls with observed preimage volume >1. The production
  operation lease admitted 112 and conservatively declined 248;
  every admitted result matched the oracle, and no refusal was
  labelled unreachable. The same solver without the selection
  lease matched all 360 finite controls.
- Physical one-hot matrix blocks with pairwise coprime cycle sizes
  7,11,13,17,19,23,29,31. A globally synchronized rotation alone
  visits exactly their Cartesian product (CRT), 6,685,349,671
  vertices. A second original label is noninvertible and
  noncommuting, mapping each state >=4 to its block's last position,
  otherwise to zero. The target has varying last positions;
  every word of <5 steps either is a short uniform rotation or
  resets before the fourth rotation, so cannot reach it.
  Original shortest witness is four rotations then reset.
  Search used six retained rectangles, 11 transitions, largest
  exact preimage volume 472,665,375, direct CPU 0.04965s,
  ordinary public API 2.3343s (including existing earlier optional
  choices). This is not a measured GPU or universal speedup.
- Original target tie and unreachable mixtures checked explicitly.
  Previous nearest/window and class-commutation regressions pass.
  No GPU rented; physical GPU acceptance is still independent.

Next: use the same posting representation to meet exact forward
states against reverse rectangles, choosing the next complete
frontier by observed work. This can avoid an expensive pure-reverse
antichain while preserving exact distance/tie bounds. Bounded
labeled path counts need different, multiplicity-preserving proof.

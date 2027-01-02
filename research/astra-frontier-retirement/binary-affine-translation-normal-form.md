# Exact nearest words by affine translation normal forms

Consider any certified rooted binary affine action, with root zero and
labels x -> A_g x + b_g. Split the actual labels into translations
(A_g=I) and all other invertible affine actions. For a fixed subsequence
of the latter, let P_j be the affine prefix map ignoring translations,
with linear part L_j. A translation v inserted after that prefix is
equivalent to translating the original coordinate by L_j^{-1} v
before applying the final shared map. This follows by conjugation of
translations by affine maps, and holds for every ordering and every
original label. Translating twice by the same conjugate cancels over
GF(2); thus for nearest distance, the exact remaining optimization is
an ordinary XOR word metric on the union of available conjugated
translation vectors. One shortest witness is recovered by inserting
the selected vectors at their actual prefix occurrences. This quotient
is not used to count labelled windows, for which multiplicities and
repeated translations matter.

A macro state is (inverse prefix affine map, accumulated conjugate
union). The same state reached by a shorter shared word dominates a
longer shared word for all future continuations. Search only these
macro states, with the exact current best distance as the stopping
bound, and use the already implemented XOR relation/weight distance
proof. If this proof declines, the entire optional normal form
declines; it does not assert unreachable or use a heuristic distance.
The initial bound 2^rank-1 follows from the number of states and the
simple shortest path property.

A useful strict structural priority is available when all nontranslation
labels induce the same affine map. Its order divides the cycle-lcm
order of the original label permutation. After a full period the
conjugate union is saturated, and the second period visits every
remaining distinct macro state: at most twice the original order.
Only use that count bound for early normal-form priority if it is
strictly below the already certified physical orbit lower bound.
Multiple distinct shared maps use the same general normal form as an
optional continuation. No hardcoded graph shapes or timings; the
existing other structural routes and exact general fallback remain.

Independent small controls: 120 randomized draws of invertible GF(2)
affine actions with arbitrary nonzero translations and up to three
nontranslation labels; pure translation draws are separately handled
by the ordinary XOR solver. For every mixed draw, brute-force physical
BFS compared nearest target, distance and replayed original word.
Large controls:
- 30-bit displacement chart (2^30 reachable) with six blocks: direct
  proof 4 macro states, 2 metric compilations, d=6, approximately 1.8 ms
  after chart preparation on CPU. Original public selector retained its
  existing commuting separator route (d=6, about 1.21 s full API).
- 8-bit graph: ordinary public solve chose the new plan, 2 macro states,
  d=1, roughly 0.044 s CPU.
- 27-bit (2^27 reachable) chart: ordinary public solve chose the new
  plan, 4 macro states, d=3, approximately 0.82 s CPU including selection.
These are individual observed CPU timings, not a cross-hardware or
GPU performance claim.

# Exact shared-label word counts by conditional segment polynomials

Given an exact finite synchronized product, classify original labels
into private, shared and global identities by actual local maps. Equal
map classes retain their distinct label multiplicities.

Fix an ordered sequence w of s shared map classes. Every effective
original word uniquely determines this sequence and, independently,
the ordered private subsequences in each factor and each of the s+1
gaps. For factor i let P_i(l_0,...,l_s) count its private labelled
words with these gap lengths, conditioned on the actual shared sequence
and ending at the local target. Compute P_i by finite local dynamic
programming over gap prefix, state and length. Exact backward private
distances in the fixed shared-phase graph prune impossible prefixes,
including singular transitions. All original private class
multiplicities multiply the appropriate local recurrence.

Combining two factors' length vectors a,b gives coefficient multiplier
product_j binom(a_j+b_j,b_j). This is the integer divided-power
multivariate polynomial product: it counts the interleavings within
each gap while preserving each local order. Induction over all factors
gives the exact count for that shared schedule. Multiply once by each
shared event's alias multiplicity, then sum over distinct shared
map-class schedules. Global identities are inserted last: an effective
word of length k contributes binom(L,k) I^(L-k) words at length L
where I is the number of original globally identity labels. The
decomposition is bijective and no word is counted twice.

For a feasible fixed schedule let m_i be the previous exact min-plus
private distance to its target and let slack=M-s-sum m_i. Every local
word has length at most m_i+slack, a tight bound near shortest paths.
Each convolution also uses the remaining factors' compulsory
minimum lengths. This changes the geometry from all possible
Cartesian words to the actually feasible local segment vectors.
Memoize identical *actual* local private map catalogues (including
multiplicities), projected shared sequence, target and budget; label
names and graph identifiers are irrelevant.

Enumerate common map-class schedules by prefix, using the already
certified reverse min-plus profiles solely as a feasibility oracle:
min over retained suffix profiles of prefix shared depth + suffix
shared depth + sum_i min_x(p_i(x)+r_i(x)) <= M. The forward and reverse
private closures concatenate at the same local state. Importantly,
profile equality or dominance is never used to coalesce distinct
counted schedules; those only remove unreachable prefixes. The
algorithm can still be expensive for many shared labels/large slack,
so it is an optional proof, not a universal efficiency claim.

## Cost and public contract

The shortest-distance and streaming proofs already exist before count
acquisition. Optional count work is bounded by one full scan of the
actual local map catalogue per relevant length. With an explicit
path/output cap, use the compulsory shortest length rather than the
arbitrarily long requested upper length for this work allowance.
This is a conservative structural offer, not a calibrated time
estimate. Atomic count results are either exact or explicitly
DEFERRED_RESOURCE_OR_WORK; no false zero or partial count. Under an
explicit output deadline defer the optional pre-count rather than
risk the required output. If the streamed artifact actually completes,
its verified histogram is exact at no added cost; an incomplete
prefix is never extrapolated. When a pre-count succeeds, the normal
writer verifies emitted counts for completed lengths and skips proven
empty lengths; output limits remain enforced.

## Reproduction and evidence

- 100 random general finite deterministic map systems, including
  arbitrary noninvertible maps, aliases, identities, multiple
  targets, and varying small bounds, verified against an independent
  full-state labelled-word dynamic program (reachable controls).
- Dense singular residue graphs q=4,6,12 with aliases and loops:
  independent full-word enumeration agrees. A zero proof allowance
  produces a refusal, not a zero count. Deadline and output-cap
  public cases preserve the expected COMPLETE/INCOMPLETE contract.
- On the existing q=7, 24-factor shared reflection orbit (7^24
  vertices), target all hidden coordinates -1. Distance is 25:
  one common reflection and one private step in each factor.
  Shortest words count exactly 24!=620448401733239439360000.
  At length 26, two common reflections permit the same private
  steps between them, giving another 24!; a single reflection
  with an extra private step cannot attain the target. The
  ordinary API with extra=1 and max_paths=1 reports exact
  1240896803466478878720000 words before writing the one valid
  row and reporting INCOMPLETE. Final isolated full API
  observation 1.477 s CPU; 3503 counted work units vs local
  catalogue allowance 109200. Shortest-only count uses one local
  polynomial and 23 exact cache hits; no geometric global word
  enumeration. No GPU claim.
- 34 related tests passed before the local-polynomial memo change;
  final eight count controls passed afterward. An existing
  commuting exact-count quotient still wins its old regression.
  No full-suite or physical-device claim.

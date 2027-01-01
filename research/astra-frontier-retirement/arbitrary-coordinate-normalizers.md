# Arbitrary coordinate normalizers from exact restricted operator relations

Let the physical matrix action be the finite support S of (modulus, A)
pairs, acting on r×c matrices by the existing signed-wrap left product.
A permutation p of row coordinates belongs to the root-compatible
normalizer exactly when

1. the multiset of columns of R[p,:] equals that of root R;
2. the set of pairs (m,A[p,p]) equals S.

The first condition yields a compensating column permutation q.
Within identical root-column classes, matching occurrence order makes
q a consistent section. The duplicate-column kernel fixes all reachable
states. Thus X ↦ X[p,q] fixes R, permutes the complete physical operator
support, and preserves every directed distance even under singular
operators and mixed moduli. These conditions are sufficient but not
necessary for every possible semantic graph symmetry: the method
discovers arbitrary coordinate permutations preserving this explicit
operator representation, not all graph automorphisms.

For an ordered partial mapping (i_1,...,i_k) ↦ (j_1,...,j_k), equality
of restricted root-column multisets and restricted operator multisets
(including modulus) is necessary. At full dimension it is sufficient.
Maintain joint exact colors, with shared palettes comparing source and
candidate. When extending a prefix, each operator adds the new diagonal
and both directions of every new cross-coordinate edge to its previous
color; each root column adds the new row value. Inductively these colors
encode the whole ordered restriction. Reject only unequal multisets.
Operator boundaries, direction, and wraps are not discarded. Per test
the incremental signature has O(k |S| + c) entries, not O(k² |S|).
One-coordinate color classes order injective choices and supply a
factorial upper bound; no discrete-arc refinement or transposition
generating assumption. Worst-case search remains exponential.

If the full group fits the live memory upper bound, enumerate with the
caller lease. An exhausted search certifies completeness. Compare
observed same-depth projection prices against forced remaining siblings
and any compatible continuation. Deferral is not an impossibility
proof. If exhaustive discovery is not admitted but a bounded lease
exists, a returned nonidentity p certifies its complete cyclic
subgroup; never use an unfinished list as a group. A resource/price
interruption can retain such a subgroup if independently admitted.
The choice between full group and cyclic fallback is a conservative
capacity policy, not a universal performance optimum.

For explicit group G, canonical key min_{g∈G} g(X) is exact. Orbit
multiplicity is |G|/|Stab_G(X)|, and action labels in each stabilizer
orbit have successors in the same G-orbit. Retain one exact canonical
representative and expand one label per such orbit. Root distances
and all layer cardinalities follow by quotient BFS. This deduplicates
operator support for distance, not for labeled-word counts. Full
physical archives are available: enumerate group images and yield
each distinct physical state, ending at its proved orbit cardinality.
If the memoized lift cannot fit, compare each image to earlier group
images with constant additional state storage. This may be slower;
record the chosen lift and runtime memory fallback. No partial orbit
is presented as complete.

## Evidence

- 150 independent small random comparisons with complete permutation
  enumeration, including mixed moduli, distinguish exact full operator
  and root matching. (These are finite verification controls.)
- Directed nearest-neighbor binary transvections are a control with no
  normalizing coordinate transpositions. Identity root, 3×3:
  C3 group, 168 physical states, 58 representatives, 168 versus 504
  applications. Exact all full-archive layers, both memoized and
  constant-state lifting.
- 4×4 directed transvections: C4 group discovered in 28 prefix tests;
  20,160 states, 5,068 representatives, 20,160 versus 80,640 direct
  applications. Ordinary public API counts and full archive independently
  compared with every physical layer; count API 0.699 s, archive API
  0.647 s, independent physical CPU oracle 1.533 s. Single ordered
  same-environment measurements, not a claimed native GPU speedup.
- 3×6 rectangular case, duplicate root columns, directed noninvertible
  signed-wrap operators mixed with mod 2 and 3: C3, 158 physical states,
  54 representatives, exact all lifts and layer counts.
- Focused 22-test suite passed, including interruption and subgroup recovery. Existing fallbacks remain. No rental,
  benchmark on physical GPU or claim covering all automorphisms.

Next: unify arbitrary-normalizer discovery for both permutation and
matrix actions; allow compact group representations and measured
choice of explicit maps versus implicit canonization without a fixed
group-size cutoff. The current complete group is correct but its
discovery and canonicalization may cost more than the saved traversal.

## Shared sparse permutation relation

The same partial-refinement and explicit group traversal now accepts
permutation actions: represent the operator relation by $[m(i)=j]$
without constructing any dense matrix. Represent the root by one-hot
symbol membership columns; their permutations are exactly relabelings
preserving the root equality partition. Encode the actual alphabet once,
apply each certified coordinate/symbol permutation, decode physical
labels only at output. The core traversal, resource admission, exact
stabilizer label orbits and both archive lift policies are shared with
matrix actions. Existing matrix API name is retained for compatibility.

100 independent small permutation-group controls against complete
coordinate permutation enumeration passed. A 6-position directed
3-cycle control with repeating root has a six-element compatible group;
the earlier valid analytic backend remains eligible and wins there.
A connected 9-position control (three directed cycle supports with all
cross-support swaps, repeated root labels) has a non-discrete anchored
arc because the untouched third support can still rotate. The ordinary
API chosen route discovered an 18-element compatible group, 112
representatives for 1,680 physical states, 2,836 versus 50,400 action applications, and exact all-layer archive
restoration. This is evidence for the more general search, not a
family-specific admission rule. A focused 23-test suite passed.

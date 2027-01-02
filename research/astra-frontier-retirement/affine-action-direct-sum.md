# Finest independent rooted affine actions over a residue ring

## Scope and theorem

Let R=Z/qZ, and let x0 be a root. Work with actual deviations z=x-x0, so
each original label acts as z -> z+b_g+D_g z. The ring must agree with
the original signed wrapping semantics. Let H be the smallest additive
R-submodule containing all b_g and invariant under all D_g. This is
exactly the additive span of the *reachable* deviations: the latter
contains each b_g and is invariant since D_g z = g(z)-z-b_g for each
reachable z, hence also for its span. Conversely the least invariant
module contains every reachable deviation by induction.

For every label define U_g = <b_g> + D_g H. These modules generate H:
every reachable deviation is a sum of actual label displacements, and
each lies in its U_g. In a direct-sum representation of H in which every
original label acts on exactly one summand (and reads only that
summand), U_g lies in the corresponding summand. Therefore:

* D_g U_h != 0 forces g,h into the same summand.
* Any inclusion-minimal set of subgroups whose sum is not direct also
  forces all members into one summand, by the nonzero relation supported
  on every member. The existing exact subgroup cardinality oracle and
  minimal-conflict merge method apply to arbitrary modules, not merely
  cyclic translation generators.

Merge all cross-action edges, then merge minimal additive conflicts until
the product of subgroup orders equals the order of H. Every merge is
forced in any such additive product, so the resulting partition is the
unique finest partition of the nontrivial original labels in this class.
Every remaining label has its bias in its group, maps that group into
itself, and annihilates every other group under D_g. Conversely these
conditions suffice, so the orbit is the direct product of the actual
rooted local orbits, even for singular and noncommuting local actions.
Distances add: project any word to its factor subsequences for a lower
bound, then concatenate local shortest words for attainment. The exact
layer polynomial is the product of the local polynomials. The local
reachable count may be strictly smaller than the local module order.

This does not bound nonlinear charts, synchronized actions or
indivisible global graphs. A failed proposal is not a rejection of exact
BFS. All original labels (including aliases and root-fixing operations)
are retained; a label with U_g=0 is an identity on H.

## Implementation and selection

The compiler uses the least ideal box and exact invariant module block
closure already used for rooted flat keys. Physical disjointness only
reduces module construction; it does not constrain the semantic split.
Use exact Smith-style modular reduction for subgroup orders, charts and
solves; test decoder injection, original local biases and every actual
ideal-generator intertwining. Cross-action tests use bases of all
individual displacement modules, and hence also certify every resulting
sum. Local BFS uses mathematically exact modular arithmetic; only the
reachable local states are visited, never the Cartesian product. The
compiler charges live host memory and measured proof progress. Counts
and archive mode skip target inverse, parents and incoming tables, and
release the local visited dictionary after full local layer construction.
Path mode uses an exact rectangular modular solve for the sum, verifies
the original target reconstruction, and tests local reachability. The
full window uses directed local reverse distances and original label IDs.

The physical formula and existing field/column-coordinate proof precede
this route. This preserves the efficient dependent-column path and avoids
an unnecessary flattened module reduction. The optional new route is
considered before materialized physical blocks when it can strictly
refine the number of groups; absence of such refinement is a portfolio
deferral, not a proof that another representation cannot be better.
Even one physical coordinate can split over a composite ring, unlike a
one-dimensional vector space over a field. The general exact fallback
remains available. No graph names, dimensions, hardware model IDs,
synthetic timing or arbitrary probability enter the correctness or
selection predicate.

## Reproducible controls

- Dense invertible conjugation, q=3,4,6,12: reset and reflection actions
  on four independent coordinates, 81 reachable states; all physical
  layers, shortest original-label words, all q^4 candidate targets,
  unreachable targets, aliases and identity labels checked against an
  independent original-state traversal. Every factor has q hull elements
  and exactly three reachable states.
- Noncommuting interacting actions: two coordinate pairs forced
  together, exact layers of 6^4 states, a bridging action correctly
  makes the whole additive split indecomposable. Separately, a
  non-pairwise translation relation forces a coupled group alongside a
  singular nonunit reset and a nonunit independent translation.
- Two labels on one physical residue coordinate modulo 12 have U_0=4R,
  U_1=3R, with hull orders 3 and 4 but both local reachable counts 2.
  Ordinary API yields [1,2,1], with all 12 candidate targets checked.
- Ordinary API archive, nearest and complete length-1..3 windows on a
  dense singular graph match independent layer and word enumeration,
  including aliases and loops. The count-only route keeps no path maps.
- Dense 36-coordinate composite-ring control, q=12, 72 labels: all 73
  exact layer counts of 3^36=150094635296999121 reachable states
  (hull 12^36=708801874985091845381344307009569161216). Complete CPU
  ordinary-API elapsed 2.0967 s in the final focused run, while another
  test suite was active; an earlier isolated development run measured
  1.2255 s. No claim of transferable throughput. The independent
  reference is the coefficient vector of (1+t+t^2)^36.
- Final focused controls 9 passed; wider related structural/geometry/
  additive/cyclic/phase suite 43 passed before the final count-only
  dictionary release, which the focused controls rechecked. Two direct
  coupled-matrix profile tests fail in the unchanged parent implementation
  (matching source and test blob identities); their expectation is
  distinct from this route. Existing dependent-column test passed after
  preserving original field certificate precedence. Path-search suite
  skipped at collection due missing torch; the new public path controls
  ran with pyarrow. No full-suite or GPU execution claim.

No physical GPU command, rental, user-computer access or external
performance transfer. This is an analytical/CPU route, not a universal
GPU throughput increase.

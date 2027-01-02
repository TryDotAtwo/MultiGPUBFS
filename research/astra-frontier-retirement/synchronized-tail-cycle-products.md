# Exact synchronized single-map products and sparse histogram differences

A finite deterministic map started at a root has a tail of length
`mu_i` followed by a cycle of length `lambda_i` on every independently
certified local factor. If a support component has exactly one distinct
effective label map (duplicates and identities cannot affect the
distance-only contract), the joint rooted orbit has exactly
`max_i mu_i + lcm_i lambda_i` states. Before the maximum local tail no
global state can repeat; afterward a repeat requires a multiple of every
local period. Every BFS layer has one state. Decode at depth d by
independently indexing the local tail or modular cycle. The normal local
BFS indexing is checked directly, with a local walk for other numbering.
No global joined state is materialized; the required complete layer
vector is still charged to live host storage. The exact count can be
retained independently before that allocation.

For multiple disjoint support components, exact layer histograms multiply
as ordinary generating functions. Reuse the existing constant-vector
sliding sum. More generally multiply A by the sparse first difference
`(1-z)B` then recover coefficients by prefix sums. Choose the sparse side
only if its counted jump terms plus the extra scans and integration
have less coefficient work than the dense product. This is a structural
work count, not a transferred hardware time or an invented speed prior.
No intermediate coefficient magnitude exceeds the product of total
nonnegative masses. The exact dense path remains available.

Before local enumeration compare independent blocks' root and complete
physical labeled programs in block-relative coordinates, including
frozen inputs, modulus and signed-word arithmetic. If all agree, by
induction every reachable block has equal coordinates and there is
only one effective rooted factor. Defer the redundant product proof to
the ordinary exact portfolio. Do not decline dense shared labels with
nonidentical programs: existing cross-orbit and symbolic routes remain
admissible. This resolves the earlier policy test without restoring an
incorrect blanket restriction on fully shared graphs.

Controls: 25 arbitrary local numbering/tail/period products checked
against independent joint traversal, 30 dense and piecewise-constant
polynomial controls checked against direct convolution, and both earlier
pure-synchronized policy cases with the exact layer/state oracle
unchanged. Enumeration reports now honestly show zero joined rows for
the symbolic single-map route. Two disjoint synchronized components
with local cycle lengths 3,5,7,11,13 each yield 225,450,225 reachable
states and all 30,029 layers. Only 78 local state visits and no joined
state enumeration; direct proof 0.126 s CPU, ordinary public API
0.782 s CPU (selected existing matrix-row-coordinate route), all layers
equal. The old dense final histogram product has 225,450,225 coefficient
pairs; the constant-vector route needs only 30,029 output steps (not
a measured end-to-end speed ratio). One single component additionally
checked every one of its 15,015 physical states against original label
replay. Final focused/regression suite 35 passed. No physical GPU run.

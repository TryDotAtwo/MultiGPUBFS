# Exact invariant decompositions for shared affine action profiles

## General result

For a checked rooted uniform residue action z -> z+b_g+D_g z, let H
be the least invariant additive module of reachable deviations. A
splitting H=H_1⊕...⊕H_k with D_g H_i⊆H_i for every g,i gives exact
synchronized local affine maps: decompose each b_g into its unique
summand contributions and project the linear map. An original label
may advance several factors at once. Thus the reachable states are the
orbit of the *synchronized* product, not necessarily the Cartesian
product of local reachable sets. Distances use exact shared-label
profiles (or the existing commuting/joined local closure), never
blind addition of local distances. Decode by summing physical
contributions and adding the original root.

Two general complementary discovery mechanisms:

1. For each actual root bias b_g, form the least D-invariant cyclic
   submodule H_g=<D_{i_1}...D_{i_m}b_g>. Their sum equals H.
   Any invariant direct product in which every root bias is local
   must contain each H_g in one summand. The same minimal
   additive-dependency merge theorem therefore yields the finest
   partition within this bias-local class. Shared linear operators
   need not be local. Exact image membership skips contained seeds;
   closure cardinality increases strictly until stable. If a seed
   already generates H, this proposal cannot split.

2. For any endomorphism T of a finite module M, the descending images
   stabilize at I=im T^k. T^k is invertible on I. For every original
   generator h, solve T^(2k) h'=T^k h using the modular image oracle,
   taking h' in M; P h=T^k h' is unique, lies in I, and h-P h lies in
   ker T^k. The resulting image and kernel span M and have product
   of orders |M|. This is the Fitting direct sum, no group order,
   eigenvalue field, period enumeration or factorization assumption.
   Test both summands for D_g-invariance for every original label.
   If it fails, this proposed split is declined. The same projection
   decomposes the actual root biases, verified by membership and
   reconstruction. Candidate T includes actual linear maps, their
   differences from identity and nonunit scalar evidence. A scalar
   may separate coprime torsion without a full factorization of q.
   This proposal is not an exhaustive classification of invariant
   splittings.

Refinement that converts an existing private label into a shared one
is deferred to retain the known cheaper private closure. This is
a portfolio decision, not a theorem of impossibility; the unrestricted
BFS fallback remains. The two discovery mechanisms complement one
another: uniform scalar maps may provide no nontrivial Fitting split
even when the invariant bias modules are independent, and a bias
spanning several components may prevent a bias-local split while
Fitting succeeds.

## Admission and implementation

Reuse the verified rooted hull/ideal and nonunit column charts.
Exact local residue charts verify all biases, injection and every
ideal-generator intertwining. Materialize only the local projected
orbit and transition maps, no Cartesian product. Reuse the existing
general shared-profile solver through a common projected-factor
entry point, including exact aliases, noninvertible transitions,
private and shared labels and profile cost accounting. The output
retains original physical state and layer indices. This new route
currently handles traversal/counts/archives, not path-window solving.

Physical proof is preferred where already adequate. However, if
a label is actually observed to change two disjoint physical
dependency blocks at the root, try hidden invariant coordinates
before the expensive joined physical profile. Early admission
requires at least one such witnessed label now acts on only one
invariant factor, so a useful private closure is certified before
local map materialization. The new result also requires a genuinely
shared label (pure independent products have their existing route).
The unrestricted late proposal remains in the exact portfolio, and
successful acquisitions are reused. Closure and profile storage
and remaining-work checks use actual live resources. No hardware
or graph names, synthetic timing thresholds or invented probability.

## Evidence

* 125 deterministic randomized two-dimensional matrix endomorphisms
  over residues 4,6,8,9,12: compare stable images and kernels with
  full independent finite enumeration. Noninvariant proposed split
  correctly refused. On dense hidden shared actions over q=3,4,5,6,8,12
  all physical layers and exact counts match original BFS; shared
  reset and reflection are not necessarily bijective.
* Dense hidden axes under one global reflection and individual
  translations: neither independent-private nor original physical
  mixed-label routes provide this decomposition. The invariant
  bias-module method finds the actual private axes even when
  no actual operator gives a proper Fitting split. All 2401
  physical rows on the small control match independent BFS.
* Large 24-dimensional q=7 control through ordinary public API:
  7^24=191581231380566414401 reachable states, 74 exact layers,
  twenty-four local 7-state orbits, two shared profiles; 1.76695 s
  CPU wall time in the final focused run. Independent reference
  for x is min(sum x_i, 1+sum min(x_i,q-x_i)), evaluated by a
  bivariate histogram convolution. Before the early priority,
  a 15-second API lease on the same graph was spent in the older
  physical synchronized symbolic proof, then stopped; trace
  identified symbolic_joined_layers. This is a bounded observation,
  not an exact old/new speed ratio. No physical GPU.
* Public complete archive for the noninvertible q=6 control
  matches original physical layers. Final focused tests 11 passed.
  Wider related affine, column, translation, geometry, physical
  coupled and phase controls 60 passed with two previously failing
  physical coupled profile expectation tests deselected. Those
  were already diagnosed against the parent before this change.
  No full-suite claim.

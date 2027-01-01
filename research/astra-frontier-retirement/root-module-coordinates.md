# Exact root-supported row module (2027-01-01)

## Choice and scope

Prior work provides affine packed candidates over prime fields, composite
free-span/box candidates with rank/program limits, and reductions of dependent
matrix columns. A nonfree invariant row module is different: its active
coordinates may be torsion ideals and may still permit ordinary matrix keys.
This extends exact physical key compression beyond unit pivots, scalar rank
width and triangular group actions, without introducing a new GPU ABI.

The route is a capacity-oriented alternative in automatic maxmemory. Compare
with the existing chosen physical graph: require strictly fewer state elements
and no increase in dense dot-product term count per label. This is an operation
and storage comparison, not a device-time estimate. Balanced, explicit settings
and the normal fallback remain unchanged. If the exact existing orbit proof
wins, do not repeat this search. Preparation, reconstruction and archive
publication still cost time; no unconditional acceleration is claimed.

## Proof

Let R = Z/qZ, q the common physical modulus, or 2^64 in the wrapping-word
case. For a non-power-of-two modulus require the original signed dot product
not to wrap on any canonical input. The root must be canonical in the physical
domain. Let X0 have n rows and c columns. Define W0 = im X0 and
W_(k+1) = W_k + sum_g A_g W_k. This increasing chain stops after at most
log2(q^n) strict growth steps; each strict inclusion multiplies cardinality
by an integer >=2. At equality the resulting module contains every physical
column of every reachable state, and is the smallest invariant module
containing X0. Noninvertible maps, duplicate generators and directed paths
are included. The implementation streams rank-bounded modular image bases.

Invertible row operations diagonalize a module generator matrix. Write its
image as D times the product of ideals d_j R,  d_j | q, d_j < q, with zero
axes omitted. Let P be the corresponding projection, PD=I. The independently
checked certificate requires the root to equal DPX0, P X0 in the ideal box,
and for every *original labeled* operator A and active basis index j:

- (P A D)_ij d_j belongs to d_i R for every i;
- D P A D_j d_j = A D_j d_j over R.

By linearity these identities imply decode(encode(X))=X on the module and
A D Z = D (P A D) Z on the entire admitted ideal box. Every word therefore
has the same image, the same equality relations, and identical distance to
the root. Preserve the generator list in its original order and multiplicity.
One native left matrix action with r rows and c columns is sufficient.
Its coefficients use centered signed representatives; for odd/non-power
moduli we check signed extrema on the actual d_j R box, not a fabricated
arithmetic model. Positive moduli and wrapped signed 64-bit words retain
their own physical decoding.

The box has product_j(q/d_j)^c points. This is an upper bound, not an
assertion of a full orbit; e.g. a swap of two order-three torsion coordinates
reaches two points in a nine-point box. Large bounds are recorded factored
in the divisors/column count, with a null numeric bound above the u64 ABI.
Archives carry the projection, reconstruction, divisors and graph binding,
and the reader verifies the submitted witness afresh rather than rerunning
the search. Terminal, retained-prefix and complete archive publication use
the original physical coordinates.

## Evidence and limits

- 200 independent constructed graph instances across prime 3, composite
  6 and 12, and exact signed-word arithmetic: 25 arbitrary invertible changes
  of basis per case, one/two columns, noninvertible/duplicate labels. Every
  reached state, every labeled transition, layer and serialized certificate
  compared through the independent physical CPU oracle. This is structured
  synthetic evidence, not arbitrary-graph coverage.
- A 65-row word-ring control (above the existing 64-element residue span
  interface) lowered to two rows: all 16 states and all eight layer sets
  matched. Raw signed-word row payload 520 -> 16 bytes. In a single CPU control with the full decoding included, preparation 0.05466 s,
  compact oracle 0.000263 s and decoding 0.00242 s (0.05733 s total),
  vs original oracle 0.11528 s, during concurrent compilation. This is neither
  a clean timing distribution nor a GPU/VRAM claim.
- Full archive replay, wrong reconstruction rejection, noncanonical root,
  incompatible modulus, arithmetic overflow, deadline and full-module fallback.
- 83 related Python tests passed; one separate permutation archive test
  deselected after independently reproducing the same existing failure on
  exact parent 36b772ae (the direct analytic archive lacks a nested storage
  locator; unrelated to this matrix route).
- Full CUDA build of the prior future-history code reached 30/40; the
  compiler process for generic_sorted_native.cu was killed at parallelism
  two, not a compiler diagnostic. Serial retry is underway. No physical GPU
  execution or 1/2/3/5-GPU acceptance has occurred.

Next consequential opportunities: joint row/column compression (not selecting
only one), packing torsion digits instead of retaining raw residue slots, and
proof-driven physical cost admission. Exact mixed-modulus physical row charts
require a separate closure proof; a common modular overapproximation is not
an exact graph coordinate. Do not conflate either with history retirement.

## Joint row/column chart

Instead of fitting the row module on the full physical root, first use the
existing column candidate (Y=X[:,J]). Certify an affine reconstruction
(X=YC+K): the selected columns of C must be identity, K must vanish at
these columns, every label must fix K, and the root must reconstruct exactly.
Then independently derive the row module on Y. This handles fixed columns and
fixed residuals outside the moving submodule, not only copied/dependent columns.
The two decoders compose and the original graph's distances and label counts
remain unchanged. Store both explicit certificates; neither selection search
runs during archive reopening.

Four arbitrary-basis controls (field, composite moduli, signed words) reduced
45 physical elements to two, beyond either individual chart. An affine-offset
sixteen-element control also reduced to two and verified every original archive
layer, including rejection of a corrupt offset. 89 related tests passed (the
same pre-existing permutation archive test was excluded). For the CUDA
diagnostic, serial Release compilation was also killed in the unchanged
generic sorted translation unit. The existing CMake option
MGBFS_SORTED_FAST_COMPILE=max compiled that unit successfully; remaining
translation units and link are underway. This option changes optimization
and is not acceptable as a Release-performance benchmark.

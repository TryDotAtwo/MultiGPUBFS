# Rooted binary matrix normal forms and certified affine periods

For any binary matrix action (all generators modulo 2, canonical
binary root), flatten the actual root-relative displacement. The left
matrix action acts independently on physical columns; packed row
blocks compute its exact GF(2) action without building the flattened
ambient matrix. Starting from the actual root biases, triangular
elimination closes their span under every original label. This gives
the least rooted invariant displacement subspace. Independently check
the bias and image of every basis vector. A label that cannot fix the
initial bias span cannot be a translation on the full hull. If all
labels fix it, the ordinary existing pure XOR route applies. For the
mixed normal form only the restricted nontranslation actions must
be bijective; unused ambient directions may be singular. Targets
encode exactly or are outside this invariant image.

The translation-normal-form nearest solver now receives such charts
directly, not only charts acquired from permutations. The early
structural priority also works without a position-permutation order.
For a single induced nontranslation affine action, augment its
homogeneous coordinate and obtain an annihilating polynomial: lcm of
the exact Krylov cyclic minimal polynomials of its basis vectors.
This polynomial is independently checked on the basis. Its square-free
radical gives the distinct irreducible degrees d by Frobenius gcd
decomposition; the odd order divides lcm(2^d-1). The power of two is
the smallest repeated squaring of the radical that is divisible by
the annihilator. Verify x^period = 1 modulo that polynomial. This is
a certified **multiple** of the order, not necessarily the exact order.
Twice that multiple bounds all normal-form macro states when the
shared induced map is unique. Its strict comparison to the proven
physical reachable lower bound is a structural priority criterion,
not a universal time prediction.

The public selector offers this proof after the existing pure
translation routes, before potentially much larger matrix-block/radix
catalogues. The general mixed-map proof remains an optional late route
if there is no such priority. No graph names, dimensions, equipment
models, or calibrated thresholds determine admission.

Independent controls: 210 random invertible binary maps of dimensions
2–8 compared their enumerated exact order to the certified multiple,
plus singular and degree-37 companion cases; 80 randomized affine
graphs with dense similarity transforms, multiple physical columns,
and singular unused ambient directions matched every physical BFS
transition and exact returned nearest word. Additional tests cover
restricted versus ambient invertibility, out-of-hull targets and a
Jordan block requiring the 2-power order factor.

On a dense hidden 64-physical-element matrix control with 30 rooted
binary degrees of freedom, the exact reachable count is 2^30.
A single shared map has certified order multiple 3. The new proof
explores four macro states and computes the same d_min=14.
The previous public auto selected matrix-block product and took
4.966 s CPU; the new public auto selected normal form in 0.593 s CPU
(about 8.38x for this one matched control). Chart acquisition, order
proof and normal-form direct query took about 0.055 s. These are
single observed CPU timings including the public route, not a GPU
claim or a universal speed ratio. 37 related regression tests passed,
with additional final targeted tests.

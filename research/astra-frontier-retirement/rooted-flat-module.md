# Sparse block modules of flattened rooted affine coordinates

Let the verified sparse displacement program be
(z\mapsto z+b_g+E_gz) over (R=\mathbb Z/q\mathbb Z).
The least (R)-submodule containing all (b_g) and closed under
every (E_g) is precisely the additive span of the actual rooted
orbit: every state belongs to the invariant module by induction,
and for an orbit state x,
(E_gx=F_g(x)-x-b_g) belongs to the additive span of orbit
states. This is an exact *module* envelope, not in general the
reachable orbit itself. It applies also to nonbijective labels.

First construct the least coordinate ideal product
(B=\prod_i d_iR). On this product, remove dependencies with
(a_{ij}d_j=0\pmod q). Join source and destination of every
remaining dependency, and join the nonzero support of each
individual bias vector. Every effective delta is block diagonal
and every bias is supported in just one resulting block. Thus
the least invariant module splits as the direct sum of its
independent block modules. This is not a claim that the directed
BFS graph is a Cartesian product or that its metric separates.

Within a block, batch all bias columns, compute their exact
modular image, and merge sparse E-images only when they leave the
current span. Every strict enlargement increases finite cardinality
by at least a factor two. If the current span fills the coordinate
ideal, the block needs no transform. A singleton or a full axis
span is recognized without diagonal reduction. Otherwise the
unimodular left reduction U and inverse W give product coordinates
with exact invariant divisors (modulo q). A compound block can
describe arbitrary linear correlations, not just equality or one
fixed proportionality. In particular, flattened coordinates
permit joint row/column correlations that a common row or column
chart cannot encode.

The discovery algorithm is not trusted for archive replay. From
submitted sparse physical projection P, decoder D and divisors,
independently verify P D=I on the admitted product. For each
original label A verify A D=D B on its ideal generators,
(D u=A x_0-x_0), (B=P A D), (u=P(A x_0-x_0)),
and ideal closure. Native matrix arithmetic is checked for
preservation of the physical signed-wrap/modulo semantics. A fixed
anchor implements the affine bias in the existing matrix ABI.
Consequently decoding is injective, commutes with every original
label, and preserves all paths, shortest distances and multiplicities.
No quotient by translations is used. Exact orbit size, when
available, is certified separately by the previously checked
positive-word translation analyzer on the derived program.
The archive rechecks that proof mode and rejects forged counts.

The ordinary count-only maxmemory portfolio shares one checked
rooted source program with the primary CRT route; the new chart
is merely offered to the actual native capacity comparator.
Already admitted baseline plans remain alternatives. Archives
and host-only callers retain the existing width/term contract.
No graph or device names select the path and the entire original
label sequence is preserved.

## Controls and costs

* 82 certified of 84 varied small linked affine controls (including
  composite moduli), with all complete physical and decoded native
  layers and every label agreeing. Cross-column controls over
  q=5,6,8,12; independent axes with no useful correlations decline.
  Ordinary archive replay and tampering checks pass; 619 affected
  Python tests including full execution selection pass.
* q=12, 16 independent row lines with two distinct column
  directions: 36 physical entries ->17 native entries (one fixed
  anchor). Exact orbit (12^{16}) proved separately. Best old
  admitted packed key 14 bytes ->8 bytes new: real CUDA-linked
  host planner using synthetic 2 GiB/rank inventory gives capacities
  33,554,432 ->34,081,808 /34,081,806 /35,490,255 /36,239,009
  for 1/2/3/5 ranks. Relative gain 1.6--8.0%, not a 1.75x
  capacity claim. Comparison uses all admitted baseline plans.
  For q=7 the existing dense affine proof already produced 6-byte
  keys; new chart was also 6 bytes and gained only 33 places.
* Wider q=12 controls, count32 and64: exact coordinate proof
  acquired, but full native comparison **UNVERIFIED** on this
  host due to unavailable baseline host memory admission (at 32,
  dense-row rooted ideal returns
  AFFINE_PACKED_PROGRAM_HOST_MEMORY_UNVERIFIED). No capacity
  claim there and the baseline is retained.
* Matched CPU ABBA, isolated module stage after the shared sparse
  program, q=12 count64: monolithic 0.28954/0.28971 s vs block
  0.03585/0.03181 s, same exact cardinality and rank. Source
  acquisition separately 0.55521 s. At count32, monolithic
  0.04910/0.03836 vs block 0.02003/0.02180 s; at count16 the
  block and monolithic times overlap. The block route reduces
  algebraic workspace but no universal speed guarantee follows.
  This is not full BFS timing or GPU throughput.

Reproduction: tests/rooted_flat_block_cost.py and
tests/rooted_flat_native_plan.py. CUDA and Rust binaries unchanged.
No physical GPU run.

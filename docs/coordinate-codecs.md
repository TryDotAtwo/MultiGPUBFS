# Exact coordinate codecs

A codec changes the representation of one graph vertex. It must not merge
vertices, change distances, or discard the original generator labels. Codec,
generation, owner map, storage and output are separate decisions in a traversal
recipe. A smaller rank domain does not by itself prove a faster BFS.

## Certificates and forecasts

`permutation_coordinates.py` certifies product, cyclic-phase and prime-phase
translation coordinates. `affine_coordinates.py` compiles certified actions
`T_g(x) = L_g x + t_g` over a prime field. Its graph adapters establish that
these actions agree with the original physical graph semantics.

The affine compiler starts at the physical origin, closes the span of seed
displacements under **every** generator's linear action, and only then
publishes a coordinate system. A generator fixing the start can still change
later layers and must participate in closure. Budget or deadline exhaustion
must not publish an incomplete span.

In the public certificate, `basis` contains RREF basis vectors as rows;
`pivot_columns` gives the coefficient projection. Decoding reconstructs the
ambient state from the origin and a linear combination of these rows. The
reduced transition reads the original coefficient vector to compute
`M_g z + c_g`; it is not an in-place sequence of coordinate updates.
Reconstruction, projection and each reduced action are checked algebraically.

`domain = p**r` is the capacity of this closed affine hull. It is not generally
the number of reachable vertices. For example, rotating three binary
coordinates can reach three vertices in a four-slot hull. A full-orbit claim
needs its own certificate; spanning translations provide one. A sampled BFS
prefix or a successful pilot is not such a certificate.

Scalar ranks use checked arithmetic. Digit-wise addition modulo `p` does not
carry between digits and is not integer addition modulo `p**r`. Coordinate
tuples can remain exact beyond a scalar ID's range; that does not make an
unsupported native scalar ABI executable.

## Independent factors inside an affine hull

For a matrix action the automatic planner first looks for independent
physical blocks. If one block is too large or the coordinates conceal the
product, `affine_product.py` tries a bounded change of basis. It takes
independent columns from the shifts and the images of `M_g - I`. In the new
coordinates it groups all variables read or changed by a single label.
Every label must act inside one group and fix the other groups.

Projecting a word to the groups gives a lower bound on its length. Joining
the shortest local words realizes that bound. This proves that distances
add and layer counts convolve, even for directed factors. The domain in
the `analytic_matrix_block_product` report counts the reachable product.
This path may avoid GPU traversal entirely. Use API time for its cost.

The archive restores every row in the original matrix coordinates.
For enumerated factors the writer can reuse the physical contributions
of local rows within a bounded table. Each int64 coordinate is reduced
separately after every addition. Other products use the same physical
decoder that supplies terminal samples. Both paths share the layer
commit and disk limit. Original labels remain distinct for path queries.

See the [verified full archive](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/93cf5558e888b2a58c9c14f6476b2d773ff391d4/docs/acceptance/2026-12-17-projected-archive-3060)
and [larger count-only example](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/a5d6e245383da4933f47cae46d29a43c66edf718/docs/acceptance/2026-12-17-packed-product-3060).

For permutation actions with a common prime phase period, the same
factorization can apply to the **complete** transition tables on phases.
Each generator must agree with its affine action at every local phase.
For example, a reflection fixing the start can still affect later layers.
`analytic_affine_phase_product` reconstructs repeated words and fixed
symbols using the phase tables before saving original states.
The [rotation and reflection example](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/f17f1666e566f50218daf73e9668905a8e164ad9/docs/acceptance/2026-12-17-affine-phase-product-3060)
compares this solver with the previous public automatic choice.

## Physical semantics

For counts and archives, `analytic_affine_hamming` can also certify
distances in the presence of conditional moves. It needs a basis for
which all single-coordinate translations by nonzero field elements exist.
Every other generator's shift and every column of its linear part minus
identity must lie on one of these same lines, using a single line for
that generator. Then each step changes at most one digit, and the
unconditional translations achieve the number of nonzero digits.
The conditional labels remain necessary for word enumeration. Path
queries retain the original actions and use their own admission.

External states must round-trip through the physical adapter and lie in the
certified hull. Unused hull slots need not decode to valid physical states.
Only actually reached states may be exported as graph vertices.

Matrix adapters follow the graph's left multiplication and signed-integer
wrapping contract before reduction. Prime-field reasoning for odd moduli
requires proving that the physical multiplication cannot overflow. Composite
moduli, incompatible local actions and exhausted compilation budgets exclude
this field codec from selection. Binary parity is a separate supported case.

Column factorization and constant-position masks can reduce ambient algebra
and physical reconstruction work. They do not further reduce the dimension
of an already minimal affine hull. Their native storage or packet savings
require a compatible physical codec, not merely a smaller host model.

The native `matrix-structural` adapter recompiles those proofs
from the original `GX` graph: dependent columns, bounded common unitriangular
change of basis, right normalization and the closed variable-position mask.
It lowers exact sparse maps `x = E X`, `X = h + D x` into adapter3 of the
affine descriptor. Native proves `E D = I`, the origin and every original
physical generator before publishing the hull. Receive validates the complete
physical reconstruction; terminal extraction and state archives decode to the
original matrix shape and values. Direct generation and compact rank packets
reuse the common exact `M z + c` program, retaining all original labels.

Automatic selection can propose structural coordinates when every rank has
`bitmap_dense_matrix_structural_v1` and the proof and live memory admission
succeed. The canonical matrix codec remains an independent candidate.
Manual Dense configurations can request the same adapter through
`MGBFS_DENSE_AFFINE_COORDINATES=matrix-structural`.
The receipt identifies `matrix-structural-affine-v1` and includes the full
factorization, variable/constant mask, sparse physical maps and actual metadata
word count. Ambient dimension can shrink while hull rank and Dense plane bytes
remain identical. Sparse codec metadata may cost more than the canonical codec
on a small or densely transformed matrix; no speed or capacity improvement is
certified by recognizing the structure. Physical GPU acceptance is separate.

`compile_matrix_structural_bridge` supplies the shared portfolio with an
immutable kind3 proposal and the independent canonical control. Its complete
certificate and flat descriptor match the native compiler, including the
bounded basis probe. Exact digit maps relate the two physical hulls and every
original labeled action. A work-limited canonical model does not exclude the
compressed proposal. The full actual native receipt must match before it can
count as execution evidence; the helper does not choose or promote a backend.
`metadata_floor_bytes` includes the one i64 symbol and the entire u32 affine
and physical descriptor. It excludes bitmaps, program, scratch, context and
transport, and is never a measured physical peak.

## Execution and result binding

`DenseCoordinateCodec` and `DenseTraversalRecipe` bind a coordinate proof to
concrete generation and frontier implementations. Each recipe requires the
actual native capability, per-rank live memory admission and output support.
Recognizing coordinates does not exclude other independently eligible plans.
Failure of a three-plane screen does not exclude a supported two-bit recipe.

The segmented hash portfolio can lower the same certified affine coordinates
to exact packed byte keys without a scalar rank or a full Dense arena. For
`r` digits over `GF(p)`, a key uses `max(1, ceil(r * bit_length(p-1) / 8))`
bytes. Every byte participates in equality; padding is zero and each digit
must be below `p`. The hull size remains distinct from the reached count.
The first native implementation admits bounded Batch plans with keys up to
24 bytes and one shard. Canonical matrix, exact symbol and complete cyclic
adapters require their actual native generation and original-output ABIs.

For a proven structural matrix inverse `X = h + D x`, packed HASH composes
`x = origin + B z` into the same sparse GPU decoder. Dependent columns and
constant positions are reconstructed only for output. Its separate native
structural capability prevents older packed binaries from admitting this
lowering. The shared structural proof can exceed a scalar Dense domain;
Dense keeps its checked scalar limits.

Generation, routing and owner deduplication operate on packed keys on the GPU.
Samples, terminal states and archives decode on the GPU to the original signed
integer state format. Source width and resident key width are admitted
separately. The plan binds the original graph and ordered generator labels,
coordinate program, packing and output contract across all ranks. Unsupported
adapters, old native libraries and path/window requests keep an exact compatible
fallback. Recognizing this representation does not establish a speed or physical
VRAM improvement; those require a comparable completed run.

Bits per visited/frontier position and bits encoding a phase, symbol or rank
are different axes. A two-bit frontier does not imply a binary graph.

Receipts must identify the executed codec and generation on every rank.
Materialized generation can confirm a coordinate codec but cannot confirm
direct rank-to-rank generation. A structural capacity result, a pilot timeout
and a matched speed comparison are distinct outcomes. Cached plans still
require live admission and compatible graph, start, output, topology and ABI.

Rank-only generation is for the contracts its recipe supports. Archives must
decode to the original state format. Path/window modes retain all required
original labels, including equivalent actions and loops. Unsupported output
contracts use an exact compatible plan.

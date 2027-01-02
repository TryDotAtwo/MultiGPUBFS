# Exact root-relative synchronization as a compact coordinate chart

## Direction and contrast

The compact rooted support chart removes only coordinates whose
variation is provably zero under dependency closure. The physical
tied-row chart merges equal physical rows, which misses copies with
different root offsets. The general affine module chart can capture
arbitrary linear dependencies but may buy dense matrix/basis objects
before an admissible worker exists. The new direction uses a cheaper,
structural invariant: equality of **root-relative deviations**, not
equality of the physical values. It complements rather than excludes
the general linear module and the existing exact raw/packed routes.

For a canonical uniform residue action A_g X (with the same existing
word-overflow guard), write z=X-X_root and b_g=A_g X_root-X_root.
Flatten physical coordinates only conceptually; a matrix row still
acts on its own physical column. Introduce a distinguished zero
coordinate. Seek a partition with zero class 0 and ordinary classes
1..r such that, for every actual label g and physical row i,

  signature(i) = (old_class(i), b_g[i],
                  sums_j A_g[i,j] for each nonzero source class).

Coordinates in one class must have the same signature; class 0 must
have zero bias and all sums into nonzero classes equal to zero.
All statements are modulo the actual q, including cancellations.
Start with every deviation zero and monotonically refine by each
actual label until a full sweep adds no class. The operator is
monotone under refinement: any stable refinement of the initial
partition also refines every intermediate partition, because its
coarser class sums are obtained by aggregation. Hence the final
partition is the coarsest stable equality/zero relation in this
class of charts, not the most general linear invariant.

Each split is irreversible, and known support-fixed coordinates
stay in the zero class. If the class count reaches the original
support rank, there can be no reduction relative to that chart;
stop immediately rather than purchase another sweep. Labels are
processed for exact signatures. Compact hashes only group candidates;
all collisions and shared signatures are independently compared by
recomputing actual coefficient vectors. No approximate equality or
hardware/graph-name identification.

The quotient has one residue per nonzero class. Decode
X_i=X_root_i+z_class(i), with zero class bypass. Every class has a
physical representative, so this is injective over the entire
quotient box. By stability, each label's physical successor has
exactly the quotient transition obtained from one representative's
bias and coefficient sums. The zero class remains zero. Thus all
original labelled transitions, reachable states and BFS distances
are preserved; no claim all quotient box states are reachable.

This can also detect provably constant deviations that a simple
nonzero-dependency closure cannot see, because two varying source
coordinates in the same class can cancel. Multi-column ties can
cross physical columns when the actual labels prove the equality.

## Native format and pricing

A new negotiated `matrix-rooted-synchrony` compact schema 3 stores
physical origin, canonical full coordinate-to-class map and exact
sparse delta rows. The old schema 2 support-only worker and digest
are unchanged. Decoder nonzeros equal the number of physical
nonconstant rows, not quotient rank; this is independently counted
by the coordinator. All original labels are retained in the
certificate, and exact duplicate/identity routing is separately
negotiated. The worker constructs the partition independently from
the actual graph and must match the expected canonical digest.
The existing residue CUDA program handles the composed decode and
transition arrays; no alternate GPU kernel or assumed full orbit.

The ordinary coordinate catalog offers this new arm only with its
explicit worker capability, preserving the old support arm and
all other fallbacks. Existing stop-after-admission semantics remain;
a broader search can compare actual capacity/throughput pilots. A
proof deadline or host capacity refusal is unverified, not a claim
that no correlation exists. The sorted hash rows, exact comparison
scratch, partition maps and live wire/program geometry are explicitly
charged. No dense collection of label/coordinate maps is retained.
A full sweep can still cost more than the support-only proof; that
cost is part of the selector price, not free.

## Host exactness controls and acquisition cost

Independent Python full-box successor tests over q=2..7 and one/two
physical columns preserve all actual labels in the chart, including
multiple distinct physical roots, linear source-copy cancellation
and zero-class cancellation. The corresponding Rust host decoder
and actual packed transition arrays verify the full quotient box.
An independent-coordinate negative control refuses synchronization.

On an 80-variable, eight-class residue-3 control, the exact support
chart has 80 digits / 20-byte keys, compact wire 3,268 bytes and
native program 6,104 bytes. The new chart has 8 digits / 2-byte keys,
wire 968 bytes and program 3,224 bytes. Actual decoder still has
80 physical variable rows. CPU Python proof acquisition in matched
ABBA order: support 65.8/83.5 ms, synchrony 185.2/197.6 ms. On a
separate independent 80-variable control the synchrony attempt
proves no reduction in about 206/210 ms; this is real nonzero
selection overhead. A next general acquisition improvement is to
reuse the already read displacement signatures as an initial
bias-only partition and share the support proof, which can prove
no reduction before buying the coefficient refinement. No hardware
speed is inferred from these controls.

Final tests: 16 Rust packed codec and 36 future-cover host tests
PASS; 87 Python packed/finite-domain/coordinator tests PASS. The
ordinary packed coordinate catalog includes the synchrony arm on a
small control with its actual worker capability. Native CLI SHA256
`9a156958ef19dd8a6d6d85d9fe1f9df5566ff00ce594344453d9724d094194b3`.
The actual native graph-plan, synthetic 2 GiB usable/rank, source
80 variable positions, eight residue-3 classes, matched Python
certificate/digest and exact native geometry at 1,2,3,5 ranks.
Support-only per-rank capacities 30,386,071 / 30,386,069 /
30,871,519 / 31,120,095; synchronized 67,108,864 at every rank.
New per-rank allocations 2,046,954,608 / 2,046,954,661 /
2,018,992,781 / 2,005,011,725 bytes, with one-bank history and
2-byte complete key. Original support-only allocations were near
2 GiB. This graph's reachable box is small (3^8), so the projected
capacity difference is a layout control, not a claim that this
specific traversal was too large or a proof of physical speed.
The preceding schema-2 synthetic graph plans also reproduce their
prior geometry. Physical GPU execution remains unverified.

## Reusing support-chart evidence (2027-01-02)

There is no need to rediscover the physical matrix dependencies when a
complete rooted support certificate already exists. Let `y` be its
rooted digits (omitted physical digits are identically zero). Every
label is `y'=y+b+Dy`; absent rows in its compact wire are identities.
For a current partition `P` with zero class, the exact refinement
signature of digit `i` consists of its original class, `b_i`, and
the nonzero class totals of `(I+D)_{ij}`, excluding the zero class.
The zero class itself has the all-zero signature. Refinement preserves
canonical first physical occurrence and terminates after finitely many
strict splits. Composition with the original support embedding therefore
produces exactly the same canonical certificate as refining physical
rows directly. A bias-only refinement is necessary in either path:
every stable partition must refine the bias partition because all
rooted digits start at zero. If the number of its nonzero classes
already equals the support rank, no strict reduction is possible;
further refinement cannot merge classes.

The request-local candidate catalog reuses an already compiled
schema-2 certificate, streams one sparse label at a time, and keeps
only exact coefficient signatures. It does not require the baseline
to be a valid device plan. The native worker independently analyzes the
physical graph and recomputes the digest; its direct compiler takes the
bias partition during the mandatory support scan, using sorted exact
pairs and bounded index scratch. Direct streaming remains available if
no baseline was acquired or the shared route runs out of host storage.
No admission, pilot, or timing is reused across different live resource
conditions. A bias-only no-reduction conclusion is a mathematical
exclusion; missed deadline/storage is not.

Matched CPU acquisition ABBA (seconds, previous independent pair of
proofs versus new baseline plus sparse refinement, complete certificates
including digests identical):

| Control | Previous | Reused |
|---|---:|---:|
| 80 varying digits, 8 classes, 16 labels | 0.16694 / 0.16625 | 0.04566 / 0.05033 |
| 80 varying digits, 16 classes, 32 labels | 0.51770 / 0.60850 | 0.15570 / 0.16976 |
| 80 independent translations, 80 labels, no reduction | 0.70113 / 0.69993 | 0.38308 / 0.37756 |

Only acquisition, not traversal, is timed. Standalone direct synchrony
ABBA in a separate matched run: 0.2010/0.2016 to 0.1377/0.1315 s;
0.4021/0.4022 to 0.2531/0.2567 s; independent no-gain 0.3211/0.3124
to 0.0980/0.1072 s. No rates transferred to other graph/hardware.

A second synthetic full-orbit layout control has 16 independent
translation classes of five rows, modulus 5, and additional labelled
linear updates preserving the same rooted equality. Translations imply
all `5^16 = 152587890625` class tuples are reachable; exact quotient
does not merge distinct reachable states. Key 30 to 6 bytes, wire
3332 to 1288 bytes, native sparse program 6232 to 3672 bytes.
Native host-planned capacity per rank with 2 GiB/rank budget:

| Ranks | Support | Synchrony |
|---:|---:|---:|
| 1 | 16872390 | 40898071 |
| 2 | 16872390 | 40898068 |
| 3 | 17721783 | 42588207 |
| 5 | 18179364 | 43486712 |

Both capacities are below the actual graph cardinality; this establishes
a layout improvement, not completion of the traversal. Reproduce with
`python tests/rooted_synchrony_native_plan.py 16 5 5 1`.
No physical GPU or distributed execution was available.

Verification: 87 Python tests; 16 Rust packed tests; 36 Rust future-cover
tests. Native CUDA-linked CLI SHA-256
`4b71362764a73bf949053d4d4b0df671e716bbadafff97a18a02bbf68842da73`;
native plans independently recomputed the same certificate for all four
inventories. Prior support-only control unchanged.

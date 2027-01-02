# Maximal cyclic grade of an arbitrary finite permutation orbit

A reversible finite directed action need not be bipartite and need
not have an additive linear character. Let X be the actual rooted orbit
of a tuple of finite permutation actions. Remove globally identity
labels on X, not merely nominally identity matrices. Each local
projection is explored only on its explicit finite local domain;
a label is identity on X exactly when it is identity on every actual
local projected orbit. Its order on X is the lcm of the orders of these
restricted local actions. Every cyclic grade period divides the gcd M
of those label orders.

Lift the action to X x Z_M, replacing each label g by (g,+1).
The positive semigroup of a finite group is its group, so negative
Schreier words do not change reachable-set cardinality. At the root,
the set H of phases of physical root stabilizer words is a subgroup
of Z_M. The lifted orbit contains |H| phases over every physical point.
Therefore the maximal cyclic grade is m=M/|H|; equivalently H consists
of the multiples of m. The phase modulo m is independent of the word
reaching a physical point, advances by one at every actual edge, and
any other grade period must divide m. This argument does not require
the full Cartesian product of local factors to be reachable.

The compiler appends a phase factor to the existing exact deterministic
Schreier tuple-orbit compiler. The last conditional root orbit is H.
The earlier transversals provide independent physical digits d_i.
Their phase shifts p_i(d_i) add modulo m. The actual physical orbit
cardinality is the product of the physical digit radices, not the
nominal number of Cartesian tuples. A class-rank codec counts suffix
completions by exact convolution:
C_i(r) = sum_d C_(i+1)(r-p_i(d)).
The final suffix is the unit mass at zero. Each grade has |X|/m states
because every label is a bijection advancing the grade. Ranking and
unranking lexicographically within a grade use the exact suffix counts.

For an arbitrary source permutation with repeated symbols, represent
each symbol by the subset of its occupied positions inside each actual
position component. Omit exactly one redundant occupancy, choosing
the one with the largest binomial catalogue. All other occupancies
determine it by complement. This representation is injective, even
for repeated tokens, and each source generator permutes each subset
independently using its actual inverse position map. The local
catalogue size is charged to the proof lease before enumeration.
There is no enumeration of the global permutation orbit. The actual
rooted stabilizer, not the full permutation group order, determines
the grade.

## Device-ready inverse transducer

For each actual inverse move, close its residual action under
Schreier digit carries. At level i a carry maps an input digit to
an output digit and a smaller residual carry; equal complete
residual tables are merged bottom-up. Every state's phase shift
must agree independently on every digit edge, and each inverse
label must shift by -1 mod m. This gives compact predecessor
computation directly in physical digits, without reconstructing
the original permutation or a global transition table.

The portable C++/CUDA-compatible index header verifies the exact
suffix counts, actual digit permutations, level transitions,
phase shifts and rank geometry, then computes class unrank,
rank and predecessor rank from the flat transducer. The host
algebraic compiler establishes source-to-chart equivalence and
positive return bounds separately; validating the table alone
does not establish those facts.

A finite proof lease and actual host memory can decline the
proposal; this is not a proof that no grade or compact transducer
exists. A completed lift with m=1 proves this cyclic grading is
impossible on the actual rooted orbit. The current revision integrates the exact source chart and inverse
transducer into a native CUDA count-only capacity arm. Ordinary
admitted exact plans remain ahead of it. No archive or explicit
memory override changes. No physical GPU throughput is claimed.

## Reproducible controls

The portable fixture is generated from independent explicit small
forward orbits; the native codec is tested against those physical
inverse edges. A larger product of eight independently acting
four-position components has a proven orbit of 12^8=429,981,696
states and grade period three. The compiled inverse digit
transducer had 224 states and 620 digit edges; this is a
host-side mathematical/representation result, not a traversal
or a GPU throughput result. The same construction is general,
and different label choices on the same components can instead
give maximal period one.


## Native rolling grade pull and admission

The available positive return lengths are obtained from the actual
local action orders or actual inverse labels. A second symbolic
checker composes the compiled digit transducer itself: canonical
residual rows are interned and finite powers are composed by repeated
squaring, with no enumeration of all digit words. The same independent
verification is performed by native host code before device allocation,
bounded by the exact node/work receipt from the host proof and the
existing cancellation deadline. An identity power or offered inverse
composition certifies the positive return bound on the entire chart.
The maximum retained history is J=floor((K+1)/m). The exact radix
geometry packs floor(log base (J+1) of 2^32) digits per word (computed
by integer multiplication). For J=1 the capacity is one bit/state
before per-plane alignment; for J>1 use the exact larger radix.

Each rank owns disjoint words in each grade plane. The source and
target grades are different, so one full warp can replace a target
word while reading an immutable source plane on a directly readable
peer. A nonzero digit blocks discovery and is retired only when its
cyclic age is reused. The kernel computes the predecessor in the
previous grade directly with the verified inverse digit machine and
uses a packed source membership test. Terminal samples return exact
raw physical digit ordinals restored through the verified source
decoder, which remains on the host.

The owner planner charges all native program words and suffix counts,
counter and sample storage, plus existing context headroom. The
ordinary selector considers this capacity arm only when other exact
arms refuse, and the full-domain two-bit floor exceeds aggregate
memory; after an actual unbounded ordinary capacity stop, an exact
private restart can be accepted only if it preserves and extends the
old prefix. The optional proof shares the existing finite selection
deadline and live host memory, rather than an added guessed work
threshold. Direct peer access is checked independently. Finite
production uses the cooperative chunk deadline; no speculative
speedup is assumed.

On the graph of ten independent four-position components with the
same actual directed labels, the compiler proves 12^10=61,917,364,224
vertices, maximal grade three, and J=1. The inverse transducer has
340 states, 936 edges, and 12,956 bytes of native metadata. An
illustrative single-rank 8 GiB inventory admits 7,739,716,260 bytes
of calculated allocations and 7,806,825,124 bytes with context
guard; these are host capacity calculations, not physical allocation
or traversal measurements. The native test exercises both the
independent symbolic return verifier and packed grade sweeps against
actual explicit control graph layers.

## Optional exact sparse source generation

When J=1, a native forward machine can avoid decoding all neutral
states in a sparse layer. The source chart is the same. The forward
carry machine shifts the grade by +1; the inverse machine shifts by
-1. Host and native symbolic composition independently certify both
orders of each forward/inverse pair on every digit word. Common class
rank metadata is shared, and only the additional forward automaton
is resident. A resource refusal leaves the previously admitted pure
pull representation available, without changing its semantics.

On actual direct peer topologies supporting native remote atomics,
the established graded bitmap push path can be used. It retains all
old members of the target grade as blockers until generation ends.
An owner with no old membership needs no snapshot; an owner with
room can keep a complete bitmap, or else an exact compressed
Elias–Fano snapshot of the old set. Different target owners may use
different modes. After generation, only the old compressed members
are retired. Source generation is shared; it is selected only if
the actual labelled source work is smaller than the total relevant
neutral states. The actual same-run owner counts, snapshot modes,
allocations, and layer modes are returned, not inferred from a
family name. The finite execution contract retains pure pull.

For the ten-component directed control above, the independent local
distance histogram is [1,2,4,3,2]. Exact convolution gives 40
nonempty expansions, with 763,647,632,640 neutral-state pull decodes.
On the illustrative 8 GiB inventory, 11,648 additional forward bytes
and a 783,097,820-byte old-set snapshot lease fit after the original
guarded arena. At the mathematical minimum aligned EF payload,
24 of 40 expansions satisfy the push work condition: 2 zero-old and
22 compressed old-set expansions. The corresponding logical counts
are 270,400,211,487 pull decodes, 43,604,296,120 generated labelled
edges, and 15,479,341,056 source bitmap words scanned. Additional
snapshot construction, retirement, and transport must also be paid;
these are conditional logical work counts, not a measured speedup.
Actual launch occupancy, allocation, and compression geometry are
checked on the device. The portable control verifies both native
index directions and exact hybrid/rolling layer sets.

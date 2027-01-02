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
impossible on the actual rooted orbit. The current revision
provides the independently verified proof, source chart,
transducer and portable index. It is not yet an admitted GPU BFS
backend or a measured acceleration. It does not change the
current selector or fallback behavior.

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

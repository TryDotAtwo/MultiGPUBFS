# Reachable translations from the finite affine transformation group

A certified rooted affine chart has domain (B=\prod_i d_i R), (R=\mathbb Z/q\mathbb Z); all
labelled affine maps act on this finite invariant domain. The
previous direct translation proof only used labels of the form
(T_b:x\mapsto x+b).

Let (F(x)=Ax+b) be bijective on (B). Its inverse is a positive
power of (F) on this finite domain. Therefore
(F T_h F^{-1}=T_{Ah}). Also, two maps (F_a=Ax+a) and
(F_b=Ax+b) with the same restricted bijective linear part yield
(F_b F_a^{-1}=T_{b-a}). No inverse of a nonbijective label is used.
Translations form a group under addition and their inverses are
positive powers too. In particular the translation vectors reachable
by positive words are an additive module closed under conjugation by
every admitted bijective label; (E h=(A-I)h) is itself a new
translation vector whenever (h) is. Exact linear equality here
means equality of every coefficient after multiplication by its
source ideal generator, modulo q.

Bijectivity is certified independently. If C is the set of effective
changed linear rows, rows outside C are identity; fix their input
coordinates. Every fiber then has the same block of A on C. Its
image is the image of the ordinary q-linear matrix whose columns
are scaled by the corresponding d_j. The exact modular diagonal
reduction gives its cardinality. Equality with the finite C-product
cardinality is necessary and sufficient. For a diagonal block this
reduces to individual gcd tests. No assumption of a field or an
ambient unit determinant is needed.

The code first tries the existing direct subgroup proof. If it is
already the full reachable orbit, the new proof is not acquired.
Otherwise, start with pure translations and differences of equal
bijective linear parts. Before a dense algebraic step, isolate
coordinates by subtracting all already certified axis components;
any one remaining component expands an axis via gcd. The same
operation on E applied to a known axis requires a bijectivity
certificate. If the axis product is the whole domain, the exact
cardinality follows without constructing any dense basis. A smaller
closed axis product may also be the whole orbit.

For genuinely correlated seeds, form the exact modular basis on
their dependency support and merge images E H only when they are
outside H and the label is proved bijective. Each strict enlargement
at least doubles the size of a finite additive subgroup. The result
contains only vectors of reachable translations, so is a lower
bound on the actual root orbit. To assert equality, require every
original label's bias and E H to lie in H (including singular
labels). Then H is also an invariant root-containing set and hence
equals the orbit. The proof can be declined on resource/deadline
failure; direct evidence is retained. No universal assertion that
this generates the entire translation group is made.

Integrated with the existing checked packed-coordinate proof and
ordinary chart portfolio, with separate normal-closure evidence.
Archived CRT certificates preserve their original historical proof
mode; new normal proofs are independently recomputed from the
submitted chart. Forged bounds are rejected.

## Independent controls

* 216 varied small ideal-product controls: 117 nonempty certificates,
  67 exact orbit claims, all consistent with independent physical
  BFS; small domains also explicitly enumerate the permutation group
  and count its translations.
* Two reflections with equal linear part and a swap: no pure
  translation, exact 25 states rather than old bound 1. A genuinely
  singular equal-linear pair supplies no translation. Correlated
  proper subgroup: exact 25 inside an ambient 125 state product.
* Composite CRT q=30 reflection pairs: exact 30, independently
  replayed archive and full physical BFS. Packed schema-2 control:
  exact (5^{12}), acquired from actual validated program.
* Sparse reversed swap-chain control, 80 coordinates over q=5:
  old lower bound 1 (0.00104/0.00040 s), new exact (5^{80})
  (0.03318/0.02107 s), CPU ABBA. Instrumented control proves no dense
  module was constructed. This is a cardinality certificate, not
  completed graph traversal or GPU execution. Costs are specific
  to the supplied host/control; no cross-device throughput claim.
* Full Python execution-selection regression with all directly
  affected families plus focused controls. Native CUDA source and
  binary unchanged; no physical GPU measurement.

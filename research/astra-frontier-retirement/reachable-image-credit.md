# Target-dependent incoming credits from reachable source images

With a certified uniform physical residue ring R=Z/q, retain the
unimodular left transformation U of the exact diagonalization D=UAV.
A target column y is in im(A) precisely when gcd(D_ii,q) divides
(Uy)_i for every i. Apply independently to each column. The ambient
fiber count is |ker A|^c on membership and zero otherwise, where c is
the number of matrix columns. This applies to native wrapped arithmetic
only when the residue ring is certified; nonuniform or unproved wrap
cases retain the earlier conservative certificate.

Every source after a certified linear transition belongs to the union of generator images. An out-of-domain root at a non-power modulus may wrap on its first transition: its actual uncovered first successors are included explicitly, as well as the uncovered root. All later transitions start in the certified post-action domain.
Image containment is decided by membership of the generating columns,
so discard duplicate/subsumed source modules. For a source image
im(A)^c and outgoing label B, the exact size of its nonempty fiber at Y is

    (|ker(BA)| / |ker(A)|)^c,

with membership tested in im(BA). Indeed the map A sends each BA
preimage onto a source X in that fiber, with exactly |ker A|^c lifts.
Sum these exact fibers as a conservative union bound, also cap by
ambient fibers and by a certified source-union cardinality. Distinct
labeled B actions still count separately. Root outside this cover
contributes only its actual matching outgoing targets; count the
maximum multiplicity of these targets for the global cap.

All linear images share zero, so sum of image cardinalities minus
(number of images−1) improves the union bound without enumerating
intersections. At Y=0 all nonempty source fibers likewise share the
zero source and the same subtraction applies. Nonzero targets make
no such claim. This is a general overlap certificate, not a
family-specific threshold.

The implemented reference has two alternatives: cheap source union and
membership, and optional pair products for tighter target fibers.
If a surjective label covers the entire domain, pair products cannot
tighten the source-domain restriction. Memory refusal during optional
pair preparation retains cheap valid bounds. The variants must still
be compared by full cost and retirement benefit before automatic
runtime selection; there is no claimed universal economic advantage.

## Executed controls

- 180 independently enumerated residue image membership cases over
  prime and composite moduli, all targets compared exactly.
- 60 uniform-ring random directed matrix graphs, including exceptional
  roots, independently traversed: every reachable incoming occurrence
  count is bounded by both plans, and pair plan never exceeds cheap.
- Constructed 20-coordinate binary projections: ambient cap 10,485,760
  (24 bits), certified global cap 421 (9 bits), source cover cardinality
  bound 21. At zero, cheap cap 420, pair cap 400; at each unit-vector
  destination cheap cap 22, pair cap 2. Actual preparation CPU
  0.144 s cheap versus 0.446 s pair (400 products); the 21 target
  queries took 0.0082 versus 0.0295 s. This is a real observed
  certificate computation, not a physical GPU or speedup benchmark.
- The 11 focused test functions including earlier kernel/credit
  checks passed.

The next general extension is the nested cover C_k of all length-k
image products. After completely expanding depths <k, every remaining
source is in C_k. At a committed drain, min(old remaining credit,
new future-only cap) is sound; do not subtract past arrivals twice.
Depth progression and source-module containment certificates can prune
old detector keys even when initial ambient fibers overestimate them.
Measure preparation and possible retirement against the actual remaining
work; avoid blindly enumerating all length-k products.

Additional adversarial check: q=3, A=[3], signed root 2^63−1 gives physical first successor 2 outside im A={0}. The amended cover explicitly includes both exceptional sources, proving cap(0)=2 rather than erroneously treating the exceptional first transition as linear. All five image-credit tests passed.

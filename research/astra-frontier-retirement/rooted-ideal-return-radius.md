# Positive return certificates on a rooted ideal product

Consider a validated packed affine chart whose admissible displacements are
(B=\prod_i d_i\mathbf Z/q\mathbf Z), with (d_i\mid q), rooted at zero;
every labelled move (F_g=I+E_g) preserves this box (affine operators are
written in homogeneous coordinates with last coordinate one).

A linear-affine row ((a_1,\ldots,a_r,b)) is identically zero on (B)
if and only if (b=0\pmod q) and (a_jd_j=0\pmod q) for every (j):
necessity follows by testing zero and the individual ideal generators,
sufficiency by additivity. Thus the actual changed-row support, (E_g^2=0),
(E_g^2+2E_g=0), and (E_b+E_a+E_b E_a=0) are decidable on the admitted
box with the existing exact CSR operations; no ambient invertibility is
required. In particular, the last identity gives a one-sided inverse on
a finite invariant domain and therefore both maps are permutations there.

For (E_g^2=0), (F_g^k=I+kE_g) on this box. The least positive
annihilator of the delta rows is
(q/\gcd(q,\{b_i\},\{a_{ij}d_j\})). If the effective dependency graph
is acyclic, it certifies vanishing of sufficiently high powers of (E_g)
on the box: deleting an annihilated term changes no evaluation on an
admissible argument and every intermediate homogeneous delta remains
in the corresponding ideal product (its last coordinate is zero).
The existing binomial divisibility argument supplies a positive return
word in this case too. The bounds are upper bounds, not a claim of
minimal return length.

An explicit inverse pair must have the same *effective* changed-row
support, since a coordinate fixed by a permutation is fixed by its
inverse. Raw support would wrongly exclude possible pairs on proper
ideals. Hashing is only an index; exact row composition is still checked.
The ordinary uniform-box code retains its original raw nonzero fast
path. No device ABI, key encoding or traversal semantics change.

## Evidence

* Composite ring q=60: 96 actual reachable states in a product of one
  order-three and five order-two factors. A raw singular multiplier 3
  is a toggle on the order-two coordinate; another pair has different
  raw support but is an actual inverse pair. Both dense and sparse
  CSR return preparation certify radius 1, including an effective
  identity with return length 0. Every labelled edge has an independently
  enumerated positive return of the certified length at every physical
  state. Retaining only the current and preceding BFS ages reproduces
  every independent full-history layer while removing history. Adding
  a genuinely singular label correctly leaves the global radius
  unresolved.
* 96 varying composite-ring affine controls over independently
  generated ideal-preserving maps: 48 certified, 48 unresolved;
  all certified layers agree with independent full-history BFS and
  15 history entries were actually removed. No claim about the
  unresolved cases.
* Rust CUDA-feature host tests: all 16 return-radius tests (including
  the older uniform-box and matrix tests), packed and future-cover
  regression suites. No physical GPU run or throughput claim.

The rule is automatic for any certified ideal chart and its full
original labelled program; the above graphs are controls only.

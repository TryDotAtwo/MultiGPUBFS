# Sparse algebraic return certificates for compact packed history

## Decision and alternatives

The final compact-rooted codec removed the dense affine coordinate
object. The existing return-radius verifier consequently declined
this entire representation even though its exact delta CSR operator
was already loaded. Under hard page pressure this can stop an exact
traversal unnecessarily. Reintroducing dense operator inverses would
recreate the eliminated allocation and cubic solve. A general
symmetry-discovery improvement remains valuable, but cannot be
verified against physical GPU capacity at present. A tighter wire
encoding would save proof bytes but would not restore the retired-page
route. Chosen mechanism: prove positive return directly against
already admitted sparse operator arrays, with a shared bounded scratch
and exact fallback. A contradictory independent layer test, an
uncovered label, a nonclosing operator, host headroom refusal or
boundary cancellation must leave full history untouched.

## Algebra and precise quantifiers

Let the compact coordinates be a closed invariant finite residue box
and write an arbitrary admitted affine label in homogeneous coordinates
as F=I+E over Z/q, where E's last row is zero. F is not presumed
bijective. The following are sufficient certificates, not exhaustive
characterizations.

* If E^2=0, F^t=I+tE for every integer t>=0. The additive order of E
  is exactly q/gcd(q, all coefficients and biases). The positive
  return word for one edge has length at most that order minus one.
* If 2E+E^2=0, F^2=I, so radius <=1. This includes sign changes and
  exchanges, not only unipotent updates.
* If the directed nonzero support of E (including the constant
  column) is acyclic with longest path L, E^(L+1)=0. Choose
  N=q*lcm_{1<=k<=L} smooth_q(k), where smooth_q(k) is the largest
  divisor of k supported on primes dividing q. For p|q,
  v_p(N)>=v_p(q)+v_p(k), so q divides binomial(N,k) by
  k*binomial(N,k)=N*binomial(N-1,k-1). Terms k>N vanish; thus
  F^N=I. Checked arithmetic refuses overflow, and this bound need not
  be optimal. No factoring or field assumption.
* For two admitted labels F=I+E and G=I+D, the direct exact test
  E+D+DE=0 proves GF=I and, on the finite box, FG=I. A globally
  fixed output coordinate of F is fixed by its inverse; unequal
  nonzero changed-row supports strictly exclude a pair. The support
  hash only groups candidates; exact equality/composition is still
  required, so collisions cannot falsely certify or exclude a pair.

These tests use the actual full-row or sparse-row CSR representation;
no inverse matrices, dense operator collections or orbit enumeration.
Proof work is bought only when the existing minimum-extent-pressure
condition offers a useful retirement target. A row scratch costs
(r+1) u64, and the acyclic certificate needs three (r+1) usize work
vectors. The exact per-route bounds and an optional support index are
linear in the number of labels. First-observation support groups avoid
an all-pairs composition across distinct supports. A same-support
quadratic worst case remains, subject to boundary cancellation; no
unearned guarantee of lower runtime than a dense proof.

If every active label has an independently verified finite positive
return word, radius R is the maximum length. In a BFS at depth d,
any successor y of x obeys dist(x)<=dist(y)+R, so a state born before
d-R cannot be rediscovered by the current frontier. The existing
live-page/lease, full-page, all-rank and commit safeguards remain
unchanged. A reduced route covers skipped identity/duplicate labels by
its prior exact semantic certificate. Unknown labels leave the global
radius unresolved; full history is retained. The coordinator requires
receipt digest, compact schema and exact number of active bounds.
No physical GPU traversal or memory reclamation claim is made yet.

## Verified host and coordinator evidence

Final CUDA-feature host test binary: all 14 return-radius tests PASS.
Across 192 independently generated small matrix systems over q=2..7,
101 obtained a complete sparse certificate, 91 were unresolved. For
every certified graph, the independent direct physical BFS confirmed
all edge inequalities and every layer of the history-retired run;
42 old state records were actually removed in those host controls.
The unresolved graphs were not treated as irreversible. Specific
multi-label composite-ring inverse, involution, nilpotent-length
and singular controls pass in both available program layouts. A
wide independent 80-variable binary action has R=1, with preflight
proof bytes 5,152 on this 64-bit host, versus the previously declined
legacy representation at unknown headroom. This is a resource bound
for proof arrays, not a measured GPU peak or actual 2^80-state BFS.
Coordinator and legacy packed codec suite: 79 PASS, including strict
compact return receipt route count and digest rejection. The old
return-radius verifier also passed unchanged controls.

Final production CLI rebuilt with CUDA feature, SHA256
`9aa81fe6308d603e854943e1040446ded17f5321028c08f80969792489b37477`.
The compact packed native graph-plan on synthetic inventories repeated
all 1/2/3/5 rank geometry from the preceding commit unchanged. This
checks preservation of the prior admission path, not GPU retirement.

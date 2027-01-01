# Nested image covers and bounded-width future envelopes

Let C_k be the union of images of all length-k products over the
certified uniform physical residue ring. C_(k+1)⊆C_k: drop the earliest
factor. Compute the next cover by applying each distinct operator to
each currently maximal source module. Containment is preserved by
every linear operator, so remove contained images before subsequent
levels. This does not enumerate all action words. If every source
module is contained in some next module, nesting proves the cover
fixed. It is a sufficient equality certificate, not a claim that
other union-equality proofs cannot exist.

After all BFS depths below d are completely expanded, every remaining
source has a linear suffix of length at least d. An exceptional root
whose actual wrapped first transition disagrees with residue arithmetic
may shorten that suffix by one; this offset is checked explicitly from
the physical action. Therefore a source level k certificate may be
applied only at next_depth≥max(1,k+offset). Its target cover C_(k+1)
gives exact zero-future-credit exclusion outside that cover. Within
the cover, optional label fiber bounds come from the same already
computed products (kernel ratios), with the earlier union correction
and repeated-label multiplicities. At a committed drain:

    new_remaining = min(old_remaining, certified_future_cap)

No past arrival is subtracted again. A new key may initialize from
the current future cap only if no prior arrival has been committed
to that key. The reference validates that no key zeroed by the
certificate occurs in the upcoming admitted batch.

## Single-module envelope

The alternative M_k = sum_{words length k} im(word) satisfies

    M_0 = R^n,  M_(k+1) = sum_B B M_k,  M_(k+1)⊆M_k.

C_k⊆M_k. The weaker membership certificate avoids a potentially
exponential number of modules. Over the finite ring each strict
subgroup inclusion at least doubles the index, giving at most
floor(log2(q^n)) strict steps. Equality of cardinality together
with nesting proves fixed point.

The existing reduction now works on rectangular generators. Track
the inverse left row map W=U^-1 under the same unimodular operations.
A compact generating basis of im A is obtained from the nonzero
columns W[:,i] gcd(D_ii,q) modulo q. This follows from surjectivity
of the right transform and equality of the cyclic ideals generated
by D_ii and gcd(D_ii,q). At most n columns are kept, so stream
operator images into a single module of width ≤n; a merge uses at
most 2n columns. No factorization, floating-point rank or field-only
assumption. Source-submodule fiber size also follows from the ratio
of square-normalized kernels; the rectangular generating basis
itself need not be injective.

Retain only nontrivial membership congruences d>1. Choose sparse
indices/values or a dense coefficient tuple by actual representation
size; skip zero coefficient summands when multiplying operators.
These optimizations preserve exact modular arithmetic and support
prime, composite and word rings.

## Measured capacity reference

Before a generated layer's exact new destination keys are admitted,
the reference knows the required detector row count. If it exceeds
the declared capacity, try valid refinements at the last committed
depth. Use the single-module envelope first, except that one distinct
operator has exactly one image per union cover and needs no span
compression. If the actual shortage persists, try the stronger union.
Stop buying algebraic steps as soon as the required storage fits;
otherwise return an exact incomplete prefix. Frontier state storage,
arrival buffers, archives and native page allocation remain separate
costs, so this is not a physical GPU VRAM claim.

- 900 independent rectangular basis enumeration controls over
  prime/composite rings, including zero-column matrices.
- 36 random reachable graph controls, both nested plans at every
  committed depth, compared against future edge occurrences from
  independently enumerated remaining sources, including invalid
  earlier-depth rejection and exceptional wrapping-offset control.
- One 128-coordinate directed shift control: ordinary detector peaks
  at 129 keys; capacity-two reference completes all 129 layers, with
  127 products and peak two keys. CPU full reference time ~2.51 s for
  union, ~3.26 s for span, including algebra, versus a much cheaper
  unconstrained direct traversal. This is a capacity improvement, not
  a speedup. With one label choose union directly.
- Four coordinate projections: span is full and cannot free the
  retained root; actual capacity-five shortage triggers union
  refinement, frees the root and completes the same exact layers.
- The prior 20-coordinate image-fiber control's unchanged global
  cap 421 now takes 0.044 s cheap preparation and 0.100 s pair
  preparation (previous 0.144/0.446 under one earlier observation).
  The 21 membership queries take 0.0034/0.0094 s versus 0.0082/0.0295.
  Ordered CPU measurements, not a portable timing guarantee.
- Focused suite: 19 tests passed. Native CUDA remains disabled,
  uncompiled and unverified. Next step: group page-level zero
  certificates and price membership/debit against physical lookup,
  then native admission when hardware and authorization allow.

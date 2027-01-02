# Capacity rescue by actual positive affine relations

A cyclic grade of period m requires positive reverse paths with length
congruent to -1 modulo m. The number J of retained same-grade
ages is floor((K+1)/m), where K bounds the reverse length for
every actual generator. Checking only powers of each generator and
direct inverse labels can therefore incorrectly *defer a viable
compact representation*. Example: a generator can have order 6 but
possess a positive inverse word of length 2 using other labels.

For an admitted product ideal box z=diag(d)x modulo q, solve
A diag(d)x = y by exact modular diagonalization U A diag(d) V.
Apply this to -b and each actual ideal generator d_j e_j.
If A is an automorphism of the box, the preimage of d_j e_j has order
q/d_j; every coordinate is divisible by d_j. This constructs an affine
inverse representative even when the nominal full-ring A is singular.
Both composition orders are independently checked on the entire box,
and non-automorphisms are refused. Canonical map equality is equality
of effective affine columns and bias, not equality of nominal matrices.

For a capacity-derived bound K=Jm-1, find positive words in the
actual generated map group. Search bidirectionally from identity
and the algebraically constructed inverse target; the backward arm
uses algebraically computed inverse generators. Complete layers and
canonical equality give a shortest word for the target searched, with
no graph-vertex enumeration. Expand the arm with fewer actual
pending map products. Reuse cyclic rotations of a verified identity
word to certify other participating labels; the shared word need
not be individually shortest for these other labels. Each resulting
positive word is independently recomposed on the original coordinate
box and checked in both orders.

The planner searches only when the cheaper existing power/direct
certificates cannot establish an admissible capacity arm and an
actual selection deadline remains. The maximum J comes from the
aggregate live word capacity; it includes the formerly unreachable
one-bit case J=1. Actual device cuts and topology are still checked
separately. Host storage and resolved comparable work are priced by
the existing proof lease. No blanket estimate of order, graph-family
threshold, or arbitrary probability is used. Resource refusal means
deferred evidence, not a proof of impossibility.

The versioned native word ABI receives explicit stream length and
one record [length, label indices...] per actual forward generator.
It validates grades, box closure, word lengths, every index, complete
stream consumption, and the two inverse orders on the full box before
any device access. J=1 uses a one-bit rolling sweep; J>1 may use the
existing optional sparse advance with exact age retirement. Original
power ABIs and pure fallback remain compatible. Native cancellation
during word verification is a deferral.

## Checks and resource examples

- 840 independently enumerated composite ideal boxes, including
  singular/ noninvertible maps and fixed coordinates, checked the affine
  inverse solver.
- 210 independent small graded affine map groups compared bounded
  existence and every returned word against direct explicit map BFS.
- Portable native proof on 480 finite positive relations: 67,780
  exact per-state forward/inverse and grade-rank checks; malformed label
  and truncated streams rejected. These controls do not dictate policy.

Two independent product-translation inputs have eight coordinate
pairs. Over Z/6Z, each label in a pair adds (2,1), (2,2), or (2,3). The orbit
is the product (2Z/6Z x Z/6Z)^8, since the pair's actions generate
the full product; 11,019,960,576 vertices. The common grade has period
3. Same-label powers require J=2, whereas a relation with total
increment zero after 3 actual labels gives J=1. The normal planner
with a synthetic 1,536 MiB single rank refuses all old cyclic-grade
arms and admits the new one-bit plan: 1,377,553,960 base bytes,
1,444,662,824 bytes including guard, versus approximately 2.204 GB
for 1.6-bit arena alone. CPU host selection about 0.15 s here.

Over Z/10Z, add (5,1) or (5,4) in each pair. The product has
25,600,000,000 vertices, period 2. The four-label identity relation
with two of each action proves J=2 instead of the power-only J=5.
A synthetic 5,632 MiB rank now admits 5,120,050,184 base bytes,
5,187,159,048 guarded; optional forward 17,408 bytes and compact
snapshot lease 718,403,576 bytes. The old power-based capacity arm
refuses this inventory. CPU host plan about 0.26 s here.

These are exact source-derived capacity comparisons with artificial
inventories, not physical allocation or GPU performance measurements.

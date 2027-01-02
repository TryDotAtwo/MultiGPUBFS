# Factor-type interning and suffix dominance in exact shared-word traversal

## General derivation

In the exact shared-word representation, a local factor contains a
finite directed private transition relation, ordered shared label maps,
and the initial private distance vector. A bijective renaming of local
states preserves the entire private edge relation, each shared label map
in its actual order, and root costs. Therefore by induction every
min-plus local distance transform is conjugate by that same renaming.
This proves equality for every shared word, including noninvertible
shared labels and disconnected private subgraphs. Private aliases are
irrelevant to shortest distances and state sets; this does not prove
one-to-one preservation of individual private labels or the number of
words, and is used only in the existing distance/state-set route.

Use exact canonical table equality after a proposed rooted renaming,
not graph name, local physical width, or sampled rows. The rooted walk
visits ordered shared successors and then the private adjacency set;
its private order is merely a proposal. Compare the entire transformed
tables and costs. Failure to match proves no inequivalence. Equal-size
factors alone are not a certificate. Distinct-sized factors cannot
share this exact bijection.

Intern the local profile per certified type. If type t occurs m_t
times, every shared expansion needs its local transform once, not m_t
times. Global maximum cost and earlier-word dominance still sum every
factor's cost, thus multiply type-local bounds by m_t. The physical
rows are independent and must not be collapsed into one state. Keep
the separate exact state renamings for the final columns / iterator.
Cache one bank of canonical cost columns per type, contract all of its
physical occurrences together, and retain the original physical rows
in the actual backwards links. Associativity of vector addition and
the final minimum permits reordering. The contiguous layout reuses the
bank and releases its temporary lookup after its last use; it does not
assert an optimal contraction order.

## Suffix envelope

Let a partial assignment give cost vector c indexed by retained shared
words. For each word w and every remaining physical factor f let
S_wf be the states with finite private cost p_wf, and let
U_w=sum_f max_{x in S_wf} p_wf(x). All finite local costs are nonnegative.

For two words u,w with S_uf=S_wf on every remaining factor (or
S_uf is the entire local alphabet), if c_u+U_u <= c_w, every suffix
on which w is feasible admits u at no greater cost. Thus discard
w from the partial vector, even though it might matter for another
partial assignment. Group words by actual suffix finite supports and
choose the smallest certified present upper bound within the group or
the full-support group. Break equality by index so no circular deletion.
The exact relation is transitive on subsequent deletions; each actual
completion has the same minimum. Normalizing after deletion merely
changes the accumulated scalar offset. Minima at the complete tuple
and the state iterator are unchanged. This needs only local vectors,
one scan per partial combination; it is not a prediction of joint
reachability. When the optional live storage check fails, retain the
unpruned exact contraction.

The stronger exact pairwise difference certificate
sum_f max_{x in S_wf}(p_uf(x)-p_wf(x)) is mathematically sound.
A prototype bought its bank only inside the actual forthcoming
vector-addition work, but gave no convincing total-cost gain:
16-copy case roughly 1.57 -> 1.76 seconds despite 8609 additional
coordinate removals; 32-copy comparison exhausted the same 5-second
lease both ways. Not retained as production default. Missing gain is
not an impossibility theorem.

## Actual results

- Existing exact 200 arbitrary directed finite-action controls pass
  all state/layer equality checks, plus a distinct rooted renaming
  with duplicated private aliases and a different shared-map
  counterexample. Independent suffix oracle: 400 arbitrary
  profile banks, every completion at each partial stage checked,
  including infinite support and exact ties. Explicit storage refusal
  for both mechanisms retains the general route.
- Matched types-only contrast: 200 heterogeneous small cases
  local transforms 4528 -> 4524, 500 -> 498 factor types; one run
  0.432 -> 0.419 seconds. No universal speed claim. Replicated
  16-copy control: old unshared contraction exceeded 3-second lease,
  type-only route completed 2.72 seconds, same independent histogram.
  Contiguous bank reuse / interval suffix envelope reduced standalone
  comparable contraction on this example from ~1.67 to ~1.05 seconds.
  On the 8-copy example the interval alone did not give a reliable
  timing improvement. See previous control's selection provenance,
  not an input-dependent special-case policy.
- Actual public physical matrix definitions. 8 / 16 copies,
  64 / 128 physical coordinates: ordinary open_session.bfs selects
  analytic_coupled_matrix. Exact 44,726,337 states (19 layers) in
  0.271 seconds, and 1,855,841,298,759,297 states (32 layers) in
  1.250 seconds, count-only full API host times on the final code.
  Independent multiplicity quotient 2430 / 26010 representatives
  reproduces **every** layer, not merely totals. API receipts record
  3 certified types, 351 local advances vs 2808 / 5616 unshared
  equivalent advances, 312 cost-column values, 5613 / 28585 suffix
  coordinate removals. No physical GPU throughput or memory claim.
  Reproduction: tests/profile_dominance_matrix.py 8 16.
- Final regression: 25 passed. Two formerly proven pre-existing
  pure-shared route-expectation failures deselected, not altered.
  The old exact general routes and output iterator remain.

## Next decision

A fully independent multiplicity-state oracle for replicated factors
actually computed the 8-/16-copy layers in ~0.027/~0.284 seconds
on this host, less than full profile contraction. At 32 copies it
also completed the independent full histogram for 3,433,691,778,953,622,431,058,733,481,217 states via 333234 quotient representatives
during a separate prototype, whereas the profile route takes much
longer. This is a promising distinct general route: independently
interchangeable factor types certify automorphisms of the actual
one-step distance graph, so their multiplicity action quotient is exact.
Need balanced compare including isomorphism acquisition, actual
quotient BFS, lifting / archive cost, and strong fallback. Do not treat
a checked quotient on a replica example as proof of universal superiority.

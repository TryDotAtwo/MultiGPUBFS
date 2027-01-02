# Lazy ranked factor quotient, physical support count, and warm subroute selection

## Exact mixed-radix representation

For certified type t with m_t interchangeable factors and n_t local
values, its ambient occupancy alphabet has R_t=C(m_t+n_t-1,n_t-1)
elements. Assign each encountered count vector a new local ID in
[0,R_t). This is an injective dictionary, not necessarily the
lexicographic combinatorial rank. The global key is the mixed-radix
sum of local IDs with strides product of preceding R_t. Arbitrary
precision host integers preserve every key even when the product
exceeds 64 bits. No assumption about uniform occupancy or product
reachability is used.

When a local ID is first expanded, calculate its exact multinomial
weight, private transition rank deltas, and every ordered shared
projection as an absolute rank contribution. Intern only the
encountered successors. Reuse this bank on all global keys containing
the same local ID. A private move adds one cached delta; a shared
move adds one contribution from each type. This preserves exactly
the quotient transitions and the number of applications (private
aliases already removed by the state-distance contract). Decode
the rank through its immutable local occupancy catalog, and lift
the original physical rows as before. Discard the transition and
lookup banks after completion. No whole Cartesian product or
unreached local alphabet is allocated. Live resource refusal retains
the original exact profile route. The tuple implementation remains
an independent reference.

## Physical orbit size without layer enumeration

The existing support-mask union proof counts occupancy representatives
and their outgoing applications. A fixed occupied subset A of k
local values has C(m-1,k-1) positive occupancy divisions among m
factors. It also has exactly

    sum_{j=0}^{k} (-1)^j C(k,j) (k-j)^m

ordered physical assignments, by inclusion-exclusion of missing
values. Multiply the local subset counts by this additional exact
weight, then propagate the physical count in the same mask-
intersection product DP. It counts each physical tuple exactly once
because each tuple determines its occupied subset and each subset's
mask is the set of feasible shared words. The union mask retains
one count regardless of how many words reach it. Exact physical
cardinality, quotient cardinality and outgoing applications are
independently checked against any completed layer route.

For disjoint coupled groups, multiply completed group counts and
sum their diameter bounds. Once the final group's finite support
certificate completes, retain whole-graph cardinality and a sound
eccentricity upper bound even if its layer contraction subsequently
refuses resources or expires. The public original graph evidence
flows through the existing coordinate-isomorphism binding into
the native memory-only orbit ceiling (only when representable by
the native ABI). A count alone is not a layer proof.

## Warm selection

On an exact same semantic graph digest, output contract, preset,
budget and analysis scope, a previous successful subroute can be
replayed without buying the already measured discarded race work.
Store actual successful subtype per independent group, exact count
and bound, and actual avoided time (profile work when the quotient
won, quotient work otherwise). Use one last compatible receipt.
Measure lookup and fresh live host availability. Require the
conservative observed storage requirement (maximum of cumulative
accounted allocations and observed headroom decrease); never infer
memory admission from mere total host capacity. This is a replay
proposal, not a transferred throughput claim or a physical peak
guarantee. All semantic certificates and current allocations are
reacquired. An actual memory refusal drops the failed warm route
and tries the other exact arm when appropriate; do not retry a
deadline or keep a stale failed replay. A successful direct replay
does not erase the original measured avoided-work evidence.

Exact count/diameter invariants from a prior complete result may
also be retained for this identical graph even if the new live
timing admission is refused. Never transfer elapsed times or
structure to a different graph or output contract.

## Evidence

- Paired direct exact quotient compilation on identical factors,
  old nested tuple vs lazy rank, 4/8/16/32 copies:
  0.00515 -> 0.00196 s, 0.0398 -> 0.0164 s,
  0.445 -> 0.114 s, 6.183 -> 1.644 s (single host run).
  All exact layer sizes and transition applications match.
  At 32 copies, 333234 quotient representatives, 2237862
  applications, 1124 actual local programs, 24-bit ambient rank.
  Old outer tuple alone stores three references; the new Python
  integer rank has a single compact integer object, but no
  physical memory-peak claim is made.
- Matched complete public API, old profile-only vs new adaptive
  rank quotient: at 16 copies 1.305 -> 0.417 s, at 32 copies
  13.103 -> 4.769 s. The previous selector regression on this
  32-copy matched control is eliminated. Exact 3,433,691,778,953,622,431,058,733,481,217
  physical states in 59 layers, checked against independent
  multiplicity oracle. No GPU execution or representative throughput
  claim for physical states that were never individually enumerated.
- The physical count support certificate uses 383 counted operations
  for the 8/16/32-copy examples, same 11 mask classes, and returns
  exact 44,726,337 / 1,855,841,298,759,297 /
  3,433,691,778,953,622,431,058,733,481,217 physical states.
  An explicit independent test stops the layer route after support
  proof, retains the exact original count and passes the graph-bound
  native environment ceiling.
- 200 arbitrary directed doubled factors independently check every
  state and layer; 400 arbitrary support banks independently
  enumerate occupancy vectors, weighted physical counts and
  outgoing applications. Exact rename and physical archive controls
  remain. Memory refusal and warm identity/contract/lower-admission
  cases verified. 32 regression tests passed, two known unrelated
  legacy route expectations remain deselected.
- Reproduce direct paired code with tests/profile_ranked_quotient_compare.py,
  full API with tests/profile_multiplicity_compare.py 8 16 32,
  and same-session replay with tests/profile_subroute_warm_compare.py.
- Actual same-session replay (no synthetic memory override):
  first call -> second call full API 0.310 -> 0.111 s (8 copies),
  0.757 -> 0.531 s (16), and 5.354 -> 3.049 s (32).
  All three second calls explicitly selected WARM_EXACT_SUBROUTE,
  with 0 paid race seconds and unchanged exact layer sizes. On
  the largest, direct quotient execution including its new local
  banks took 1.751 s, subroute total 1.755 s. No inference of
  identical CPU rates across runs; these are measured actual calls.
  The cold compared control has separate measured times above.

Next: exploit certified reachable local occupancy counts for a
tighter online rank/visited representation only when actual memory
or measured full-cost benefit justifies it. Broaden beyond the
factor-distance route to multi-chart native capacity and exact
GPU communication planning. Physical GPU throughput remains unverified.

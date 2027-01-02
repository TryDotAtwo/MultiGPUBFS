# Interchangeable-factor BFS and independent support-work certificate

## Exact quotient and lifting

The certified rooted local factor types preserve the directed private
edge set, the ordered shared maps and the initial local costs.
A permutation of physical factors of the same type preserves the
one-step directed graph (individual private labels can be permuted).
The physical root is fixed. Consequently distance from the root is
constant on each typewise permutation orbit. A quotient state holds
the local code multiplicities for each type. For each occupied code
a private edge changes one count to its admissible neighbor; for each
shared label every count is pushed by the corresponding local map.
Every such quotient edge has a lift from **every** representative
of its source orbit. Conversely every physical step projects to
one such edge or a loop. Thus quotient BFS distances are exact.

Weight a quotient vertex by the product of the typewise multinomial
coefficients. Each weighted layer counts all physical states, not
paths, and the complete quotient exhausts exactly the physical orbit.
Generate all lifts without duplicates by iterating the distinct
multiset permutations separately in each type and applying each
factor's certified inverse renaming and physical positions. The
iterator is nonrecursive in the number of copies. This does not
promise labelled shortest path counts or retain label aliases as
separate edges; it is the existing distance/state-set contract.

## Exact remaining quotient work from the full profile closure

For each retained shared word w after exact profile closure, let
S(w,t) be its finite local support in factor type t. A tuple can
execute w iff each type's occupied local values are in S(w,t).
The union across retained words is the exact reachable orbit:
every finite entry is an actual feasible private word, and the
profile dominance and cutoff retain a shortest witness for every
reachable tuple. Hence the quotient consists of the union of these
Cartesian occupancy boxes, including overlap only once.

Let A be the occupied subset of type t, of cardinality k, with
m interchangeable factors. There are C(m-1,k-1) positive integer
multiplicity vectors with this support. Each local value supplies
a bit mask of shared words for which it is feasible. DP over
subset cardinality and intersection masks computes counts of
subsets and their summed nonidentity private outdegrees; multiply
by the positive multiplicity count. Combine types by intersecting
masks, dropping zero, multiplying counts and summing the product
rule for outdegrees. This gives exactly both the total number of
reachable quotient representatives and the number of generated
quotient transitions (add each distinct shared program per vertex).
No global tuple or occupancy vector is enumerated in this proof.
The optional proof lease is derived from actual local-vector reads
and already paid quotient applications. A refused proof has no
effect on exactness. Independent quotient completion must match
a successful support certificate.

## Ordinary selection and resources

The existing profile closure and the new quotient share the same
certified type tables; no repeated discovery of local graphs.
When the two structurally admissible routes have no comparative
rates, dovetail actual elapsed time on this host: after real profile
work, pay for a resumable quotient burst up to the accumulated
profile-time credit, with one quotient vertex as indivisible unit.
Initialization, memory reads and actual paid bursts are included.
Up to one indivisible vertex and setup, equal-time dovetail bounds
extra active work relative to the observed other arm; no unqualified
wall-clock competitive claim when time/memory contention changes
rates. A completed proof wins, not a partially sampled histogram.

After the exact support certificate, observed completed quotient
vertex rates give remaining-work estimates. Current profile stage
observed pair costs price its already forced remaining pairs (no
credit for unknown future stages). If observed ranges separate,
prioritize the cheaper route within that stage's priced time.
Otherwise the observational bootstrap linear-loss mean is actual
measured seconds per completed unit, conditional on comparable
remaining work; no fabricated probabilities. When the mean favors
the quotient, a bounded priority burst may run for at most the
price of the forced profile work, subject to the real outer
deadline. If it does not complete, retain progress, report the
paid inconclusive attempt, and resume the exact race. At most one
priority decision per contraction stage; a new stage has new
profile workload observations. No timing is transferred between
arbitrary graph/hardware configurations.

Both arms use live host storage checks and the existing external
deadline. Optional quotient memory refusal drops the alternative.
If the concurrently retained alternative causes a profile memory
refusal, release it and retry the original exact profile route only
then; never retry expired deadlines. The existing public API records
the selected subtype, exact representative and application counts,
actual paid race time, and forecasts separately. State sets and
archives have the same public physical layout.

## Verification

- 200 arbitrary directed doubled finite factors, all exact states
  and all layers compared to independent explicit BFS; 400 arbitrary
  support banks independently enumerated occupancy vectors and
  outgoing arc counts, including duplicates/loops, mixed alphabet
  sizes and intersections. Exact support proof on actual profile
  closure: 300 representatives and 1670 applications confirmed by
  full quotient. Both quotient refusal and concurrent memory
  pressure retry tested.
- Existing exact profile-specific controls run the unchanged
  profile arm to keep the original proof tests meaningful. Public
  auto route-specific assertions now require either the previous
  exact profile receipt or a checked multiplicity receipt with the
  independently known quotient cardinality; all original layer/
  archive equalities remain. 29 regression tests passed; final five
  focused tests passed after adding the separate retry test. Two
  unrelated, previously reproduced legacy selection assertions
  remain deselected, not silently changed.
- Actual public API on the physical word-matrix example, selected
  from a prior independent control for exhibiting scalability,
  not for a runtime decision rule. 8/16/32 copies, 64/128/256
  physical coordinates. Exact physical states 44,726,337 /
  1,855,841,298,759,297 /
  3,433,691,778,953,622,431,058,733,481,217, in 19/32/59 layers.
  Independent full multiplicity oracle confirms each layer. New
  support proof obtains exactly 2430/26010/333234 quotient
  representatives and 14814/168470/2237862 applications with
  only 363 counted mask/DP operations in each instance, versus
  ambient quotient counts 18225/397953/10385793. Full public API
  selected multiplicity each time, actual combined times 0.225/
  1.159/17.550 seconds in one run. The selected priority decisions
  used measured means, not the much wider empirical extrema.
  These are CPU exact count-only API times, not GPU traversal,
  device memory, or physical states individually enumerated.
- Reproduction: tests/profile_dominance_matrix.py 8 16 32 and
  tests/profile_multiplicity_compare.py for a matched auto/old
  profile comparison. No universal speed claim.

## Next directions

Use the exact support union to certify physical orbit sizes by
replacing positive occupancy counts with exact surjection counts;
possibly evaluate counts directly before layer work. Investigate
a faster sparse associative histogram contraction alternative and
record compatible observed subroute completion times for later
same-contract calls, so proven repeats need not pay a fresh race.
Keep the uncompromised exact fallback and resource/output contracts.

Paired public API control with identical graph and output contract,
old profile arm retained vs ordinary adaptive race: 8 copies
0.340 -> 0.193 s, 16 copies 1.311 -> 1.063 s, 32 copies
12.861 -> 14.653 s. The last case is a regression in the current
race, despite the standalone quotient being cheaper; selection
overhead consumes the gain. Retain both exact algorithms. The
next optimization must improve selection with actual observed
completion costs rather than claim universal acceleration.

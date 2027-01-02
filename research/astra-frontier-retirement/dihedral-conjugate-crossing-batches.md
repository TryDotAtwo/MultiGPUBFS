# Exact reuse of equal conjugate phase crossings

Let w be the canonical dihedral word, and let H(s)=a+epsilon*s
be its physical phase. Then x(i)=w(H^{-1}(i)). For a generator
row g, x'(i)=w(H^{-1}g(i)). Normalize the actual source-map row:

  u = H^{-1} g H.

The physical target is H applied to y=w∘u. If two original
(phase,label) pairs have the same entire normalized row u, the
normalized target word, canonical destination ring and relative
target frame K are identical. Given one actual target frame H',
K=H^{-1}H'. Every other active source frame J gives target J K.
This holds for noncommuting labels, arbitrary off-ring permutations,
and the distinct or repeated-symbol canonical chart. It is exact
set equality, not a group-size or coordinate-name heuristic.

The host compares full actual normalized permutations. Each exact
class is a circular list of original phase/label IDs (at most 544
pairs under the existing native ABI). On each actual ring frontier
mask, only the least active pair in a class evaluates the rank; inactive
members confer no reuse. Compose and union the corresponding destination
phase mask. A local destination is admitted once; the existing remote
ABI continues to route individual vertex IDs and its original queue
bound. The 1096-byte immutable device descriptor is separately charged
to every rank. Ordinary execution without the table is retained.
No grouping is attempted for the not-yet-independently-verified
blocked chart.

Offer one matched grouping contrast at the same arena/owner boundaries
when actual descriptor memory fits, the loaded ABI supports it, and
the actual rows have potentially coactive equality classes.
If the distinct orbit has only odd nonidentity generators, BFS
distance parity is a proved root permutation grading. Conjugate
pairs of opposite source-frame parity cannot be active together.
Group by both normalized action and parity to reject an entirely
noncoactive optional contrast (not any exact execution path).
The explicit MGBFS_ORBIT_CONJUGATE_BATCH override is honored.
Native returns actual compiled pair/group counts; match the receipt,
not an inferred enabled label. Do not treat latent groups as a
physical throughput estimate.

## Independent verification and M2 applicability

- C++ oracle on arbitrary randomized full permutation rows, multisets,
  deliberate alias rows, varying active phase masks including fully
  active rings: 365,910 labelled physical crossings and 190,583 rank
  evaluations, exact destination sets. After removing duplicate labelled
  rows independently: 254,323 crossings, same 190,583 rank evaluations,
  same 251,944 total distinct output targets over the controls.
  This is exact CPU geometry, not a GPU time measurement.
- One actual cyclic adjacent crossing has N groups of size two among
  2N phases. A full active phase mask admits exactly N rank evaluations:
  N=14 gives 28→14, N=15 gives 30→15. A real BFS may rarely have
  both members active. Exact full CPU layer controls on the existing
  M2 benchmark graphs establish that distinction:

| n,k | states | layers | crossings, prior / grouped |
|---|---:|---:|---:|
|7,1|5040|23|5040 / 5040|
|7,2|2520|21|2520 / 2429|
|8,1|40320|31|40320 / 38925|
|9,2|181440|39|181440 / 178535|

  Thus no claim of major acceleration for M2: 0–3.61% actual crossing
  count reduction in these small full graphs. The distinct odd-label
  M2(7,1) and M2(15,1) automatically decline the useless contrast by
  parity proof. Mixed-parity or multiset cases remain exact candidates
  for measured selection, not mandated optimizations.

- 82 orbit/selector and 33 local/cluster selection controls passed,
  including exact memory admission, stale ABI, wrong actual receipt,
  capability/explicit overrides, grading and nonapplicable blocked
  chart. Standalone C++ test included in native-contract workflow.
- Native CUDA library compiled and linked (sm86), Rust CLI built,
  loaded key-info dihedral_conjugate_batch_v1=true. On synthetic
  inventories for one/two/three/five ranks the actual M2(14,1)
  selector offered the same owner boundaries and 1096 extra bytes
  per rank; M2(15,4) offered 30→15 latent groups on five ranks.
  M2(7,1) and M2(15,1) correctly refused grouping. No actual device
  allocation or GPU run; native live execution speed UNVERIFIED.
  CUDA SHA256 a7a26887757b9989ab958e13402ca22145842bfc99bf6b63d728599725f12387,
  CLI SHA256 ce36a3e7c637f1c8919668ee6ff0d6e977ed73e7e4969b7b999f555cb901d2ee.

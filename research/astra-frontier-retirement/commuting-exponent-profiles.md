# Exponent profiles for finite commuting actions (Jan 1, 22:37 UTC)

## Decision and general proof

Goal check at 22:33 UTC: the active task remains the adaptive exact
MultiGPUBFS selector for ordinary CayleyPy/open_session, single-host and
cluster. The previous two wake intervals added native Batch history
retirement and exact transition pruning. A direct independent component
can still consist of exponentially many physical vertices; avoid
materializing them if its action structure permits a smaller exact count.

Let g_1,...,g_k be total deterministic, pairwise commuting maps of a finite
product of closed local domains, root r. For each g choose the *first*
exponent of each distinct g^a(r), up to the first repeat. If g^a(r)=g^b(r)
with a<b, this equality survives application of any other label word,
because all maps commute. It also survives any positive power of g.
Thus every reachable tuple has a shortest representative with exponents
drawn from the finite prefix of distinct root powers, in fixed label order.
This works for arbitrary noninvertible maps, not just cyclic groups. The
length is the sum of the exponents. It does not count labeled words.

A factor acted on by exactly one distinct map g has an exclusive output
determined solely by its exponent. Factors touched by several maps form
the shared interface. For each g partition its finite exponent prefix by
its tuple of exclusive physical outputs. Fix an assignment u to the
exclusive outputs of the first i labels. Maintain the function
P_u(s) = min total exponent cost reaching shared state s with assignment u.
For the next map g and exclusive output v, the exact extension is

    P_(u,v)(t) = min_{s,a: g_shared^a(s)=t, exclusive_g(a)=v} (P_u(s)+a).

Absent entries are infinity. Distinct surviving private assignments are
distinct physical state tuples, including if their finite profiles coincide.
Min-plus commutes with addition of a scalar offset. Merge identical
normalized sparse profiles, retaining an exact histogram of offsets and
the physical assignment backlinks. The final distance histogram is the sum
of each profile's finite entries shifted by each offset, multiplied by the
number of assignments with that offset. Backtracking through the exact
links reconstructs original physical states without duplicates. Fixed
factors remain at root. The proof is independent of commutative group
classification and of the sizes of the factors; no assertion of polynomial
complexity for arbitrary shared interfaces/profile families.

## Admission and costing

Existing immutable map alias classes give a partial exact commutation
certificate with no pairwise composition purchases. For distinct shared
maps not certified by aliases, their actual finite local compositions
must agree on every closed local input. Let Q be the product over labels
of the largest actual reachable exclusive-factor orbit size for that
label (empty maximum 1). Every combination of those private coordinates
is reachable even before commutation is proved: concatenate one selected
power of each label; other labels cannot change its exclusive coordinate.
Thus the joined explicit solver must generate >=Q-1 distinct nonroot
tuples, at least (Q-1) times the factor count local map reads under its
actual tuple-generator contract. Compare that lower bound to the
conservative upper bound 4 * number of unresolved unordered pairs *
sum of closed local domain sizes for the composition's integer map reads.
This is a transparent work allowance, not a time prediction or proof the
DP will pay its full cost. When the extra composition work is not admitted,
retain the prior exact route, not a claim of noncommutation. If admitted,
reuse the alias evidence and refuse on any failed composition. Time and
memory still use the existing query lease and actual host inventories;
the DP prices forced pending profile transitions from the observed stage.
No full global orbit is hypothesized small. The rule does not compete
with interpolation, more general group theory or GPU kernel bounds by
pretending to have observations from them.

The route is integrated where the existing pure synchronized component
would otherwise need explicit joined closure. One connected pure
synchronized graph may now be compressed instead of declined where it
has exclusive factors and verified commutation. Before local enumeration,
distinct complete root images witness distinct effective labels; repeated
identical root images cannot rule out an exclusive factor after the
state-distance-only duplicate-map collapse. A single connected graph
with every factor witnessed by two different effective labels and every
label shared has neither this exclusive interface nor the prior private
move or disjoint-component compression. Other structural methods and
ordinary exact fallback still apply. Path counts and arbitrary label
lineage are unchanged; this route handles distinct-state distances and
the original-state archive. Public reports distinguish explicit label
applications from exponent-profile transitions.

## Evidence

Paired full ordinary API with the exact previous compiler blob
c3eb948b2e40d284a1058cbc35680457a1fca049 from d68b57f (the other API code
unchanged except equivalent new zero counter). Synchronized reset/sign
group plus disjoint two-state group, 20 active labels; all 22 layers match.
Parent 2,097,170 label applications in the large component, 9.213965 s,
332212 KiB peak RSS. Final new 174 profile transitions, 0.130223 s,
30240 KiB RSS. 2,097,154 total physical states. ~70.75x end-to-end CPU,
~10.99x peak reduction on this control. Not generic transfer to other
hardware or graphs. Small 5-label control showed prior .133s vs initial
new .218s; fixed preparation is not always repaid. Intermediate 12 and
16-label rows showed .211→.203s and .856→.146s; no global speed claim.

Previously declined connected all-shared noninvertible graph, 64 labels:
18,446,744,073,709,551,617 distinct states, 65 layers, 2 normalized
profiles max, 570 exponent transitions; .39348s full API on CPU,
35808 KiB process RSS. Independently exact binomial counts plus one extra
state at depth 2. No vertex enumeration or GPU bandwidth claim.

Separate shared multiplication by 2 and 4 modulo 7 with 24 private sign
coordinates: 50,331,648 states, 27 exact layers, three profiles max,
1230 transitions, .07628s full API. Two genuine *distinct* commuting
shared map classes required a full certified composition, not alias
recognition. Independent count at depth d is C(n,d)+2C(n,d-2) because
a double application of one of the two label types reaches either nonzero
shared rotation while preserving signs. Additional n=12 full physical
oracle matched exactly; n=14 redundant full oracle was deliberately stopped.

240 deterministic finite total-map power families exercise arbitrary
noninvertible tails, cycles, multiple shared factors, potentially missing
exclusive classes, finite sparse profiles and archive decoding. Every
admitted construction compares all physical layer sets to independent BFS.
A noncommuting shared map case is refused even when the composition
allowance is large. Duplicate labels and public archive are exercised.
No GPU is attached; no new GPU rental or unverified throughput claim.

## Hourly principles audit (22:33–22:37 UTC)

1. Generality: physical monotonic return radius for all total permutation
   labels, Batch whole-page exact directory/snapshot proof, arbitrary
   deterministic commutation and root powers, no graph-name/architecture
   dispatch. Finite-factor hypotheses are conditions for these particular
   proofs, not impossibility claims about other graphs. No modification of
   the original path/multiplicity contract.
2. Structure and adaptive API: independent group enumeration replaced with
   min-plus interfaces when available; native return and future-image
   retirement remain hard-pressure verified options; actual physical peers,
   capabilities, memory and unmodified fallback retained. No GPU-specific
   timing or a new global fixed threshold.
3. Selection: the existing adaptive portfolio/lease remains in charge,
   exact per-peer evidence and relaxed bounds price native alternatives.
   Newly derived work allowance uses actual closed map counts and explicit
   joined lower bound; no prior probability or speed inferred. The
   small-case regression is kept visible, not dismissed as a universal win.
   No new paid experiment: balance and physical device acceptance unresolved.
4. Every new cutoff follows exact support, root equality, actual map
   reads or live resources. All soundness reasoning is separate from
   finite CPU observations and compiled-only native evidence. Native
   acceptance on 1/2/3/5 GPUs and full local/cluster performance remains
   open. Continue distinct ideas (structural interfaces, memory lifetime,
   native placement/traffic). User's previous SNN work remains paused.

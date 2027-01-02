# Exact target paths and labelled windows in synchronized invariant factors

## General construction

For any exact finite synchronized product of local labelled maps, a
label is private if its map is nonidentity on exactly one factor, shared
if on more than one, and otherwise an identity. Coalesce equal joint
maps only for evaluation; all original IDs remain in output.

For a fixed ordered shared subsequence w, let p_i(x) be the smallest
number of private labels on factor i that reach local x from its root
with exactly this shared subsequence, with arbitrary private words
before, between, and after the shared steps. Begin with private shortest
closure of the root. Appending a shared label applies a min over
*all* preimages under the local deterministic map, followed by another
private closure. Noninvertible local maps are admitted.

The exact shortest length to a target tuple t among words having w is
|w|+sum_i p_i(t_i). Projecting any global word to its local private
segments proves the lower bound; concatenating local private segments
between each common shared step attains it. This is a min-plus
representation of the original finite directed graph, not a change
of distance metric.

Search the common shared subsequences by profile equality and exact
pointwise total-cost dominance (the existing profile dominance
certificate). Replacing a dominated prefix by its better representative
preserves every continuation under monotone min-plus maps. The
product of local reachable counts minus one is an unconditional upper
bound on a shortest simple global walk, not a claim of Cartesian
reachability. Any found target tightens this cap, while preserving
equal-length earlier target ID ties. Values exceeding the residual cap
even after allowing all other factors their minima can be omitted:
those minima never decrease in later private-closed shared steps.
If the finite profile proof exhausts the cap without a target,
unreachability is exact. A resource/deadline refusal is distinct.

Recover only the winning shared history. For each factor solve a
0-1 shortest path on (shared phase,local vertex), private transitions
cost 1 and the next required shared transition cost 0. Its private
words are assembled in order by phase around the original shared
labels. Independently replay all labelled maps and then the public
original graph witness.

## Full windows

For a target, form reverse profiles of minimum private costs to that
target. Prepending a shared label pulls back a whole cost vector
through that label's local map, then closes over reverse private edges
(all preimages, not an arbitrary inverse). Exact equality, dominance
and the requested maximum total length bound the reverse proof.
For any local tuple x and remaining length L at most that bound,
checking whether a retained profile has total cost <= L is equivalent
to the existence of some suffix of length at most L. During labelled
word enumeration apply this as a necessary suffix bound, then test
the exact target at the requested terminal length. It is not an
exact-length oracle, so some pruned-tree work can remain. Equal-map
aliases and identity labels are separately emitted. No shortest-word
reordering is used to enumerate windows. Output is streamed into the
normal path writer and respects its path/output/deadline contracts.
There is no claim of precomputed exact word count.

The invariant direct-sum chart is reused from traversal; acquire a
rectangular modular solve only for actual target queries. Solve for
the unique summand contributions, reconstruct every original target,
including previously omitted nonunit columns, and check local
reachability. The synchronized profile proof is still required,
since independently reachable local states need not be jointly
reachable. Count/archive mode does not buy target inverse, parent or
reverse path structures.

## Selection and evidence

The ordinary path API retains cheaper independent paths first. A
shared invariant chart with overlapping physical supports and an actual
noncommuting private/shared local-map witness is preferred to a
potentially large physical synchronized proposal. When private and
shared maps commute, the older exact commutation quotient can
normalize their interleaving and produce exact word counts; preserve
that route first, as for pure shared/physical-only cases. The unrestricted invariant
proposal after its refusal. All checks use actual source, resources
and current lease, no graph/GPU identifiers or invented probabilities.

- All 294 candidate targets across six directed dense residue
  controls (q=3,4,5,6,8,12) agree with exact original BFS, including
  actual word replay. A pure shared singular control separately
  confirms unreachable joint targets despite local reachability.
- 100 random arbitrary finite-map systems (not limited to affine
  maps) compare multi-target nearest with exact Cartesian BFS and
  each tested reverse feasibility pair (state, remaining length)
  with independent full reverse distance. This controls the
  min-plus dominance and length cap, including noninvertible maps.
- Complete small labelled windows match independent word enumeration,
  including aliases, loops, root target, unreachable physical
  target, and public nearest and window output. Nonunit column
  projection and an inconsistent target verified; max_paths=1
  returns exactly one valid path with INCOMPLETE status.
- Dense 24-dimensional q=7 orbit has 7^24 states. One target of
  exact distance 42: ordinary public nearest completes with two
  forward profiles, 0.8720 s in an isolated development run and
  1.5557 s in the final concurrent test run. Window (extra=1,
  max_paths=1) returns one exact minimum-length word, three reverse
  profiles and explicit INCOMPLETE, 1.9420 s concurrent wall time.
  Independent distance formula from original moves; not a global
  traversal or physical GPU throughput result.
- Final focused 25 passed (14 new path + 11 invariant traversal).
  The larger independent path regression is recorded separately.
  No paid resource, user computer or GPU execution.

The 60-test independent path regression initially exposed a selector
regression: an existing commuting irreversible quotient with exact
word counts was displaced by the new streaming route. The early
priority now requires an independently witnessed noncommuting
private/shared local-map pair, rather than merely overlapping
coordinates and private labels. The old exact-count path is selected
again. All 14 new path tests and this formerly failing public
regression pass in the final targeted run; the other 59 passed
before this priority adjustment. Final isolated nearest and first
window row wall observations were 0.8554 and 0.8625 seconds,
respectively; the window remains explicitly incomplete under its
one-path limit. No claim that the entire repository test suite passes.

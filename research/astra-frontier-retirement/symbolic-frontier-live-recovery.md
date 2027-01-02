# Exact symbolic frontier recovery under live storage refusal

A reduced product decision-diagram node is the disjoint union of
value/suffix edges. For a coordinatewise deterministic action, a suffix
of identity maps preserves its input node exactly. A suffix of constant
maps sends any nonempty input to the same singleton suffix; cache that
singleton independently of the incoming node. Neither claim relies
on commutation or invertibility. Build only properties that can survive
the next actual local map, and charge their concrete input scans.

When all edges of a node share one child, that node is a Cartesian
cylinder A x S. Its image is local(A) x suffix(S), including
noninjective local actions. Apply the suffix once; if A is the entire
local domain, reuse the exact local image set. If local(A)=A and the
suffix is unchanged, reuse the original node. Keep the ordinary
collision union for general nonuniform edges. Account for the extra
certificates and image-cache storage.

An exact BFS step is committed only when both the new frontier and
updated visited set have been constructed. On an actual ProofStorage
refusal during acquisition, discard only acquisition caches and mark
all previously committed layer roots plus visited. Every parent ID
is strictly larger than its children, so descending ID marking needs
one byte per node and no duplicated live diagram. Drop unreachable
payloads, keeping stable surviving IDs; uncommitted tail IDs may
be truncated. Retry this same layer once after actual reclamation,
without double-counting explicit frontier geometry. All work from
the refused attempt and reclamation remains charged. If no recovery
is possible or the second attempt refuses, let the ordinary exact
portfolio proceed. No new budget threshold, iteration target, or
hardware speed claim is introduced.

Tests independently compare arbitrary total-map set operations,
noninjective cylinders, identity/constant suffixes, retention of
committed roots, and exact recovery after a controlled one-time
storage refusal. A synthetic workspace limit was derived from the
measured retained-object footprint at the middle of an unconstrained
walk, not used to choose the production algorithm. On a 32-bit-plus-
shared-trit noncommuting product, under the same 18,565,152-byte
object-accounting ceiling, disabling recovery stopped after 17 layers;
enabling it finished all 33 layers and 8,589,934,593 states, reclaiming
37,976 obsolete nodes. Final accounted footprint 8,758,112 bytes.
This is an exact constrained-memory model, not measured RSS or GPU
memory. The unconstrained direct CPU matched old/new all layers:
1.972 s versus 1.839 s in one paired control (not a general timing
claim); the main gain is admission under workspace pressure.

Final focused tests: 7 passed, including the synthetic budget and
complete mathematical layer oracle. Two public large-matrix and
permutation archive regressions passed before the final conservative
metadata-byte accounting adjustment. Eight final nearest/word-window
regressions passed. No physical GPU experiments.

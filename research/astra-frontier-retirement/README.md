# Exact directed BFS with incoming-edge credits

## Scope and decision

Continue the active MultiGPUBFS goal from `7388a4a834fa8aaa5fce5f80703f738a7a2e5a93`. Existing `generic_rolling.cuh` holds three immutable banks; `generic_distributed_native.rs` admits them only under inverse closure. This excludes directed actions even when their actual active history is small. The idea below is a candidate for the automatic portfolio, not a replacement for the existing exact path or an assertion of new GPU performance.

Three independent routes remain open: (i) certified stabilizer-orbit compression / change of representation, (ii) incoming-edge credit forgetting, (iii) cold-call cost bounds for inspecting structure versus executing the graph. The second route has a directly checkable correctness argument and a potential orders-of-magnitude reduction in sparse history. It does not require searching for inverse words. It must compete with existing inverse-closed rolling, bitmaps, analytic counts, and full-history hash; price implementation, per-edge counting, memory and communication. Reject no other plan solely because this route was recognized. A failed or unaffordable indegree certificate leaves the general fallback.

## Theorem

Let G=(V,E) be a finite directed multigraph with unit edges, starting at s. A labeled edge occurrence is counted separately, including parallel edges and loops. Assume a certified finite bound U(v) >= indeg_G(v) is available for each reached vertex, and each edge occurrence from an expanded source is delivered exactly once to its destination owner. A layer is committed only after every occurrence from the current frontier has been processed and new vertices enumerated.

For every discovered vertex v keep a credit counter c(v), initially U(v), decremented once per delivered incoming edge occurrence, starting with the first arrival. Keep explicit frontier storage independently of the duplicate detector. At the end of a completed layer delete a detector key if c(v)=0. If a previously nonexistent detector key arrives, insert it and emit it once into the next frontier; check equality, not just hashes. The seed is emitted separately, with credit U(s). Partial layers are never published as completed.

**Claim:** This computes exactly the ordinary breadth-first distance layers, terminating on all finite graphs, with arbitrary edge multiplicity and directedness. It does not require inverse closure or a global bound on reverse distances.

**Proof:** Maintain the invariant: every discovered vertex lacking a detector key has already received at least U(v) distinct inbound occurrences (or had certified zero indegree) at retirement. Because U(v) bounds the total number of inbound occurrences, no as-yet-unexpanded reachable source can generate an edge occurrence to such a key. Inductively, each arriving occurrence either targets a still-recorded vertex (already discovered), or an undiscovered vertex (a genuinely first arrival). First arrivals during depth d are precisely vertices of distance d+1, by the usual BFS argument; the first claimant emits a single frontier record, and all later arrivals consume credit without emitting. After draining the layer, retiring the zero-credit entries preserves the invariant. Frontier storage is independent, so a newly discovered vertex whose incoming credit is exhausted is still expanded once. No later arrival can trigger reinsertion of a retired vertex. Since the finite reachable set is discovered once, the algorithm terminates. A conservative U(v)>indeg can leave keys forever, but cannot make the result wrong. QED.

For total bijective actions g_1,...,g_k on the physical state domain (permutation action or certified invertible matrices over the actual ring), every vertex has exactly k incoming labeled edges: the unique source g_i^{-1}(v) for each i. Thus U(v)=k, determined from the graph contract without enumerating the state domain or computing inverse words. In a finite orbit of bijections, all those predecessors are reachable from s (inverse is a positive power), so all credits eventually drain. General non-injective actions need a separately proved bound; never assume k from outdegree.

## Live memory and selection

After a completed depth d let X_d be expanded vertices and B_d discovered vertices. For exact indegrees and committed delivery the retained keys are precisely

  { v in B_d : some edge u -> v has u outside X_d }.

This is the incoming cut boundary, not the number of past layers. The new frontier remains separate. During the next layer the detector transiently includes new keys before retirement. If the bound is loose, add the residual keys whose credits cannot reach zero. A counter can use ceil(log2(U(v)+1)) bits, or a checked wider counter. This is a bound on representation bits, not a measured GPU footprint. At an uncommitted boundary, charge arena, key/slot metadata, stale/tombstone handling, queues, compaction and current/next frontier copies, as well as the counter itself. A long directed cycle with all generators equal needs at most two keys at transient layer boundaries even though a full history grows with |V|. This is a witness of possibility, not an eligibility condition or extrapolated performance.

An alternate certified reverse-word bound r_i for label i gives d(g_i u) >= d(u)-r_i. Thus retaining the latest max_i(r_i)+1 discovered layers plus the next layer is exact. It is a different candidate; credit retirement handles all certified bijective labels without computing r_i, and can retain fewer or more keys than the three-bank planar implementation. Neither implies a universal speed advantage. Complete independent analytic counts remain first-class.

## GPU mapping / unresolved interfaces

The current duplicate branch in `cuda/generic_rolling.cuh` merely ignores a repeated child. This route must instead count that occurrence, including the first claim, with exact equality and no concurrent exposure of uninitialized row counters. Retire only after all routes have drained, the layer transaction is committed, and any required output has been emitted. Use owner-local aggregation of occurrences with integer multiplicity only if it preserves every original edge occurrence. Existing duplicate suppression or retries must not silently discard or recount credits; where exactly-once/multiplicity is unproved, the candidate is not admitted. Never infer safety from approximate hashes or sampled transitions.

Initial native target: counts-only traversal, supported certified bijective actions, owner route retaining integer arrival multiplicities. Archive/output mode needs its own preservation proof. Window path enumeration is not covered. Compare measured per-edge overhead and peak live memory with the current full-history and rolling alternatives; no device-specific thresholds. A full native implementation requires the checked allocator, native receipt, capability and actual same-contract comparison through open_session.

## Controls and prior art

A separate JavaScript reference control run in a hosted execution cell compared exact layer sets for all 263,714 pairs of simple directed graphs (including loops) with starts on 1 to 4 vertices, plus a 1,000-state directed cycle with two parallel edges per vertex. All 263,715 cases agreed with append-only BFS. The cycle's transient peak was 2 detector keys versus 1,000 retained append-only; frontier, counters, storage metadata and runtime are not included in that comparison. This is model-level evidence, not a native GPU/CI result. The proof covers arbitrary finite directed multigraphs and conservative indegree bounds, not only the enumerated controls.

Korf et al., *Frontier Search*, JACM 52(5), 2005, discusses avoiding closed-state storage and preventing directed leakage using predecessor/dummy states (https://ai.dmi.unibas.ch/research/reading_group/korf-etal-jacm2005.pdf). The broad idea of history forgetting is known; the question here is whether owner-local arrival accounting without inverse enumeration is worth adding to this particular exact adaptive GPU engine. Do not claim novelty of the underlying frontier-search idea.

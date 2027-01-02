# Exact target-conditioned fibers when quotient signatures collide

2027-01-02 UTC. This extends the earlier injective quotient path proof to the opposite case: none of the individual quotient signatures need be injective, and even irreversible component maps may have overlapping physical effects.

## General argument

Disjoint alphabets commute across components. Enumerate the actual complete root-local orbit U_i of each alphabet. Its quotient signature q_i, as in the preceding construction, is invariant under all other alphabets. For a particular physical target t, the necessary set of endpoints for component i is the full bucket B_i(t) = {u in U_i : q_i(u) = q_i(t)}.

If two words of alphabet i give the same endpoint at the root, their effects also agree on every partial physical state reached solely through other alphabets: commute the other word before or after either representative. Consequently one shortest representative for each candidate endpoint suffices for exact nearest distance, without bijectivity or a free product assumption.

Dynamic programming begins at the actual root. For each component, apply all representatives in B_i(t) to every retained actual partial physical state. Keep the minimum accumulated sum of local distances for each **equal physical state** and a predecessor. At the last component, retain exactly the physical target t. This recurrence covers every reachable word in its component decomposition, and every retained path is a composition of original labels. The minimum is exact. Unlike the previous injective factorization, different component tuples may give the same target; the algorithm does not incorrectly multiply their cardinalities or assume distinct paths. Shortest root-local prefix trees share the replay of all required ancestors at each actual partial physical state.

The order can be changed by actual bucket cardinality, because cross commutation holds. A target lower bound is the sum of the minimum local distances in its buckets; skip it only if this bound and its index cannot beat an already certified nearest target. Distinct candidates with identical quotient code are never merged merely by code. Only equal complete physical partial states are merged. A failed or unaffordable candidate goes through the existing exact fallback.

## Evidence

- Eighteen fully shared alphabets, each internally noncommuting with a local S3 component and a common C3 coordinate. Each has an 18-state root orbit. All 18 quotient signatures collide; each needed target bucket contains 3 representatives. The full reachable graph has 3*6^18 = 304,679,870,005,248 states (verified group product from each local orbit and common coordinate). Complete exact path proof kept at most 3 partial physical states, not 3^18 candidate tuples; 156 representative transitions and 364 shared parent-tree replay steps, 71,688 accounted geometry. The ordinary public permutation call emitted a shortest 36-label witness in 0.115 s CPU (one observed run, not GPU).
- Twenty multi-target comparisons against an independently enumerated small full physical orbit included inconsistent common coordinate targets. Distances and target priority agree exactly. Ten further complete-orbit comparisons use noninvertible shared resets, all quotient signatures collide, and a positive two-step witness is needed to reach a target with the same private coordinates as the root. No inverse cancellation was used.
- Existing injective-path, partial extraction, and window proof results remain unchanged. The new many-to-one route currently serves nearest; a window needs to retain all labelled local endpoint/length multiplicities and the full predecessor graph, not just a minimum. That is the next independent extension.

## Selection boundary

The actual quotient certificate and partial collided orbit prefix are reused rather than bought twice. The existing bounded recovery work lease and actual memory/time checks apply to completion and the target-conditioned DP. This does not predict a universal speedup; the number of distinct physical partial states can be large. Exact cross-commutation proof and fallback are retained. GPU acceptance is not claimed.

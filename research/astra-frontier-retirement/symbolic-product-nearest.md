# Exact target stop and shortest original-label witness from symbolic frontiers

2027-01-02 UTC. The finite product-map decision diagram BFS now also proves indexed nearest targets for noncommuting actions. The complete reachable orbit is not required.

## Algorithm and proof

Use the same exact MDD layer sets and adaptive acquisition as complete BFS. Check only actual projected target tuples: root and one-step targets are recognized directly from the original map images, which are reused if symbolic acquisition continues. After every exact next layer, test membership of requested target codes in index order. The first layer with any target has globally minimal directed distance, and earliest index resolves ties. If every layer is exhausted before any hit, the target set is unreachable. An unfinished/uneconomical proof always declines, never asserts absence.

To reconstruct a shortest word, for each previous layer F_{d-1}, the current actual tuple y and each original effective label g, restrict every outgoing local decision-diagram edge v to the condition g_f(v)=y_f. Descend through actual child suffix nodes; memoize failed nodes for the fixed label and target suffix, so overlapping preimages need not be enumerated. One complete accepted suffix is an actual predecessor x in F_{d-1}. The layer definition guarantees that one original label succeeds. Repeat until the root. Reversing the labels gives a path of exactly d original edges. Equal unit-cost maps may use one original ID; no synthetic inverse edge is emitted. The public writer independently replays the whole selected path against the actual graph.

The ordinary target-constrained separator, quotient, split and rectangle plans remain available. When no commuting or reverse rectangle certificate is applicable, the exact symbolic candidate uses the same local factor tables; on an optional split/rectangle lease refusal, it can also attempt the symbolic proof. Actual earlier proposal time is recorded. For distance >=2, its total charged geometry (including projection and the actual witness reconstruction) must be below the known ordinary forward expansion geometry only through depth d-1. It is not justified with an unneeded complete graph estimate. This comparison is not a wall-time bound versus arbitrary bidirectional search. Root and one-step checks are direct and need no structural proof.

## Evidence

- Eighteen physically fully shared noncommuting reversible alphabets, with actual common S3 component. Ordinary public permutation nearest including duplicate labels and identity: distance 18, one original-labelled path independently replayed. Reachable graph 786,432 states; the final layer is not expanded, 323,425 symbolic geometry vs 254,802,996 actual ordinary forward map-read geometry to the target. Actual complete CPU call 2.95 s; direct compiler about 0.56 s. No GPU speed claim.
- Independent complete physical oracle on the 3,072-vertex nonabelian graph and 65,537-vertex irreversible-reset graph: exact nearest indexed target and valid word for admitted multi-target requests; explicit inconsistent target absence separately certified. Declines are not treated as absence.
- Early target control stops before the complete reachable domain. Existing exact full-layer MDD and archive tests also apply to this shared traversal acquisition.

Next major extension: exact bounded labelled-word counts on this diagram. Use weighted suffix functions with nonnegative integer values; applying an original map sums multiplicities over all collided preimages and each original equal-labelled action adds its own contribution. This is deliberately different from set union. Keep original endpoint and length semantics, use output caps lazily, and admit only on actual measured work and memory.

# A rooted cardinality proof is a native memory ceiling, not a changed graph

2027-01-02. On the retained native representation of a certified rooted
orbit, previously only the Python selector could see its exact cardinality.
The old native allocation used the coordinate hull bound even when a tighter
exact bound was already available. This repeats a cost across all ranks.

## General rule and contract

Let the rooted reachable set be S and let O_i be any exact owner partition.
Then |S intersect O_i| <= |S|, for every i and for any number or placement of
ranks, independent of skew. The same bound holds for all intermediate
frontiers and visited sets. A certified finite cardinality within u64 can
therefore intersect a per-rank native allocation ceiling without changing
the BFS, the source graph, labels, root, or public archive. A tighter
explicit native graph hint takes precedence; no division by world size is
used as a sufficient allocation bound.

Carry the existing coordinator proof, bound to the current physical
graph digest, into native planning through MGBFS_CERTIFIED_ORBIT_BOUND.
Both local and external coordinator paths remove stale ambient settings,
validate the exact positive integer and semantic digest, and rebind after
an accepted certified projection; missing/unrepresentable bindings produce
the old path. Bound settings are part of the final prepared arm identity
and request policy; the rank-local preflight fingerprint excludes this
coordinator-only, graph-dependent field, so a previously projected and
a directly submitted identical physical graph with the same verified
bound can share a recipe. Live readmission remains mandatory.

The Rust runtime additionally checks the rooted graph digest and range,
intersects with the existing intrinsic/user ceiling before allocation.
This is only a resource hint: it never certifies exhaustion, correctness,
uniform hash ownership or timing. Native JSON graph files, labels and
archive proofs are unchanged. The segmented arena sees the same bound.
An incompatible native build ignores the extra setting conservatively.
A generator-reduced graph with a different digest does not inherit an
unmatched binding; this deliberately sacrifices the optimization rather
than making an unproved equivalence claim.

## Actual native graph-plan experiment, synthetic inventory only

The live source-structure compiler certified 20,736 reachable states,
retained the 49-element matrix chart (intrinsic hint 562,949,953,421,312)
and offered a 16-element Schreier chart. Native CUDA-enabled CLI
SHA256 f76c695d72662e581766ab6d0df19bac1b5edbdd80c1cfe23413d905d52c698e.
Same retained chart, exact same packed key/generator charge and native
ordinary launch-prepared environment; synthetic 4 GiB free/rank and
2 GiB reserve. Only the new binding differs:

| Ranks | Old per-rank capacity | New per-rank capacity | Old device-plan bytes/rank | New bytes/rank |
|---:|---:|---:|---:|---:|
|1|49,776,228|20,736|2,147,483,640|11,967,528|
|2|49,776,225|20,736|2,147,483,633|11,967,581|
|3|50,384,966|20,736|2,147,483,645|10,198,149|
|5|50,694,934|20,736|2,147,483,645|7,721,029|

The new plans admit the entire proved orbit on *every* rank, including
arbitrary ownership skew. Planned device bytes fell by approximately
179 to 278 times. Both query paths are actual native planner executions,
not Python arithmetic or measured GPU residency/speed. A direct native
query with a mismatched digest retained the old 49,776,228 capacity; a
matched query with explicit smaller graph hint 512 preserved 512. No
rank launch or physical GPU measurement.

The optional projection comparison is still a capacity comparison,
not throughput. Now it can correctly observe a less expensive baseline.
Next question is when both charts cover the whole orbit: compare actual
native workspace cost and work geometry, including acquisition and
decoding, rather than claiming a faster chart merely because it is
narrower. Keep the native physical admission/lifetime work open.

## Reproduction and evidence

Native Rust capacity-budget tests include wrong identity, wrong root,
malformed/zero/out-of-range count and smaller explicit hint.
Python tests cover stale environment and complete source/label preservation,
checked local and external paths including geometry derivation, candidate
preflight, live readmission and production rank launch, with a true rooted
count for the controlled graph. The latter paths use mocked rank
execution, not a physical device. No paid jobs or user-computer access.

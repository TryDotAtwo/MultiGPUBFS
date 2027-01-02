# Exact affine packed coordinates beyond the inline route record (2027-01-02)

## Generality and semantics

The former 24-byte key cutoff is the inline packet representation, not an algebraic restriction. The exact canonical coordinate key has ceil(rank * ceil(log2(q))/8) bytes and remains bijective on the certified chart, including when it exceeds a route record. Preserve its full bytes as a separate structure-of-arrays payload, with hash ownership only for routing and full-byte equality at the owner. Bound the native advertised range by the existing 256-digit unsigned-32-bit coordinate ABI (at most 1024 bytes), not by a target example. Old or mixed-version workers stay at the negotiated minimum, at most 24 without the new capability. General original-state execution remains available.

A crucial difference: a local owner consumes rectangular rows with stride queue_capacity; a compact rank exchange consumes rows with stride live_rows within a destination. Merely switching inline_payload off on the existing compact launcher would silently misread a partially filled local queue. The new padded ABI instantiates the existing exact scatter with Compact=false and verifies rectangular geometry; inter-rank routing reuses Compact=true with a full separate payload. Both retain the existing source count, checked plan, and full physical decode. The original graph's binary-symbol packet codec is not applicable to encoded coordinate digits and is disabled for packed resident keys. Program storage, per-rank actual width and route identity are checked from graph-plan to execution/archive receipt. Wider homogeneous membership uses the same canonical digit and zero padding checks.

## Cost and checked results

A wide chart is an offered candidate, not universally faster or cheaper. Use the exact allocator charge for queue payload, resident storage, program/workspace and communication. Extra code and traffic may outweigh compression for very small orbits. No timing prediction is made from capacity alone.

* Real compiled CUDA shared library (SHA256 53c05ac3fa798e8aa2555f55c51879d37c8215f1531a78814f7062bee72dde24), both compact and padded route entry points, wide homogeneous membership. Native CUDA-linked CLI SHA256 c6be491b31210dd0188766b055ed3f13d4dd0fea6ec4b503a5e4f500291ccec5. No device execution.
* Independent physical host BFS on seven modular reflections over q=2147483647: 128 reachable states, every layer matches exact packed traversal, 28-byte key (original 56 bytes). Native compiled planner on synthetic inventory: one, two, three, five ranks admitted all 128 states per rank; 1,052 B program. Packed vs raw device allocation 192674/201554 B, 192726/201606 B, 174946/175510 B, 150110/139054 B. Thus even this small graph is not a universal memory win.
* Independent translations in a 12-dimensional coordinate chart over q=65537, 26-byte key vs 104-byte original. Full orbit is q^12; no imposed orbit count cap. Same native graph-plan with synthetic 4 GiB free/total and 2 GiB reserved per rank, matching Batch policy and compact rank exchange:
  - 1 rank: 23,512,135 vs 7,255,636 states/rank; 1,722,204 vs 1,639,824 queue rows.
  - 2 ranks: 23,512,134 vs 7,255,635; 861,102 vs 819,912 queue rows.
  - 3 ranks: 24,008,486 vs 7,533,811; 586,188 vs 567,568 queue rows.
  - 5 ranks: 24,264,601 vs 7,681,062; 444,332 vs 433,995 queue rows.
  Every plan fits 2 GiB/rank device capacity, exact 2,328-byte native packed program. 3.16–3.24x admitted per-rank state capacity, not measured throughput nor actual GPU allocation. Legacy feature omitted: wider candidate rejected on every inventory.
* 11 Rust targeted wide regressions passed, including independent original layer equality and exact native geometry at widths 24,25,28,1024. Shared CUDA C++ host membership and transition code passed rank 2/7, q=2,3,6,257,65537,2147483647,4294967291. 215 focused Python tests passed, 2 skipped. Tests reject wrong/missing payload receipt and mismatched byte count; mixed worker negotiation retains 24-byte contract.
* Added opt-in actual physical GPU original-vs-wide comparison for 1/2/3/5 devices preserving exact output layer membership and proof receipts. Not run physically (no GPU access).

## Next choice

06:03 UTC full goal review of AGENTS.md and docs/active-goal.md: exact general BFS remains open, especially complete physical GPU acceptance. The format limit is removed without changing the reference semantics. Continue on three independent hypotheses: heavier but reusable algebraic normal forms for operator-equivalence compression, exact certified retirement under pressure, and adaptive native resource comparison with all byte charges. No need to increase the rank ABI without a concrete resource-relevant request. Do not claim physical speedup until measured end-to-end on matching hardware and output contracts.

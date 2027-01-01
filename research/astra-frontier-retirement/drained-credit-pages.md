# Drained credit pages: portable control and experimental CUDA interface

The page allocation lifetime is separate from duplicate-detector membership.
A directed page can be dropped whole once every credit is zero, it is sealed,
and all frontier, durable archive and lookup leases have ended. Individual
zero-credit keys can remain in a partially live page without affecting
correctness. Grouping allocations by observed lifetime is a storage
optimization, not an ingredient of the proof.

A round is staged, materialized, accounted, then globally committed.
Only route attempts rejected *before* owner acceptance may retry the same
epoch. A failure during or after materialization/accounting is terminal;
partial key insertion or debit is not safely replayable. Reclamation is
allowed only after the rank-wide commit and all relevant streams have
drained. The host gate is an executable state-machine reference, not a
substitute for CUDA events or collective consensus.

For the existing segmented detector, the safe first implementation is
a separate accounting pass over the complete original immutable inbox,
after all accepts and spills materialize. The existing accept code may
discard a duplicate whose pending owner later spills: this is safe for
set uniqueness but not an occurrence ledger. Counting spill survivors or
unique accepted keys would undercount. The accounting pass performs exact
full-row lookup against every drained page, including sealed pages, and
rejects any pending slot, missing key, invalid row or credit underflow.
Counter subtraction uses a checked CAS; exactly one transition to zero
decrements the page live-key counter. The counter width is 32 or 64 bits
according to the certified U. Initialization applies only to a newly
accepted prefix extension; repeated range initialization is rejected.

This avoids changing the existing segment ABI or normal library path.
The experimental CUDA exports are separate and default build is OFF.
The feature is not connected to Rust runtime or automatic selection.
The normal dense route contract must still be verified end to end,
including per-owner epochs and immutable original inbox leases. Sorted
origin reordering is not distinct occurrence deletion; compact or
deduplicating transport needs its own certificate. It is not sound to
enable credit accounting merely because the matrix action has a cap.

## Executed portable controls

- Shared checked atomic transition ran on host C++17, for both 32-bit
  and 64-bit counters, eight threads with 8,192 total arrivals per type:
  exactly one drained event and no wrapped overdraw.
- The exact immutable lookup function used by the CUDA accounting
  source was compiled with g++ and tested with intentional full hash
  collisions, signed int64 values, tombstone continuation, missing
  keys, pending slots, uninitialized rows and wrong bank count.
- 27,648 directed owner controls: every simple directed three-vertex
  graph, each start, three page extents, three batch extents, exact
  and loose caps. Inject a failed pre-accept route per round, reject
  replayed committed epochs, retain frontier over all batches, delay
  archive release a layer. Every layer matches append-only BFS.
- A 1,000-vertex directed cycle, two parallel labeled edges per source:
  exact all layers, peak retained detector rows 5, peak reserved
  page-capacity rows 32 (test page extent eight). The append-only
  detector retains all 1,000. This is a portable model result, not
  measured native physical VRAM or GPU speed. Page-capacity overhead
  is reported rather than equated to occupied rows.
- Focused Pytest wrapper and prior algebra/reference tests: 8 passed.

The separate CUDA fixture (opt-in CTest) covers two fully colliding
pages, duplicate occurrence accounting, dense route and flat input,
32/64-bit counters, replay and repeated initialization errors. No CUDA
compiler or device is available in this environment: this source and
fixture remain **UNCOMPILED / UNVERIFIED ON GPU**. No existing selector
route or runtime was enabled. Next priority is tighter target-dependent
reachable-image credit bounds, then native integration and physical
cost/retirement measurements when authorized hardware permits.

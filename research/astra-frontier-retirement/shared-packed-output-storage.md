# Share exact packed-output tables and allocate the actual decoded slab

2027-01-02. On the existing exact packed affine HASH path, the immutable
output table is a view selected by offset and length. It need not contain
a separate physical copy of every view. The existing CUDA validator
checks each offset/length against the backing buffer, not disjointness,
and the existing device decoder reads offset+digit.

For a common alphabet A every output row can point to the same |A|
signed-symbol table. For a certified prime-period p phase, seed values
repeat with period p even if the original physical block is much wider.
Store its first p values followed by the first p-1 values. Every output
position at offset a can use the p-length consecutive window starting
at a mod p. This follows from periodicity; it requires no new CUDA ABI,
per-graph performance coefficient or lossy compression. The full
physical source, labels, rank, transition arrays and signed output
certificate remain unchanged. Fixed constant rows remain exact.

Thus alphabet backing storage changes from w|A| to |A|, and active
phase storage from p sum(L_i) to (2p-1) times the number of certified
phase components. No extra host per-output indexing allocation is
needed. Offsets are deterministic in component order. The Rust planning
shape, actual sparse arrays, and Python admission geometry compute
the same counts. Legacy workers without the new capability retain
their historical exact size checks. The new storage receipt has a
distinct policy; mislabelled receipts or undercharged generator plans
are rejected. Existing wire/certificate digests do not change.

A separate exact allocation correction shares the already-used native
archive slab contract: the decoder only processes
max(1,min(1024,floor(128 KiB/(8w)))) rows per launch, but the old device
buffer and plan always charged 1024 rows. Use the very same chunk-size
function for both native allocation and decode, and expose chunk rows
and exact bytes in the plan receipt. The output stride, transfer
partition, correctness checks and number of decoder launches do not
change. This also helps matrix and residue adapters. The shared
constant is available in no-CUDA builds as well.

## Evidence

For an actual period-97 coordinate compiler with two physical repeats
(194 variable positions plus one fixed position), the old geometry
needed 18,819 table values. New backing storage uses 194 values and
the exact same semantic program digest; program bytes 156,980 to
7,980. The historical native 65,536-byte program cap excluded the old
catalog, and an actual old CUDA-enabled graph-plan directly refused
with AFFINE_PACKED_PROGRAM_HOST_MEMORY_UNVERIFIED. The new native
CLI admits this representation without dynamic host headroom. This
is a recovered exact native route, not only an estimated memory gain.

The first measured new build (shared tables, before the slab fix)
admitted the complete 97-state control on 1/2/3/5 synthetic ranks.
Actual original source and labels match in independent host decoding;
the repeated physical copies use equal offsets. For the existing
67-symbol-position permutation control, the old and new certificate
digest was exactly identical; sparse program bytes 6,264 to 5,208.
The combined final build and actual plan data are recorded below.

Independent Rust host tests exercise all labels, above-u64 encodings,
repeated/constant signed output, structural inverse, modular residue
and the dynamic host-budget boundary. C++ host execution of the
actual shared CUDA header decoder verifies overlapping cyclic windows.
The CUDA device kernel source is unchanged. Physical GPU throughput,
actual residency and distributed execution remain UNVERIFIED.

## Research-goal checkpoint (05:03 UTC)

Reread the full MultiGPUBFS goal and AGENTS.md. Continue by cost-relevant
bottlenecks, not by specializing on the fixtures. Three distinct active
mechanisms: algebraic representation and admission, selection
acquisition cost, and native workspace/ownership/lifetime. Use only
remote resources; no new rental and no physical performance claims.
Next question after output-storage recovery: identify a larger exact
lifetime/communication improvement or compare an actually admissible
native resource envelope when it can change the selection; do not
repeat per-family capacity screens for cosmetic gains.

## Final actual native graph-plan control

Synthetic inventory: 4 GiB free and 2 GiB reserve/rank, ordinary
launch-prepared environment, exact root cardinality included. No
physical GPU process launched.

| Exact control | Old native sparse program | New sparse program | Old full generator charge | New generator charge | New decoded rows/chunk |
|---|---:|---:|---:|---:|---:|
| period-97 / width 195 | 156,980 (refused) | 7,980 | 1,754,428 (required) | 139,028 | 84 |
| alphabet / width 67 | 6,264 | 5,208 | 555,136 | 136,000 | 244 |

The final native plan on 1/2/3/5 ranks respectively admits all 97
states per rank and 148,382 / 148,499 / 147,547 / 146,171 device
bytes for the period control. The intermediate shared-table-only
native plan was 1,614,782 / 1,614,899 / 1,613,947 / 1,612,571
bytes per rank before correcting the decoder slab. The old full
period control cannot be compared as an admitted plan.

For the alphabet control, the actual old one-rank plan used
563,342 bytes and the final plan 144,206 bytes, with the same
67 states and identical certificate digest
36eaea4d09fc0fc849b6619b8ea8caca1c7d4be99a7d7db48d80b11603664fe0.
The final 2/3/5-rank plans used 144,323 / 143,691 / 142,763 bytes
per rank. The period certificate independently agrees with the
Python proof 21b2d569d07083fa347e642698fcfc75bcac59dfb946620ba60e810751182013.
The output slab change does not alter the existing decoder chunk
count or its physical result.

Final Rust focused tests: 9 passed. CUDA-enabled CLI linked;
no-CUDA runtime check passed. C++ host decoder test passed.
Final focused Python tests: 95 passed (overlap not summed).

Final native CLI SHA256: b56580dedf3a1a61a46512cc64b24be11c686f4d4c5d74d53e2ae181d9fe491d.

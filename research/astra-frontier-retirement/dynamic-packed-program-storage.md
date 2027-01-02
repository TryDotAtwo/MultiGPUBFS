# Dynamic resource-admitted sparse packed programs

2027-01-02 UTC. Full goal and hourly method review: reread repository
AGENTS.md and docs/active-goal.md. The goal remains exact local/cluster
adaptive BFS in normal open_session, full completion whenever attainable,
exact retained prefix otherwise. No direct or indirect graph/device
fitting; every cutoff must come from semantics, a real ABI, or measured
resources. Three distinct paths stay open: exact structural coordinates,
actual native storage/placement and full-cost selection, and native
lifetime/retirement plus physical acceptance. The measured native
planner discrepancy made the second the best next experiment. No user
computer, new GPU rental, or unverified performance extrapolation.

## Native implementation and bounds

The prior 65,536 byte cap was inherited from the Dense tagged programme
whose absolute offsets are bounded by its separate CUDA decoder. The
sparse packed v1 interface has a fixed 152-byte descriptor but eleven
dynamically allocated typed arrays with checked size_t spans, u64 CSR
offsets and grid-stride validation. The old sparse Rust check occurred
*after* building the arrays, so it was neither an ABI constraint nor a
useful allocation guard. No change to CUDA wire structure or digest.

New compiler first counts exact arrays, then reserves each with checked
`try_reserve_exact`. Stream physical output rows directly into the
sparse decoder and table arrays; no whole temporary physical row/table
collection. Cyclic lookup is the same proven phase seed index as
`unrank(digit)[position]`, without allocating the complete vector per
entry. Transition diagonal delta uses subtraction without overflowing
u32 near the modulus boundary. The generated child still always reads
all digits from the unchanged parent; every original label is retained.
The final computed actual byte count must equal the preflight exactly.

Larger than the historical 65,536 byte static contract only: require
visible host/cgroup/address-space headroom from the existing native
live-headroom proof, rechecked for each compile. Charge the counted
arrays and known wire/canonical-digest payload (both Value trees,
serialized numeric nodes, escaped labels/keys, metadata and symbols).
This is a conservative explicit payload screen, not a guarantee about
concurrent allocation or allocator overhead. All program arrays allocate
fallibly. Unknown host visibility is a distinct unverified refusal;
known insufficiency is a memory refusal. Ordinary native device
admission still charges the full immutable generator/decoder storage
and expanded output buffer on every rank; no host-side assertion of
physical capacity or speed. Preserve historical limit when the native
host cannot supply the stronger evidence. No arbitrary new byte cap.

CLI advertises the dynamic feature only when the native host can expose
headroom. Zero max_program_bytes means no static cap only alongside that
feature; otherwise old-worker v1 default remains 65,536. Numeric key,
rank and program limits are negotiated across the group using the
weakest rank and old-peer defaults. `graph-plan` emits separately bound
storage receipt. The host requires matching actual program and generator
charge on all ranks for extended programs; old legacy recipes remain
compatible. Before serializing a host wire certificate, screen the
actual per-rank immutable generator charge against its live VRAM.

For structural projection an existing legacy inline arm remains a
comparable control. Do not stop on the first extended-only arm and miss
an existing legacy arm. If all old inline choices need extra host
admission, the new legacy-sized packed chart has no greater exact key
width or immutable generator charge and the same label count, it may be
offered as the robust capacity candidate. This is not a throughput claim
or universal dominance of complete physical plans. Unverified competing
proofs keep the baseline; normal candidate admission remains required.

## Evidence scopes

Native Rust compiler unit test injects a known host budget; 3,267 labelled
identical maps compile to exactly65,556 bytes (>legacy) and every label
is independently checked against the original transition. Insufficient
budget and unknown headroom are distinct explicit refusals. This is a
compiler/semantic test, not a physical GPU test or actual live headroom
receipt. Existing packed Rust tests remain green, including all
structural, cyclic, residue, and non-scalar-rank controls.

Compiled CUDA-enabled Rust CLI (existing unchanged CUDA library) confirms
all six actual `graph-plan` adapter byte counts unchanged: 312,556,11428,
528,408,260. In this cloud sandbox `/proc/self/cgroup` reports a controller
whose mount is hidden, so native headroom is UNVERIFIED and the dynamic
capability is false; it correctly retains 65,536 advertised bytes.
Actual synthetic 4GiB/rank planner accepts 65,516 and65,536 with exact
storage receipt, refuses65,556 with `AFFINE_PACKED_PROGRAM_HOST_MEMORY_UNVERIFIED`.
No positive real-host extended plan is claimed. Physical GPU, full
multi-rank execution, timing, transfer and lifetime acceptance open.

Next: on a host with known admissible resources compare actual native
plans and equivalent physical work for both inline geometries; do not
retain an existing inline program solely because its key fits. Reuse
request-scoped semantic proofs between structural preflight and regular
catalog when complete graph (including labels) and negotiated semantic
controls match, but recheck live resources and output contract. The
prior verified projection retains its exact ordinary fallback.

Final verification: CUDA-enabled CLI build succeeded; 8 native Rust packed
compiler tests passed; 770 affected Python tests passed, plus 711 cluster/
launch/selection tests passed (2 skipped; overlapping test sets not added).

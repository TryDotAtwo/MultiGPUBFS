# Sparse structural HASH after scalar-rank refusal

2027-01-02 UTC. A lossless rooted chart was previously discarded when
its *ranked Dense* plan did not fit. This is not a refusal of sparse
traversal: packed affine HASH uses an exact byte bitstring and does
not need a scalar rank. The `capacity_projection` maxmemory path now
screens this independent native catalog after the ordinary exact Dense
screen declines. The public graph, generator labels, shortest paths,
layer counts and decoder remain unchanged.

## Admission boundary and cost

Actual native code (`generic_distributed_run.rs:resident_elements`,
`generic_distributed_memory.rs:packed_candidates`, and
`cuda/packed_route_record.cuh`) allocates resident state rows at the
actual width in bytes. The inline transport record is 32 bytes of
which 24 are payload, not a fixed 24-byte resident arena. A wide
ordinary row needs a separate state payload; an inline key does not.
This establishes a genuine change in the available route geometry,
not a measured reduction of the physical allocation, traffic or time.
The immutable operator programme, output expansion, workspace, owner
skew, archive and live memory must still be admitted by the native
engine. Exact fallback within the projected graph remains possible.

Compare the *actual optimised baseline*, not original public width.
Retain it if an existing ranked arm, cyclic-rotation arm, ordinary
inline row, or certified packed affine arm is comparable. A smaller
inline key could remain advantageous, but that comparison requires
full native plan geometry and cost; do not infer it from route width.
If the existing exact rooted domain is >=2^64, no catalogued scalar
u64 rank can cover it; skip only that catalog. For smaller N check
the same Dense/rotation and packed coordinate catalog. A deferred
baseline proof is not a mathematical refusal. Missing ABI, explicit
configuration, packet transport, archive contract and deadline all
retain the baseline. The downstream normal selector still constructs
and admits the packed candidate, with an exact fallback, rather than
forcing it. In the existence screen stop after the first eligible
arm; the full catalog is unchanged for actual selection.

When an already-certified canonical prime-field matrix hull requires
more than 24 bytes, changing the basis through the existing structural
matrix bridge does not change the field or hull dimension (it certifies
the canonical domain equality). Its exact packed key has the same
width. Skip that redundant packed proof; do not apply the exclusion
when the canonical proof is unavailable. Check width before building
the full serialized certificate. This is a restriction of the current
wire format, not of exact matrix compression in general.

## Executed evidence (host, not GPU)

Actual existing compiled native capability snapshot, simulated
inventory of 1GiB per device:

- k12/t4: source width156, optimized baseline matrix141, native
  permutation48. Existing matrix packed key18, new key9. Both have
  inline records. Retain the baseline for the conservative screen.
- k20/t4: source width252, optimized baseline matrix229, native
  permutation80. Exact N=3,833,759,992,447,475,122,176 >2^64.
  Plain baseline matrix hull requires29 bytes, outside the actual
  24-byte ABI. Its structural bridge cannot change that width. The
  residue adapter has no certificate. Ordinary baseline raw row1832
  bytes. New packed permutation key15 bytes. The screen succeeds on
  1/2/3/5 simulated ranks; count output tested on 1/3, archive on 2/5.
  The normal `preliminary_traversal_candidates` catalog actually
  offers `hash_affine_packed_permutation` with matching graph binding
  and key width in every case. Screen times2.64/2.65/2.62/2.76s;
  baseline physical coordinate acquisition51.58s on this host while
  other CPU tests ran. Before the key-width exclusion the baseline
  full catalog exceeded its45s deadline during structural analysis.
- Separate public `open_session` controller stand-in, over prime257:
  actually optimized matrix baseline25 elements, 27-byte refused
  affine key; candidate24 elements, 3-byte packed key. Independently
  checked complete 144-state reference layers and decoded public
  terminal states. CPU stand-in only, not worker execution.
- Tests also cover existing inline raw/packed controls, missing
  archive/transport ABI, explicit configuration, deadline, unverified
  baseline and arbitrary live rank count. Existing archive receipt
  round trips and old dense projection tests remain in the regression.

This is a new admitted sparse portfolio option; it is not a promise
to complete a 3.83e21-state graph. Actual native GPU admission and
physical 1/2/3/5 GPU timing, peak memory, traffic and lifetime acceptance
remain open. No rental or user's computer used.

## Next decision

Reuse an already constructed exact packed arm across the preflight and
normal candidate construction, only under identical graph, ABI, output,
environment and live inventory. Then compare the actual native plan
geometry including generator/decoder storage and resident width when
both old and new inline arms exist. Do not invent a speed estimate from
width. If a shared semantic proof cannot be passed safely, prefer the
actual native placement and lifetime evidence work over adding more
coordinate families.

Final targeted regression: 170 tests passed (sparse controller, affine
packed and frontier selection). No GPU execution in these tests.

Follow-on actual compiled Rust `graph-plan` (simulated 4GiB/rank,
not physical allocation): the 144-state case admitted the new
3-byte key on 1/2/3/5 ranks. Auto chose capacity144 due the known
exact domain. Its 0.23–0.24MB planned storage is not a like-for-like
capacity comparison with the old raw auto plan. More importantly,
the k12 old 18-byte canonical matrix key is a host catalog candidate
but Rust `graph-plan` refuses `AFFINE_PACKED_PROGRAM_LIMIT`; the
new 9-byte chart admits tens of millions of rows. This uncovers the
next important selector discrepancy: the exact sparse program-byte
limit (8192 u64 words) must be checked in the host catalog before
claiming comparable baseline packing. Verify both canonical and
structural native adapters, count actual delta/decoder/table arrays
and check the native admission receipt. Do not conflate width and
program-size admissibility. This follow-on is not a physical benchmark.

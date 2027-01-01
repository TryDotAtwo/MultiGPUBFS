# Positive return-word certificates for directed private hash history

## General theorem

Let each directed unit-cost labelled action g have a positive return word
w_g satisfying w_g(g(x))=x on the whole admitted state domain, and let
R=max_g |w_g|. No inverse edge is added to the graph. For every actual
edge u->v, the original graph contains a path v->u of length at most R.
Thus d(v) >= d(u)-R. At a committed BFS boundary of depth d, no current
or future expansion can generate an already visited vertex born before
d-R. This is a sufficient certificate even when the inverse generating
set is not closed and without any assumption about diameter.

A private hash extent can be retired without examining its GPU state
payload if its **newest committed birth depth** is strictly below d-R.
Equality is not sufficient. Every still-leased current/previous range
remains independently protected, and a partial extent remains useful
append storage. The physical extent remap, exact all-time distinct count,
capacity limit and original layer semantics remain unchanged.

For arbitrary finite permutation generators the order of each operator
is the LCM of the lengths of its disjoint cycles. Repeating that original
label order-1 times is a positive inverse word. An actually present
inverse label improves the bound to one; the identity requires zero.
Overflow gives an unknown bound, never a wrapped order. Duplicate labels
do not weaken the certificate. This proof works for every value pattern
and alphabet encoding, not just distinct symbols.

When no known radius can free even the oldest eligible page and **actual
minimum-extent memory pressure** is present, the alternative may stop
the traversal. The verifier then explores the exact positive operator
monoid from identity, checking composed maps against the required
inverses. This generic search has a useful word horizon d-oldest_birth-1,
not a hard-coded length. It resumes the same exact frontier, stops on
sufficient certificate, exhausted horizon, observed host payload budget,
allocation refusal or deadline. It never searches the graph's state
orbit to obtain the proof. Cheap algebraic bounds remain valid when a
refinement is incomplete. No assumed inverse or probabilistic capacity
claim. At hard pressure, multiple completed reclamations can tighten the
horizon again; otherwise decline further proof acquisition.

## Native admission
Integrated in ordinary private Atomic/Warp, one-bank traversal on the
actual effective permutation graph (including any verified generator or
alphabet lowering). The existing automatic exact alternate owner strategy
can exercise it; no new unmeasured performance winner is forced. Archive,
path/window/checkpoint, bitmap, packed state, batch shared directory,
parent transport, cold history and staged generation retain their prior
contracts. An explicit MGBFS_SEGMENT_FULL_HISTORY=1 now excludes **both**
age and future-image retirement. Per-page birth is updated only on
committed new ranges; a reused empty extent resets it. Recheck leases and
birth immediately before drained physical remap. Unlike future-image
membership, age proof needs no GPU scan workspace, new CUDA symbol, or
per-state metadata. Eligible path uses the native existing segment remap
and storage-accounting implementation.

Report return_radius_history includes the exact per-distinct-generator
upper bounds, current radius, proof work/time, retired extents and all-time
logical count. Extent retirement differs from bytes physically returned:
one empty extent may remain as an admitted spare, as before.

## Evidence
- 150 deterministic random small permutation systems: independent full
  directed BFS verifies the inequality for every reachable edge.
  Checked power/direct inverse, resumable exact operator search and
  interrupted host-budget refusal.
- Independently enumerated 8 disjoint directed 3-cycles, 6561 states,
  17 exact layers, R=2. Simulated full private pages of 7,31,128 rows
  over 1/2/3/5 partitions, including mixed birth layers and original
  page-ID remap. All 12 runs match every exact layer set; host model peak
  resident rows 3926..4338 rather than 6561, 6016..6510 retired. This
  is a row-capacity model, not actual CUDA VRAM or performance.
- Strict cutoff, current lease, uncommitted and malformed future birth
  rejection. Existing native image-plan remap tests remain.
- Physical gate tests/return_radius_native_gpu.py derives its memory
  pressure from the baseline's actual rank-local accepted counts. It
  can run 1/2/3/5 ranks with no rental; geometry lacking informative
  pressure is UNVERIFIED. No real-device result in this environment.
  Five return-radius/age tests and six retirement-plan tests passed
  (two overlap). The CUDA-enabled native CLI rebuilt and reports
  segmented_return_radius_history_v1=true; no CUDA source changed.

## Full goal check, 22:03 UTC (02 Jan 01:03 MSK)
The current line substantially expands exact graph coverage: arbitrary
partially synchronized deterministic matrix operators, independent
support components, actual 95.37T analytic count and independently
matched 8.79x CPU API example, not a claim of enumerating those states.
Native generation/placement now includes serialization-aware bounded
optimization, a correct upper bound for the migration alternative, and
actual per-destination sender-filter evidence. History now has separate
image-membership and positive-return-word proofs. All-time count, labelled
semantics, explicit settings and generic fallback remain. No paid GPU
resource was bought; physical 1/2/3/5-rank acceptance is still open.
The next investigation should be a distinct useful structure, capacity
or native data-flow obstruction rather than tuning these controls.

Native CLI diagnostic SHA-256:
`af9f4982a31cdae7606f040462a22f28b3717d78ec2ccdaccbfd4f245d340fba`.
Linked CUDA library remains the previous verified sm86 artifact
`a9aa90bb549fc66cf47c4fb491bebd90b0852972e4f3a0f04b242f8cb1b178c5`.

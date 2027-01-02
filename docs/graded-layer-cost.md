# Observed full expansion cost for graded BFS

This is one receipt and one optional controller shared by the
distinct-permutation, affine ideal, and lifted-tuple grade backends.
It does not infer GPU speed from a graph family or CPU timing.

For each completed expansion, including an actually completed empty
terminal expansion, the native compact push ABI records host steady
clock elapsed time. The phase fields separate terminal sample extraction,
preparation (including snapshot attempts, owner metadata and synchronization),
shared source generation, old-set clearing, destination pull, and
final counters. Their sum cannot exceed the complete expansion time,
which itself cannot exceed the adjacent native commit-clock interval.
A cancelled partial expansion is not a completed record. Root admission
and initial allocation are outside these expansion rows and remain
part of the enclosing worker/API wall time.

Work is independently checked against the exact committed owner rows:
source bitmap words actually scanned, source-label edges, target
words and neutral states decoded by pull, full old bitmap words copied,
and exact compressed old sets cleared. Completed compressed preparations
carry an owner mask, their one-pass/two-pass mask and actual payload
bytes. A preparation can be paid and then discarded after another owner
fails; it is not erased from the receipt. A partial failed preparation
is counted as a failure and its elapsed time is retained, without
inventing the amount of work its failed kernel completed.

## Conditional within-run decision

The prior selection compares actual source-label work with neutral
target states, but it is not a measured time comparison. A full
old-set snapshot, atomic contention, and source scans may change the
answer. We therefore retain actual earlier complete expansion times
in this very invocation, on the same chart, device and owner geometry.
No timed trial is scheduled solely to create a sample.

An optional one-direction override is admitted only for one active
owner, an unbounded execution, zero-old or full-snapshot push, no
large terminal sample extraction, and actual preceding observations
of both modes in the same snapshot category. Mixed owners and compressed
snapshot geometries retain the logical policy; aggregate timings do not
identify their individual counterfactual owner costs.

The conditional model is nonnegative additive cost of fixed scan/setup
work and variable operations. For push, the source label count E=k*f
is exact. Relative to an earlier same-mode observation at E0, its
conditional time interval is scaled by
min(1,E/E0) and max(1,E/E0). For pull, N neutral targets each decode
once and attempt between N and k*N inverse labels. Relative to an
earlier observation at N0, the conservative work scaling interval is
min(1,N/(k*N0)) through max(1,k*N/N0). These ratios bound any
nonnegative additive mixture of that fixed and variable work
under the stated same-rate model; no coefficients or probabilities
are fitted. Use integer outward rounding and the union envelope over
all compatible preceding observations. If the model's complete
pull upper envelope is strictly below the push lower envelope,
use pull (which has exactly the same post-layer arena). Otherwise
retain the original admissible work decision. No reverse override
forces more label work than the logical push condition currently admits.

This is a forecast conditional on the same-rate model, not a theorem
of GPU runtime: locality, concurrency, instruction scheduling, clock
state and atomic success distributions can violate proportionality.
The receipt exposes the actual previous observations and computed
envelopes; Python independently recomputes every claimed override.
Absent comparable observations or exact arithmetic, there is no
empirical override. The existing pure and older compact ABIs remain
available. No physical GPU timing has been produced by the portable
tests or CUDA compilation.

## Multi-age rolling comparisons

The multi-age controller can now veto an otherwise logically eligible
single-owner zero/full-snapshot push based on completed observations
in the same invocation. The old ABI still makes its original decision;
the worker selects separately exported v2 entry points only when
their actual marker and function are both present. The physical
observation requirement is not replaced by simulated throughput.

Let C be the class size, p the number of all live blocked old states,
R the reused-old subset, f the current frontier size, k the number of
actual bijective labels. N=C-p and E=kf. The number G of new neighbors
is unknown before expansion, but max(0,f-p) <= G <= min(N,E):
any one bijective label gives f distinct targets, and at most p are
blocked; the total labeled edges and eligible domain bound the upper
side. Pull performs between N and kN inverse tests.

A conditional nonnegative phase-cost model separately prices:
- same-mode fixed preparation, sampling and host remainder;
- push generation from E, G, E-G and constant scan work;
- full snapshot retirement from R and constant word scan;
- pull sweep from N, inverse-test interval, R, G, N-G and fixed scan.

For a past phase duration t, the minimum and maximum ratios of new
to observed feature counts (including one for fixed work) give
outward-rounded bounds for any nonnegative contribution weights in
that model. A newly possible contribution with no past support has
an unbounded upper side, not a fabricated zero rate. Prior phase
samples must be completed, with no sample extraction (frontier
larger than output cap) or failed/discarded compressed preparation.
Push samples match the actual reused-age snapshot kind; pull always
uses the same packed sweep. The phase intervals sum with observed
fixed remainder, and the union over all compatible observations
retains timing variation. The model is conditional: contention,
data-dependent device effects and nonlinearity are not guaranteed
to obey it. It does not claim deterministic wall-time bounds.

Only if the pull upper endpoint lies strictly below the push lower
endpoint do we override the logical candidate. Otherwise retain the
ordinary exact decision. No forced probes, hardware-model constants,
invented priors or cross-invocation timing transfers. The Python
receipt recomputes the complete interval from prior actual rows,
including reused-age counts and unknown output bounds, then verifies
the recorded mode and decision. Tests use synthetic phase times
solely to test the arithmetic, including newly unsupported work.

### Physical acceptance

`benchmarks/preset-capacity/graded_native_smoke.py` is a standalone acceptance
driver for an independently leased and time-limited CUDA host. It does not
create a lease, assume any GPU model, or set algorithm/tuning overrides. Run
one process per test and device count, with an external hard lease deadline.

* `--mode diagnostic --case parity|ternary|rolling_permutation|lifted|rolling_lifted|rolling_affine`
  uses the actual native capability query and actual free memory, then
  explicitly requests the corresponding native arm. This is a diagnostic
  only; the forced capacity-stop witness is not evidence that auto selected it.
  Small full traversals compare every layer and the final two physical
  state sets with the independent uncompressed graph oracle. The native
  traversal is unbounded internally to exercise its hybrid kernel, so the
  external hard timeout is mandatory.
* `--mode auto` exercises ordinary public `open_session` on a small M2 graph.
* `--mode rapaport-prefix` uses ordinary public `open_session` on M2(15,4),
  with a caller-supplied finite traversal budget, and compares every
  committed layer to the independent archived reference.

Save environment and acceptance JSON separately. The receipt includes native
binary hash, actual capabilities, device indices, initial free bytes,
sampled device-wide NVML peak, full wall time and the unmodified native
report. A nonroot layer is required for a large bounded prefix; an
incomplete bounded prefix is not a completed traversal. Physical peak
absence or incorrect layers fail acceptance. Small cases may intentionally
fit one rank even with several visible GPUs: owner cuts and actual report,
not requested GPU count, establish whether a distributed path executed.

### Bidirectional conditional selection (rolling v3)

For the same single-owner zero/full-snapshot multi-age geometry,
the work-count comparison is now a default, not a universal
restriction on the exact push kernel. Both directions are permitted
only with admitted scratch, nonempty neutral target, and a strict
separation of the conditional same-invocation intervals. If the
ordinary work-count rule prefers pull, an observed phase envelope
with push upper strictly below pull lower may choose push. No
new observation is forced. Missing support, overlapping intervals,
multiple owners, compressed preparation, and old native symbols
retain the existing rules. The v3 native symbols are separate from
v2; the worker independently checks any exceptional push against
actual owner geometry and recomputes its phase bounds before
accepting a receipt. This is a forecast under the stated model,
not a physical timing guarantee.

### Capacity of a verified peer island

A packed grade arena needs reciprocal direct access among its active
owners (or native reciprocal atomic support for the parallel ternary
arm). This is a weighted-clique feasibility question: each available
rank has a word capacity after its exact immutable allocation,
terminal buffers, and guard; find a clique whose capacities sum to at
least the required number of words. Inactive ranks receive zero words.
A failed all-rank layout is not proof that the available devices
cannot support traversal.

The estimator keeps an already fitting all-rank or single-rank plan.
Otherwise it tries deterministic capacity-ranked clique witnesses.
If necessary, branch and bound runs only under the existing selection
deadline. Partition the candidate-induced graph into independent sets;
a clique can take at most one vertex from each set, so the sum of the
maximum capacities of those sets is an upper bound. Exclusion and
reciprocal-neighbor intersection enumerate all cliques if the proof
lease suffices. Unknown/asymmetric links are never treated as mutual.
No guessed bandwidth or speed prior is used; a found witness certifies
capacity only. Timeout is a refusal of this candidate, not a proof of
infeasibility. Ternary planning tries cheap atomic and direct witnesses
before searching the broader direct-read graph (when serial execution
is supported).

The exact layout and native peer checks remain unchanged. An illustrative
host inventory with five 60-GiB ranks and a mutually accessible subset
of three ranks admits an exact one-bit S15 arena that previously failed
the all-rank topology check; this is a capacity calculation, not an
observed physical multi-GPU run.

For matched small **distributed diagnostic** checks use `--all-owners`
on each requested GPU count (including one). This selects the same
expanded independent graph per case, queries the actual reciprocal
peer support, and redistributes the already certified words using
the normal capacity estimator and exact fixed allocation. The optional
push metadata/ring lease is recalculated using the actual free memory;
every requested rank must receive positive words, otherwise the
diagnostic refuses rather than reporting a false distributed result.
The regular public selector is not changed or forced by this flag.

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

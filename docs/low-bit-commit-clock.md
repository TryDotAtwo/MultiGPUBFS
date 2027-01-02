# Actual low-bit commit clocks and cooperative finite pull

Previously the three low-bit exact capacity backends only returned
whole-run time. New optional native clock ABIs (graded permutation,
ternary permutation, graded affine) record the actual steady-clock
nanoseconds at each committed layer, from the traversal start after
allocation/root initialization. These clocks include preceding sample
extraction and all native synchronization on the path to that commit.
They do not claim to include startup/compilation/retirement, which
remain separately visible in the outer wall time. The terminal scan
and any aborted expansion may spend time after the last commit.

There is also an actual mode word for the expansion producing each
committed layer, root=0: pull=1, push=2, compressed previous=4,
one-pass chunks=8, ring rebuild=16, scan-only current source=32.
The modes may combine. Neither a partial expansion nor a denied
proposal produces a committed clock/mode. The worker independently
checks monotonicity, total native time and mode consistency.

For a finite production request, the native worker receives the
remaining duration measured immediately before entry. Its steady
clock includes setup elapsed in this budget, and the Python absolute
deadline callback remains authoritative. Pure pull expansion is
decomposed into disjoint owner word intervals. Exactly the existing
immutable source/current-predicate proof applies to every interval.
Remote direct-only ternary mode still serializes owner sweeps;
concurrent mode synchronizes every active batch before observing
durations. Sample collection is also chunked, with its own meter.
The root's exact rank is already known, so no whole-arena root scan
is needed.

The initial useful chunk is one actual occupancy launch wave (words
per full warp for pull, words per thread for collection). Thereafter
each rank retains the maximum observed integer nanoseconds per word
from its completed chunks in this same kernel invocation context.
The next chunk is at most the pending work and the work implied by
the remaining native budget and that observed duration envelope.
In concurrent mode each participating rank charges the entire
synchronized batch time, not an assumed independent share.
This is a conservative *observed-rate heuristic*, not a proven
future duration bound. Actual kernel launches, allocation,
initialization, synchronization and transfer are not preemptible;
a hard real-time guarantee is not claimed.

If a chunk is cancelled or the observed-duration envelope defers
further work, the last full layer remains the only committed layer.
No counts from partial target updates enter the result. Collected
samples are published only when the complete expected count has
been independently checked; a partial sample is never presented as
complete. The receipt distinguishes expiration/callback cancellation
from observed-duration deferral and identifies omitted small samples.

The finite cooperative ternary variant does not lease or execute the
currently unchunked sparse generation/previous compression stages.
This is explicit in the receipt, not a silent mode substitution;
unbounded production retains the original optimized sparse portfolio.
A soft pilot deadline alone does not change an unbounded production
mode. The original finite-production identity is carried through the
pilot, and every dispatch negotiates actual loaded clock ABI symbols.
Older libraries retain the old layer-boundary mode without claiming
cooperative support.

This is a measurement and cancellation mechanism, not evidence that
a full restart fits a particular finite deadline. The prior safe
private-recovery policy continues to defer finite unpriced restarts;
a comparable actual receipt on the same graph, configuration and
native mode is still necessary before predicting a complete restart.
No physical GPU execution or performance is asserted.

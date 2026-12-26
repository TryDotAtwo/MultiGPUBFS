# Choosing a fresh external comparison

The coordinator obtains the reference once per request. A proven full
sequence of layer sizes can price *work*. Only actual runs can price
seconds. Nobody needs to recognize the graph or the hardware by name.

## Before the first timing

For external pilots the native protocol retains 64 committed expansion
checkpoints (see `crates/mgbfs-runtime/src/segmented_distributed_native/packet.rs`).
The useful upper depth U is the shorter of the proven curve and that
protocol span. The lower depth L allows two disjoint timing blocks of
two transitions each when they exist. A shortened traversal can finish
earlier. For depth d define W(d) as the sum of input frontier sizes for
the first d expansions. The reported state limit includes the resulting
frontier as well.

Suppose cost has nonnegative setup, per-layer and per-input terms,
C(d) = s + a d + b W(d). Before a price is available the ideal depth
could lie anywhere from L to U. The worst multiplicative discrepancy
over those unknowns is exactly

    max(d/L, U/d, W(d)/W(L), W(U)/W(d)).

For fixed endpoints the cost ratio is a convex combination of the
component ratios. Each extreme is attained by keeping one component.
Monotonicity then gives the endpoints and setup contributes only one.
The smallest minimizer over integer d gives the cold comparison. This
is a minimax scheduling assumption under missing prices, with no prior
odds over future speeds.

On multiple hosts each fresh pilot has ordered ready and reaped writes.
The largest of the peers' faster write observations estimates how much
time even an optimistic two-launch comparison needs for just these
messages. The calculation omits reads and native work and carries no
latency guarantee. If the remaining budget cannot even fit this estimate,
only admission is available. Cached admission is reconsidered when the
live budget can fit a comparison. It is never a measured speed winner.

## After matched measurements

The caller's remaining deadline bounds all attempts. Charge the wall
time of repeating each measured prefix. The per-input and per-expansion
projections of the native portion bound the proposed extension under
the cost model. A resource witness, a retained completion or an archive
can be valuable for other reasons. Their decisions stay separate from
the balanced speed comparison.

For a fresh, non-reusable balanced comparison with matching layer
receipts, consider every affordable deeper integer horizon. For each
named alternative let Y denote its relative duration for a new block.
Conditionally model positive observed ratios as independent exponential
samples of a common rate. With the scale prior dλ/λ and n positive
observations of sum S, the rate posterior is Gamma(n, rate=S).
Predictive survival at y is (S/(S+y))^n. Integrating survival up to
the deadline charges cancelled trials. Switching receives credit only
where both the new work and the whole measured prefix can improve.

The score prices all other compulsory runs, including their launch and
replay costs, without treating alternatives as independent chances to
win. With two committed blocks require positive net value under both
pooled and latest-block rates. Without block stamps count just one
aggregate timing. Also require positive value when per-layer and
per-input costs are separated. Fit the two block totals, constrain both
coefficients to be nonnegative and preserve total time. Indistinguishable
widths or one aggregate retain the pure per-layer case for sensitivity.
Choose the largest worst-scenario net value. No positive score means
keep the current observation.

This model assumes a relative gain survives into production. A phase
change, transient contention, load imbalance or changing bandwidth can
break that assumption. Its calibration remains UNVERIFIED. The
[external scheduling checks](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51990725716)
and [replay checks](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51992275707)
exercise the decision with controlled times. They do not measure a
multi-node transfer or certify a traversal speed.

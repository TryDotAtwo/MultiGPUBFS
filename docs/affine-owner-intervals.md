# Comparing ownership maps for affine Push

A mixed-radix direct Push can use contiguous owner intervals in addition
to the cyclic assignment. The ordinary counts catalogue requires both
native capabilities on the target. It keeps the same coordinate origin,
generator labels, compiled transition program, three bit planes, compact
transport and route sizing as its cyclic control. Explicit conflicting
settings, layout transforms, archives, delegated parents, XOR-only
programs and single-GPU requests cannot take this path.

The native kernel reconstructs an interval parent's true ordinal before
applying the compiled transformation. It remaps a child ordinal to its
destination owner and local row before packet routing. The bounded
terminal sample reverses that map in the native runtime before affine
decoding. A different owner can expose a different subset when sampling.

## Logical crossing bounds

Let D equal q to the power d and W be the number of owners. Rank digits
are little endian. The following bounds count labelled edges, including
duplicates, on one expansion of every address.

* If the highest changing digit is i below d−1, all higher digits are
  fixed. A crossing requires a split aligned bin of width q^(i+1).
  Charge its entire width once per distinct split bin.
* A constant shift h of the highest digit first translates the address
  circle by h D/q. At most W min(h,q−h) D/q sources can cross a cut.
  This intermediate translation is a bijection. Any subsequent changes
  below the top digit can only contribute inside split bins of width
  D/q. Charge those once. For a dependent highest digit, allow D.
* For cyclic owners, convolve the exact multiplicities of integer digit
  differences h and h−q modulo W, weighted by the radix place. A row
  depending on other digits contributes zero to that difference if its
  place vanishes modulo W. Otherwise discard the label from the lower
  bound. Nonzero displacements count logical crossings. For a known
  topology, subtract all rows in same-node source owners for each
  displacement to bound unavoidable inter-node crossings from below.

The interval upper bound applies to subsets. The cyclic lower bound
requires the full address box. The latter may be larger than the orbit.
No bound predicts elapsed time, NCCL metadata, saturation or retries.
A strict gap qualifies an experiment. On known multiple nodes we also
require the interval upper bound to fit under the cyclic inter-node
lower bound. A model proposal cannot win admission alone.

## Price after a storage proof

When the native control stops at the first committed HASH conflict, keep
that proof and its full resident planes. Price one second layout on the
same machine, paying startup, admission, synchronization, prefix work
and return. Never launch if the measured control wall exceeds the
remaining caller budget. Use the same native stop for both trials.

The conditional model treats the unseen effective cost per expanded
state Y as an exchangeable draw from the observed positive block costs
of this same program. Under an exponential rate and the scale prior
d(rate)/rate, predictive survival at y is (s/(s+y))^k where k is the
number of blocks and s is the sum of their per-input costs. Use the
last block alone and both disjoint blocks separately. For elapsed
control cost per input p, W expanded inputs, overhead H and budget B,
charge the expectation of min(B,H+WY). Credit future work only for a
completed measurement Y below p if that layout effect persists.
Predict one more equal-depth block by the ratio of the last two,
bounded below by the committed frontier and above by the remaining
domain. Record the frontier-only and full-box sensitivities and the
break-even work. Require positive expected net savings under both rate
scenarios at the growth estimate. No probabilities are assigned to
the alternative workloads. This first-use model is uncalibrated.
Pure timing noise or load imbalance can eliminate the forecast saving.

Promotion requires matching actual coordinate and operator receipts,
prefix layers, batches, queues, launch geometry and installed resident
planes. Both post-start commits and whole native time must improve.
A timeout, refusal, incomplete receipt or conflicting timing keeps the
canonical plan. A layer disagreement remains a correctness error.
Production verifies the selected map again. Capacity evidence retains
UNVERIFIED speed status until a separate end-to-end comparison.

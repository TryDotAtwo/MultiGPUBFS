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

## Measured full traversals

[Controller run 51976808193](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51976808193)
installed both wheels from 1a95810 and ec29304 with one identical
recompiled Rust CLI and one identical SM86 shared library. The
[paired archive](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/64e53fd0f5bb7c7e4135f231f9fdafb2a8069828/runs/capacity-controller-51976808193)
and its [readout](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51979787676)
cover one before/after pair per preset on the same two RTX 3060 cards,
driver 570.133.07. Each fresh auto session warmed on a complete small
graph. Each timed call requested counts from the identity of UT(4,53)
with no archive. The two wheels used the same route and output limits.
The controller supplied the tested executable separately from the wheels.

| Preset and owner | API s | Pilot s | Native s | Native M states/s | API M states/s | Peak per GPU, GB | Concurrent GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| maxmemory cyclic | 449.141 | 8.359 | 439.240 | 50.461 | 49.348 | 5.552 / 5.552 | 11.103 |
| maxmemory interval | 79.158 | 14.200 | 63.265 | 350.344 | 280.002 | 5.552 / 5.552 | 11.103 |
| balanced cyclic | 466.906 | 2.231 | 463.308 | 47.839 | 47.471 | 5.315 / 5.315 | 10.631 |
| balanced interval | 89.261 | 7.673 | 80.176 | 276.446 | 248.310 | 5.870 / 5.870 | 11.741 |

All four searches exhausted the frontier, visiting 22,164,361,129
states at depths 0 through 78. In each pair all 79 layer counts agreed.
An independent enumerator checked depths 0 through 5. At depth 78
the count was 1,191,016, exactly the lower bound from the antipodes
of the projection onto the first superdiagonal. Each 1,000-row sample
was distinct internally and passed the matrix and antipode checks.
The bounded sample sets differed across owners. Their ordering and
membership are not a cross-layout contract. This check did not enumerate
and compare complete terminal sets.

The selector bought an extra same-depth layout probe. With identical
actual generation, the post-start prefix times fell from 4.235 to
0.712 s through depth 19 for maxmemory, and from 2.087 to 0.512 s
through depth 18 for balanced. The latter had a resident control and
an isolated alternative, a startup asymmetry addressed separately.
Both productions confirmed the selected layout and geometry. Full
API speedups including the extra probe were 5.674× and 5.231×
respectively. Native time includes communication and synchronization.
Memory is device-wide NVML usage sampled every 5 ms, in decimal units.
Balanced's concurrent peak rose by 1.110 GB. A single ordered pair
does not estimate timing variance, isolate individual kernel costs
or establish a speedup on another workload.

The logical bound for this program gave at least 43,492,331,272
cyclic and at most 2,509,470,712 interval crossings over the full box.
The actual payload counters summed to 87,823,862,416 and 2,491,605,682
eight-byte records, respectively. Neither interval rank padded the
payload. In both presets the payload changed from 702,590,899,328 to
19,932,845,456 bytes and peer sends from 253,725 to 19,302. NCCL
metadata added 2,029,800 and 154,416 bytes, respectively. These are
submitted bytes, not link counters. No inter-node comparison was made.
After the map change the final source tile still halved on both ranks,
motivating a [separate batch experiment](resident-route-batches.md).

# Automatic layer counts

These results apply to the source revisions linked below. The installed
release can predate them. Use the normal public session with automatic tuning,
no backend override and `save_all_states=False`. Archived traversal and path
queries have different output requirements.

## Coupled permutation factors

The `analytic_coupled_permutation` backend computes exact counts on the CPU.
The positions of each orbit form a block. A generator acting on one block
is local. Every other nonidentity generator is shared. Fix a word of shared
generators, preserving their order. Between two shared moves we can perform
any local words independently, since disjoint blocks commute.

For each block the solver stores the minimum number of local moves to reach
each concrete row. It starts with directed distances from the initial row.
For a shared step it permutes those distances and relaxes local edges to
closure. Two shared words with identical tables have identical continuations,
so only the shorter word is needed. For any state, minimize the shared word
length plus the sum of its local distances over the resulting tables.
Counting tuples of rows by their distance vectors counts a state once even
when several words minimize its distance. Backtracking recovers samples in
original coordinates. If the bounded search cannot establish closure or the
count convolution exceeds its budget, ordinary planning continues.

## Fixed device arenas

An admitted orbit traversal can certify its full domain and simultaneous
allocation by rank. A cheap initial prefix can earn one extra cold launch
slot to finish the traversal. A completed result must agree with prior
prefixes, the graph, allocation and output contract before reuse. The
selection reports `COMPLETE_FIXED_DOMAIN` and leaves relative speed unverified.
On a timeout the comparison still uses the original prefix.

After a bitmap memory refusal, a sparse growing prefix can leave only
growing histories to challenge a certified arena. The selector can skip
that final race (`SPARSE_GROWING_HISTORY_ONLY`). This is a capacity decision.
It does not prove that other plans would run out of memory.

## Installed-package evidence on two RTX 3060 GPUs

Each row compares warmed public calls on the same host. Times include
selection. These single pairs do not estimate variance.

| Workload | Source revisions | API seconds | Checks |
| --- | --- | --- | --- |
| [M2(13,1), balanced](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/ba603a03a638ac4f0605ad8dfd42198bc3ffea77/runs/m2-selector-4167-20261224) | 14394a7 → d889db9 | 48.63 → 4.46 | 88 counts against archived reference |
| M2(13,1), maxmemory, same archive | 14394a7 → d889db9 | 46.57 → 5.77 | 88 counts against archived reference |
| [M2(15,4), balanced](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/7e2d05ca7b19ef4e8f333a5e7dfa91c41c405960/runs/m2154-selector-e2a6-20261224) | 14394a7 → e2a6dfe | 181.85 → 96.38 | 110 counts against reference, 29 terminal states agree across runs |
| [M2(15,4), maxmemory](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/eed9995031b10cf1d3b1c701444b8167df92fc5b/runs/m2154max-selector-4ae2-20261224) | 14394a7 → 4ae2376 | 204.75 → 120.10 | 110 counts against reference, 29 terminal states agree across runs |
| [Globe(11,1), balanced](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/021db0b631886778b5e3badaa742f7ea98a752b9/runs/coupled-2874273-20261224) | e2a6dfe → 2874273 | 41.14 → 0.063 | 18 counts and last-layer sample against independent oracle |

The M2 gains came from selection. The Globe gain came from analytic counting.
On [Globe(15,1)](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/f992eee108e86d1fa7fd41206be0d82d5adda9d3/runs/globe15-2874273-20261224)
the same solver matched all 23 reference counts in a 0.337 s call. Neither
terminal set was independently checked at that size.

## Phased radix actions with resets

An action fixing the seed can still change a later layer. For each omitted
label the decoder proves either identity or return to the seed on every
reachable layer. Both properties are polynomial equalities in the decoded
index. Testing the first degree plus one consecutive values per layer
(or the entire shorter layer) suffices by finite differences over the
residue ring. The property must be consistent across all layers.

A shortest path never needs a reset. Longer labelled words split uniquely
at their last reset into an arbitrary prefix, the reset label and a suffix
starting at the seed without further resets. Identity labels in the suffix
leave the phase unchanged.

On the [capacity fixture](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/7c5696e48efea04934ca5202ae581db589eba24f/runs/capacity-4ae2-20261224)
at 4ae2376, balanced stopped at 12,582,912 states and maxmemory reached
31,800,006 using a mapped index. A separate [same-host comparison](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/efc405785a6bf71aa11883e3a4a5fb0f8cfea907/runs/phased-reset-f539-20261224)
of installed maxmemory builds c4b17a2 and f539fc4 took 60.95 s and
0.0147 s respectively. Both used a 510 MiB free target per GPU. Observed
free bytes differed by 917,504 per device. The same smaller warm-up graph
also switched to analytic execution. All 26 sizes and 1,000 terminal
samples passed the formula checks. Only one NVML sample was captured on
the CPU analytic call, so peak savings remain unverified.

## Explicit CSR measurements

The [SK-2005 results](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/84b2cba106c54951a4077a02cc808677036ade0a/runs/sk2005-csr-2ff5-20261224)
use the graph and CPU oracle described in
[sk2005.py](../benchmarks/preset-capacity/sk2005.py). The repeat traversal
checked all 57 sets covering 50,542,646 vertices. Development CLIs built
from 2874273 and 2ff5208 shared the same CUDA library. API time fell from
46.23 s to 10.51 s, including 41.67 s and 6.41 s respectively for the
slowest rank to verify its shard. Native traversal took 4.22 s and 3.80 s.
Simultaneous peak VRAM stayed at 17,591,304,192 bytes. Release integration
of the new CLI remains to be verified.

Separately, constructing the dataset from files took 38.16 s at 2ff5208
and 19.38 s at c4b17a2 with identical shard digests and dataset identity.
These times are outside the traversal calls. The existing opt-in sealed
snapshot took 4.05 s for a repeat traversal with the r28 runtime and
requires dedicated host memory.

## Dihedral multiset GPU traversal after dev73

The [native M2(15,4) comparison](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/da401a1d3061441bb87e54a24b292ad02f037f1e/runs/dihedral-rank-ae95628-20261224)
used the same two RTX 3060 GPUs, equal owner ranges and three bits per
state. Each separately compiled CUDA library ran a warm-up followed by
the full 54,486,432,000-state traversal, including transport. Selection
and Python setup were outside these timings.

| Kernel source | Full native seconds | Registers per thread |
| --- | ---: | ---: |
| c753805 baseline | 71.77 | 44 |
| 663737a fixed divisors and bounded products | 42.84 | 40 |
| ae95628 plus parallel token selection | 41.62 | 40 |

Each matched all 110 reference counts and the 29 terminal states of the
installed balanced run. Each sent 18,360,483,832 bytes and peaked at
10,844,766,208 bytes per GPU. A single comparison does not establish
the small incremental timing difference between the last two versions.

Numbering the suffix digits independently of the two anchors makes each
divisor constant. With r tokens left, products are bounded by r! times r,
which fits in 32 bits for r at most 11. Token selection compares the rank
slot against all packed prefix sums at once. With two anchors and degree
at most 17, the cumulative count fits in four bits. M2(17,14) exercised
the limit with two-bit storage and matched a CPU enumeration of all 45
layer sizes and the five terminal states.

The [two-bit pair](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/ccf2f533476ca321e7b556f59d7fc2ac090eacf2/runs/dihedral-two-bit-ae95628-20261224)
on the same M2(15,4) input took 95.48 s at c753805 and 58.49 s at
ae95628. It used the same compiler flags, owner boundaries and warm-up.
Each version peaked at 7,438,991,360 bytes per GPU and matched the
three-bit reference counts, terminal IDs and transmitted byte count.
Both pairs measure the standalone native function. Public API timings
require a package containing the new CUDA library.

### Screening a fixed arena under memory pressure

For counts-only requests, the cold screen can measure the baseline and
the fixed orbit arenas in the current cohort before attempting the
ordinary bitmap. A live bitmap memory refusal can end screening when the
measured prefixes agree, the frontier is growing, and the visited count
is below one percent of the certified domain. The domain must exceed the
sum of free bytes across ranks and the pressure shortcut must not bypass
a smaller certified coordinate domain. The comparison of states with
bytes is a scheduling heuristic, not a bitmap allocation formula.

The report distinguishes the attempted plans from
`screening_deferred_candidates`. In particular, a refusal of
`ranked_dense` says nothing definitive about a different owner map.
`SPARSE_FIXED_ARENA_BITMAP_REFUSED` records why screening stopped.
The capacity choice retains `speed_status=UNVERIFIED` because a matched
prefix cannot establish which plan would finish fastest.

On M2(15,4), balanced had 20 candidates and seven cold slots. Requiring
the entire catalog to fit those slots in 2f2d50e left all seven probes
in place (23.99 s). Restricting the scheduling decision to the actual
cohort in 0375932 took three probes (9.29 s), leaving 17 unmeasured.
The smaller-domain guard and truncated-catalog regression case were
added in 20cd500 after the measured build.

The installed CayleyPy benchmark ran on one 2×RTX 3060 host in separate
processes with an M2(7,2) warm-up, automatic selection, counts output
and a 350 s limit. Each row covers a full M2(15,4) traversal. Native
throughput counts distinct visited states.

| Preset | Python / SM86 runtime | API s | Selection s | Native s | Million states/s |
| --- | --- | ---: | ---: | ---: | ---: |
| balanced | c753805 / r1 | 95.93 | 23.70 | 71.15 | 766 |
| balanced | 0375932 / r1 | 81.78 | 9.29 | 71.42 | 763 |
| balanced | 0375932 / r2 | 51.43 | 9.19 | 41.16 | 1324 |
| maxmemory | c753805 / r1 | 119.51 | 24.01 | 94.42 | 577 |
| maxmemory | 0375932 / r1 | 102.17 | 7.32 | 93.79 | 581 |
| maxmemory | 0375932 / r2 | 63.95 | 7.23 | 55.64 | 979 |

The r2 wheel used the SM86 candidate index from 92f5676. The second
comparison changes both native components together. All eight runs,
including 2f2d50e, matched the archived 110 layer counts and agreed on
the 29 terminal states. Each sent 18,360,483,832 bytes in 10,532 messages.
The 5 ms API-wide samples peaked at 11,133,321,216 bytes per GPU
(22,266,642,432 simultaneous) for balanced and 11,368,202,240
(22,736,404,480 simultaneous) for maxmemory. Maxmemory also piloted a
three-bit arena. Its two-bit traversal does not establish a lower API
peak or additional capacity on this input.

[Measurements and benchmark source](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/e47ecc0bf6927b067c29ae908ba87850884cace5/runs/pressure-0375932-20261224)

### Avoiding the wider pilot's peak

In 05ff88d, maxmemory checks the bitmap before the three-bit pilot
when a certified two-bit allocation has matched the baseline on a
sparse growing prefix. If admission succeeds, the wider pilot remains
next. If the bitmap refuses memory and the screen can end, the wider
plan remains unmeasured. The report records the change of order in
`bitmap_before_wide_arena`.

The [same-host SM86 r2 comparison](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/884cd1843e0681f8b11ea14f145d8bb01164a453/runs/peak-05ff88d-20261224)
used the same M2(15,4) warm-up and output contract as above.

| Version | Pilots | Selection s | Native s | API s | Peak bytes per GPU | Simultaneous peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| e1e3f2c | 4 | 7.478 | 55.914 | 64.450 | 11,368,202,240 | 22,736,404,480 |
| 05ff88d | 3 | 5.377 | 55.822 | 62.252 | 7,962,427,392 | 15,924,854,784 |

Both traversals matched all 110 reference counts and agreed on the
29 terminal states, 10,532 messages and 18,360,483,832 transmitted
bytes. The lower physical peak applies to the whole API call. Both
versions completed, so this pair cannot establish increased capacity.

### Pricing an optional balanced candidate

The `paired_rate_v3` model in [pilot_value.py](../multigpubfs/pilot_value.py)
applies only to optional competitors in an automatic, counts-only
balanced screen. Required controls stay in the schedule. The [capacity
recovery measurements](resident-capacity-recovery.md) did not invoke this
model. Their timing says nothing about the accuracy of its predictions.

Use the same committed layers for each candidate and the measured leader.
A timed-out or trimmed attempt can contribute to a prefix comparison but
cannot price a complete replay. For each of two consecutive blocks, let
`r` be candidate seconds divided by leader seconds. The persistent
scenario retains both ratios. The reset scenario keeps only the last
one. An observed change from slower to faster prevents deferral.

Given a rate λ, model a positive ratio by an exponential distribution
with mean `1/λ`. This is the maximum entropy density on positive values
at a fixed mean. Conditional independence of the ratios and this choice
of likelihood are assumptions. Multiplying the scale-invariant reference
prior `dλ/λ` by the likelihood of n observations with sum b gives a
Gamma posterior with shape n and rate b. The posterior is proper after
one observation. Its probability of a faster mean is the mass above
λ = 1. This quantity is conditional on the model and remains uncalibrated.

For a new ratio Y, predictive survival at y is `(b/(b+y))^n`. Charge
the measured prefix replay plus the integral of survival up to the
remaining time limit, expressed in units of projected leader time.
A timeout pays the entire slot and leaves the leader in place. A finished
block with observed ratio y gives a posterior mean production ratio
`(b+y)/n`. Credit a potential switch only when replay and projected expansion
together favor the challenger. Actual selection uses the measured result. The one-block
reset has an infinite unconditional predictive mean, so only the capped
trial and the decision after a completed observation are priced.

The report records ratios, win probabilities and net savings in seconds
for a plateau and continued growth. Preserve the current ranking when
the scenarios disagree. Before deferral, allow even a free challenger
suffix over the entire remaining domain at the measured leader rate.
That rate may change. The comparison cannot certify future throughput
or that the whole domain is reachable. The separate completion and retry
models below retain their own assumptions.

### Pricing a retry after a time limit

The branch now uses [committed-block pricing](committed-pilot-pricing.md)
for fresh attempts and live continuation. The measurements and the
discrete model below describe the historical builds in the tables.

The balanced and maxmemory selectors can try to finish a counts-only
pilot in a certified, fully allocated arena. In 852f8a2 the initial
5.5 s attempt keeps the previous eligibility rules. Early estimates
in `bayesian_completion` are diagnostic. At db9a341 an early prediction
suppressed cheap completions on two matching graphs, increasing API
time from 2.86 to 58.62 s and from 5.40 to 45.17 s. Sparse layers were
poor predictors of dense traversal speed.

A soft timeout can return actual committed layers. In 852f8a2, given a matching
certified domain, `completion_retry` divided that work into two blocks
of roughly equal numbers of expanded states. The first sets the time
scale. The second updates a discrete distribution of per-state costs.
An optional fresh launch must have positive expected savings under two
noise assumptions and use at most half the remaining screening time.
The model charges the whole restart. Only verified exhaustion can
replace production. The price of continuing the screen is estimated
from remaining cold slots and the measured first launch. This estimate
is uncalibrated. No graph names, benchmark answers or GPU names enter
the decision. That build used one-step decisions. Conditional
two-probe planning is covered by model tests only.

The table gives elapsed seconds for the public balanced counts API on
two RTX 3060s. Each comparison used the same physical host, warm-up,
graph and SM86 r2 runtime with 09f11fa and 852f8a2. Each cell is one pair.
Matching and reflection were development inputs. The policy was frozen
before running chord and two swaps. All four families use the same
dihedral arena implementation.

| n, k | Matching | Reflection | Chord | Two swaps |
| --- | --- | --- | --- | --- |
| 12, 1 | 2.19 → 2.28 | 1.58 → 1.69 | — | — |
| 13, 1 | 5.40 → 5.33 | 4.43 → 4.46 | — | — |
| 13, 2 | — | — | 4.45 → 4.55 | 4.80 → 4.79 |
| 13, 3 | 2.86 → 2.87 | 2.17 → 2.12 | — | — |
| 15, 6 | — | — | 3.63 → 3.61 | 3.41 → 3.48 |
| 15, 5 | 50.19 → 15.87 | 87.53 → 14.38 | 56.65 → 17.05 | 90.49 → 18.21 |

Only the final row needed the extra launch. All 14 pairs matched every
layer count and the expected total n!/k!. Seven pairs had matching
nonempty terminal hashes. Six more had matching saved state samples on
the reflection/two-swaps host. Matching (13,1) lacks a terminal check.
For two swaps, the original small warm-up was refused. Both timed builds
used the reflection warm-up instead. The original warm-up completed
separately at 5535e6c with 2,520 states. The two archives include the
actual benchmark scripts, the first policy's regressions and the retry
decisions for [matching and chord](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/0c6e05e592dd62edcf27da64396aff12ecd67376/runs/bayes-852f8a2-a-20261224)
and [reflection and two swaps](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/d02848d71a6f56574230e157c542b29609fdbaf4/runs/bayes-852f8a2-b-20261224).

### Keeping a live traversal at the observation deadline

In the historical local balanced counts comparison below, a certified fixed
allocation with a synchronous commit callback could price an extension
before releasing its frontier.
The callback uses two committed blocks and charges replay to the stop
branch. Only a positive estimated gain under both noise assumptions
extends the soft deadline, once, inside the original screening budget.
The estimate assumes the remaining domain is reachable. Its probability
calibration is unverified. Explicit depth, archive, cluster and capacity
recovery paths do not use this extension.

One warm installed API pair per case compared 0ab4e78 to ef0b919 on
the same host within each family, with the same SM86 r2 runtime and two
RTX 3060 devices. Times include selection and result reuse.

| Action | n,k | API seconds | Native seconds | Committed layers at extension |
| --- | --- | --- | --- | --- |
| Matching | 17,8 | 14.434 → 9.052 | 7.417 → 7.438 | 90 |
| Matching | 15,5 | 15.416 → 10.076 | 8.186 → 8.230 | 80 |
| Matching | 17,9 | 2.303 → 2.273 | 0.872 → 0.883 | none |
| Chord | 17,8 | 15.675 → 10.314 | 8.080 → 8.120 | 85 |
| Chord | 15,5 | 16.903 → 11.663 | 9.164 → 9.181 | 75 |
| Chord | 17,9 | 2.859 → 2.853 | 0.919 → 0.913 | none |

All pairs matched layer counts, n!/k!, per-device sampled peaks and bytes
sent. Five matched terminal hashes. Matching (17,8) matched saved samples
only. All six selected the same backend, so these measurements establish
avoided replay within that backend. They do not validate cross-backend
ranking or speed transfer to different hardware.
Archived inputs and measurements are available for
[matching](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/17639082630785bacff76735abf1eab4d90ca5dd/runs/transfer-ef0b919-a-20261224)
and [chord](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/8dfc081e69a1c65020a298cd112a90cb56fbe288/runs/transfer-ef0b919-b-20261224).

## First live arena, installed API comparison

Compared 793064a with 58d6ed0 (selector 82408a9) using the same dev74
manifest from 58d6ed0. The benchmark used a warmed open_session, automatic
balanced counts and two RTX 3060s on one host per family. Each row is one
paired observation in seconds. Pilot time includes the returned traversal
when it finished during selection.

| Family | n,k | API | Selection | Native BFS |
|---|---|---:|---:|---:|
| Matching | 15,5 | 15.953 → 9.623 | 15.309 → 8.973 | 8.028 → 8.052 |
| Matching | 17,8 | 9.749 → 8.715 | 9.215 → 8.227 | 7.448 → 7.437 |
| Matching | 17,9 | 2.932 → 2.124 | 2.449 → 1.655 | 0.870 → 0.869 |
| Chord | 15,5 | 45.583 → 11.450 | 34.198 → 11.176 | 10.609 → 10.631 |
| Chord | 17,8 | 10.296 → 9.591 | 10.049 → 9.340 | 8.807 → 8.810 |
| Chord | 17,9 | 2.251 → 1.753 | 2.000 → 1.500 | 0.974 → 0.983 |

All six completed in one candidate attempt without triggering the live
extension decision. Chord (15,5) previously ran seven prefix trials before
production. The sampled peak fell by 216 MiB per GPU there and stayed
unchanged elsewhere. Sent bytes, layer sizes, n!/k! totals and reported
CUDA library hashes matched within each pair. Matching (17,8) had equal
saved samples only. The other five pairs had equal terminal hashes.
The reports lacked native executable hashes. These runs measure avoided
selection work. Bayesian extension, cross-backend ranking and the newer
CUDA source remain unverified by this comparison.

[Matching archive](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/e787c44fa2d04b00f09e233af98df4fb63d888bc/runs/transfer-58d6ed0-a-20261224)
and [Chord archive](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/fb49a0b22a67468da443b3544c04dd5a7d7a5954/runs/transfer-58d6ed0-b-20261224).

## Even cycles with repeated labels

The [installed API comparison](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/df1dd611ba32b49363935117ca2a820b0d29a50e/runs/transfer-815b0db-a-20261224)
of 58d6ed0 and 815b0db used one warmed pair per graph on the same two
RTX 3060s. Both versions excluded the live orbit engine. Neither pair
measures the conditional extension. Native and CUDA hashes matched.

| Graph | API seconds | Selection seconds | BFS seconds | States |
|---|---:|---:|---:|---:|
| Matching (16,6) | 302.284 → 299.840 | 63.601 → 63.681 | 237.701 → 235.168 | 29,059,430,400 |
| Chord (16,6) | 36.188 → 36.044 | 33.813 → 33.658 | 1.443 → 1.473 | 90,316,800 |

All 115 and 69 layers respectively agreed, as did the complete final
sets of 12 and 2 states from the reports matching those layers. Traffic
was unavailable. The original benchmark asserted full permutation
reachability on Chord after saving each report. This assertion failed.
The independent generator check in verify_orbit.py confirmed both totals.
The chord transpositions preserve two parity classes whose assignments
can be swapped, giving two times (8! / 3!) squared.

The subsequent codec uses three singleton labels on an even cycle.
When the first pair is opposite, the third label chooses the canonical
semicircle. Its position and the rank of the remaining multiset fill
exactly half a normal separation block. The other separations keep their
ordinary rank. Older libraries lack the antipodal capability and cannot
admit this plan. The table above predates the codec.

## Antipodal codec and conditional continuation on two RTX 3060s

All rows used the same physical host and the SM86 dev75 candidate manifest
(native-runtime-sm86-20261224-r3), installed from GitHub with automatic
balanced counts. Each traversal used a fresh session with a warmup. The API
timer includes selection. A returned pilot also contributes its BFS time to
selection. Each row is one full traversal, with no uncertainty interval.

| Graph (16,6) | Revision | API s | Selection s | Native BFS s | Peak bytes by GPU | Candidate bytes |
|---|---|---:|---:|---:|---|---:|
| Chord | 815b0db | 35.855 | 33.536 | 1.438 | 10737811456 / 10737811456 | 1436774400 |
| Chord | 83d0653 | 3.344 | 2.714 | 1.819 | 6396641280 / 6396641280 | 45158400 |
| Matching | 815b0db | 299.673 | 63.434 | 235.265 | 7327776768 / 7338262528 | 247973806032 |
| Matching | 83d0653 | 76.611 | 52.841 | 22.200 | 6778322944 / 6778322944 | 8492252144 |
| Matching | 324aa44 | 23.679 | 23.001 | 22.040 | 6396641280 / 6396641280 | 8492252144 |
| Reflection | 83d0653 | 20.509 | 19.738 | 18.788 | 6396641280 / 6396641280 | 8451717104 |
| Reflection | 324aa44 | 20.450 | 19.692 | 18.834 | 6396641280 / 6396641280 | 8451717104 |

The [codec comparison](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/5f385705c0e924f9ecfaccfc43e6c0c365011f3e/runs/transfer-83d0653-a-20261224)
matched every layer and the complete final sets on Chord and Matching.
The baseline used generic bitmap execution. The new route used the
antipodal codec. CUDA hashes matched. The orbit backend did not report
an executable hash. Traffic counts logical candidate bytes from the
returned traversal only. The baseline counters were extracted from the
matching per-rank reports after execution. NCCL metadata is separate.
These are sampled per-device memory peaks, not simultaneous sums.

The [Matching continuation comparison](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/260afcad946bea4a0fd257f3f512d239fd6bc594/runs/extension-324aa44-20261224)
used the same 83d0653 observation as its reference. Both decisions saw
25,164,988,589 expanded states at layer count 98. The older policy stopped
on a 0.460 s layer against a 0.421 s threshold, then repeated the traversal.
The revised model prices false stops under two noise assumptions and uses
the remaining live window without reserving time twice. It extended the
existing traversal by up to 7.49 s. Returning this result saved 52.93 s
of API time, including avoided alternative pilots. The modeled gain of
19.09–19.44 s covered replay only. This single observation cannot calibrate
the forecast. On the [Reflection comparison](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/1bf0969aa7dbe9ae88e0b96333eaf7d5cb7046f6/runs/reflection-324aa44-20261224)
both runs finished before the extension decision. Both comparisons matched
layer sizes, complete terminal set hashes, candidate bytes and CUDA hashes.

### Reachable block storage and replay cost

The [installed API comparison](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/1144ed8514c7c35887707e994d7b2781e1791bdc/runs/transfer-1793d00-a-20261224)
uses one pair of RTX 3060s and the same SM86 r4 CUDA library. Each entry
is one warmed balanced call in seconds, in execution order. The revisions
are 8f3f21e (ambient), 7501630 (compact) and 1793d00 (replay changes).
Use benchmarks/preset-capacity/pilot_transfer.py chord with --cases n,k
and --separation d (omit for the default distance of two).

| n,k,d | States | Ambient API | Compact API | Revised API | Native BFS in the same order |
|---|---:|---:|---:|---:|---|
| 16,6,2 | 90,316,800 | 3.262 | 1.520 | 1.591 | 1.815 / 0.152 / 0.149 |
| 12,3,3 | 82,944 | 1.303 | 1.338 | 1.305 | 0.056 / 0.049 / 0.048 |
| 12,4,4 | 10,368 | 1.426 | 1.290 | 1.267 | 0.052 / 0.047 / 0.047 |

All three comparisons matched layer sizes, both terminal hashes and CUDA
hashes. Executable hashes were unavailable. An independent Python traversal
also checked every layer size and the final set on the two smaller cases.
The first case reduced slots from 29,059,430,400 to 90,316,800. NVML peaks
on each card fell from 6,398,738,432 to 962,920,448 bytes, simultaneous
sums from 12,797,476,864 to 1,925,840,896 bytes at 5 ms sampling.
Messages fell from 3,234 to 122 with 45,158,400 candidate bytes unchanged.
Selection took 2.654 / 0.885 / 0.912 s including the retained traversal.
These measurements do not establish a separate speedup from replay changes.

For 16,4,2 at 1793d00 both presets finished 812,851,200 states with matching
layers and terminal set, using a compressed domain instead of 871,782,912,000
ambient slots. Balanced and maxmemory respectively took 2.151 / 9.698 s
API, 1.631 / 9.191 s selection and 0.873 / 0.863 s native. Per-card peaks
were 1,101,332,480 / 1,336,213,504 bytes on both ranks. Each sent 406,425,576
candidate bytes in 275 messages. A hash pilot consumed 5.599 s in maxmemory.
Balanced succeeded, so this case does not establish recovery after a capacity stop.

### Open investigation — maxmemory recovery after pilot refusal (2026-12-24)

Revisit when integrating Bayesian planning into capacity recovery. In
`dd42eee` (dev76), `capacity_recovery.py:92,322–369` groups bitmap plans
without route geometry and ranks unmeasured bitmaps by domain × bits.
Only full BFS times enter that ranking. Comparable prefix timings do not.
`production_selection.py:775–787` takes the first eligible recovery choice
before the warm proposal check. Review both pilot replanning and production
restart. Preserve mandatory controls and live admission.

Reproducer: UT(4,m), identity start, six generators I ± E(i,i+1) modulo m,
two 12 GiB RTX 3060s, tune=auto, preset=maxmemory, save_all_states=False,
max_seconds=600. On the same dev76 host, m=41 finished depth 60 with
`ranked_dense_affine_matrix_sparse_normal_geometry` (33.11 s native,
143.33 s API). For m=53 this plan appeared in attempts. The returned
`ranked_dense_affine_matrix_sparse_colors` was absent from that list.
Recovery was INCOMPLETE, with DEADLINE at depth 22 (1,039,120,187 states,
600.53 s native, 711.13 s API). The same final plan and depth occurred
on dev50 on another host. These are diagnostic examples only.

The original refusal and the effect of route geometry remain unknown.
The three planes alone require 3.87 GiB per GPU at m=53. This does not prove
the entire plan fits. The summary omitted per-attempt reasons. As shown in
`api.py:96–112`, INCOMPLETE alone cannot distinguish PILOT_REPLAN from a
production restart. Preserve full execution_selection and capacity_recovery,
including pilot_stop, admission errors, rank allocations, queues and batches.
Compare bit width and routing independently on the same host and matched
layers. Check API time, physical peaks, traffic and exact output. Determine
whether distinct viable routes were dropped and price recovery using the
remaining budget, completion probability and comparable observations.

### Follow-up on 26 December 2026

[Recovery after a hash capacity stop](resident-capacity-recovery.md)
records the new same-host comparison, including per-attempt stops, rank
peaks and a completed run. The older refusal lacked those details. The
new comparison does not isolate bit width from routing or establish the
cause of the older refusal.

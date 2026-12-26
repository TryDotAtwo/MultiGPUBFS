# Resident capacity checks and recovery

## Decision in the public session

In an automatic layer-count screen, a reference may return a committed
prefix and a native hash capacity stop. Its wall time includes a failed
layer. There is no full reference time to use for a slowdown guarantee.

Starting with [3771828](https://github.com/TryDotAtwo/MultiGPUBFS/commit/37718289e0244bb04b392564e48a973f71946b4c),
the next independent direct coordinate plan can ask for the first layer
beyond that stop. The depth comes from this call. The existing pilot time
limit still applies. This order applies to maxmemory. The pilot must
return a layer-limit receipt at the requested depth.

In [8231b72](https://github.com/TryDotAtwo/MultiGPUBFS/commit/8231b72b1a1dc6214280977592da2b14a3eeb2a7)
balanced can evaluate the same condition when the direct plan ran first.
The second pilot must still supply the typed resource stop. The direct
plan must have committed more layers, with live timing at the boundary.
A native deadline can leave such a checkpoint. A hard wall timeout without
a report cannot. Only the committed layers enter the coverage check.

Both decisions require an automatic screen without an explicit pilot
depth, archive, manually ordered first probe, pressure screen or admission
fallback. Check every overlapping layer, the native coordinate
certificate, direct generation, actual batch and queue geometry and the
installed bitmap on every rank. For a cyclic partition of a domain of
size D over w owners, logical owner i has
`floor(D / w) + (i < D mod w)` rows. With r rows, three bit planes
require `24 ceil(r / 64)` bytes. A packed two-bit array requires
`8 ceil(r / 32)` bytes. The native receipt must show all rows, the
correct rounded storage, a permutation of the owners and no rank cap.
The size of these planes by itself says nothing about scratch, route
queues or available device memory.

Only after successful execution and these checks does the selector skip
further capacity probes. `final_round_skipped` records
`RESIDENT_DOMAIN_BEYOND_CAPACITY_STOP`. Production starts from the seed,
readmits the plan and checks its placement and the shared layers.
`production_resident_planes_confirmed` records that check on the physical
layout. `production_prefix_confirmed` also gates performance-profile reuse
and stays false for this unmeasured fallback. The result carries
`CAPACITY_FALLBACK_UNVERIFIED` and no speed guarantee. Completion is determined
by the traversal itself. A complete resident allocation cannot guarantee
that the search will finish within the caller's deadline.

The recovery catalogue distinguishes resolved route geometry, index policy,
active-index settings, transport and owner partition. Separate changes in
the same comparison also restrict profile reuse to the exact workload,
account for background VRAM by rank when comparing Registry peaks and allow
reversals in the optional balanced pilot model. The latter has uncalibrated
cost priors. Neither capacity shortcut makes a Bayesian speed prediction.

## Excluding an unpacked device HASH before launch

For automatic local layer counts, the public session can reuse the HASH
admission plan and device inventory. The selector can try an independent
direct Push first when its certified coordinate domain exceeds the most
optimistic capacity of the ordinary resident HASH. A coordinate domain
is an upper bound on the reachable states. **It only orders the probe.**

Use `elements` and `state_bytes` from the admitted native reference on
each rank, after any certified coordinate reduction. Using the public
state width here could exclude a HASH layout that fits. Let
`B = elements * state_bytes + 12`. A sorted segment stores the state,
an eight-byte key and a four-byte position per row. The unsorted table
requires at least as much storage. With total CUDA device capacities `T_i`,
even perfect placement permits at most `H = sum_i floor(T_i / B)` rows.
The bound credits every byte of every device, including memory that is
currently in use. It ignores queues, scratch, reservations and skew.
It requires the matching native rank plans, graph and device order.
Host or disk history, alternative resident encodings and unknown layouts
do not get this bound.

For committed global layer counts let `C` be their sum and `L` their
maximum. Append-only storage needs at least C rows. Rolling storage uses
three equal banks for every owner. Each owner's bank capacity must cover
its share of the largest layer, so the total allocation needs at least
3L rows. The sufficient exclusion test is

```text
min(C, 3L) > H    iff    C > H and L > floor(H / 3)
```

The right-hand form avoids multiplication overflow. Equality cannot
exclude the reference. Ranks agree on H in the existing launch descriptor.
Each checks the same committed global counts at the layer boundary, after
the stop vote and exact domain exhaustion. No extra collective is needed.
Only a bitmap counts pilot can emit `PROFILE_HASH_FOOTPRINT`. The selector
recomputes the bound, checks the shared CPU prefix and verifies the
installed planes, batches and queues on every rank. The receipt records
`HASH_STORAGE_LOWER_BOUND`, `hash_storage_proof` and
`FIXED_DOMAIN_CAPACITY`. It makes no claim of a native HASH refusal,
an optimal peak, or completed traversal. The bound applies only to the
specific unpacked HASH reference.

Without the native capability, maxmemory keeps the previous order.
Balanced may use a direct prefix it already collected. If the first
maxmemory pilot times out without a report and the HASH then returns
a typed capacity stop, the remaining screen budget can fund one strictly
shorter trial to the first layer beyond that stop. A timeout supplies
no counts.

Production starts from the seed with a fresh admission. A bitmap run
can change the legacy HASH row estimate after readmission. Confirmation
still requires the same actual planes, owner map, batch and queue, all
other launch dimensions and the shared layer counts. The result carries
`speed_status=UNVERIFIED` and is excluded from performance caching.

### Replay on archived inputs

[Tracing the installed public API and replaying both GPU archives](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51953522189)
used the candidate wheel and CLI at 4df550d from the
[controller bundle](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51952706486).
On a hosted CPU runner the test supplied a two-device inventory
(12 GiB total per device, 11 GiB free and 2 GiB reserve). It stopped
immediately after the first `launch.json` was written. The ordinary
`open_session` path selected a direct bitmap pilot with a depth cap of 32
from 45 candidates for maxmemory and 27 for balanced. Each first launch
carried its own `profile_hash_row_ceiling`.

| Public call | Native elements | Minimum HASH bytes per row | H in rows |
|---|---:|---:|---:|
| UT(4,41) and UT(4,53), maxmemory | 12 | 108 | 238,609,294 |
| UT(4,53), balanced | 16 | 140 | 184,070,026 |

The [earlier replay](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51947909354)
used the original 16 elements for both presets. Its maxmemory ceiling
was too low. Here the first column stays fixed under every generator.
[Coordinate compilation](../multigpubfs/traversal_coordinates.py)
removes that column for automatic maxmemory on these inputs. The new
replay matched the public graph digest, device totals, native element
count and element size to the archived reports, then applied each
launch's bound to the corresponding direct pilot. Both long prefixes
still first exclude the reference at depth 19.

| Archived direct pilot | Minimum rows at depth 18 | Minimum rows at depth 19 | First exclusion |
|---|---:|---:|---:|
| UT(4,41) maxmemory, 27dc2fb | 167,251,995 | 262,629,333 | 19 |
| UT(4,53) balanced, 8231b72 | 181,950,403 | 307,615,837 | 19 |
| UT(4,53) maxmemory, 3771828 | 181,950,403 | unavailable | none in this prefix |

The last pilot stopped at depth 18. The balanced trace cannot supply a
missing maxmemory observation. These replays do not measure API time,
physical peak memory or throughput of the changed selector on GPUs.

The [production replay before the admission fix](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51948020497)
rejected the first case because the legacy HASH estimate on each rank
moved from 23,912,352 to 29,784,378. Bitmap storage, owners, batch 174,762
and queue 524,286 matched. The [corrected replay on 4df550d](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51953522189)
confirmed both long prefixes against the recorded production layouts
and preserved the unverified speed status. It used original rank plans,
segment receipts and production counts with a reconstructed selection
record. It did not rerun the GPU traversal.

The [dedicated controller](../scripts/vast_bfs/README.md) prepares a
paired public API measurement. For a GPU comparison against [2824642](https://github.com/TryDotAtwo/MultiGPUBFS/commit/282464219f629f56cb0014ebc6f7494d3b1f490f),
build each native executable from its own revision with the same CUDA
configuration. Check that the candidate advertises
`graph_profile_hash_footprint_v1`. A previously published binary lacks
the new boundary stop. Use the same public session, input, matched device
placement and sampling scope as below. Record the first pilot and its
committed counts, any subsequent reference launch, and the terminal
result. Compare wall time and simultaneous peak over the full API call.

## Measured storage boundary on 26 December 2026

The [BFS controller](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51959788319)
installed 2824642 and 4df550d separately on one host with two RTX 3060
cards, 12,288 MiB each, 170 W limits, driver 570.133.07 and Python 3.11.18.
Both used the same SM86 CUDA library. For each preset the baseline ran
first, then the candidate. Each call warmed its session on UT(4,3) before
timing UT(4,53) with the same six signed moves and identity start.
The public session chose the plan. No additional load was injected.

- [Public measurements and terminal samples](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/dd46824b1450da002333296e70626edfdc0a5320/runs/capacity-controller-51959788319)
- [Matched calls, transfer counters and potential interval cuts](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51963770371)

| Preset | Revision | API s | Selection s | Native s | Native M states/s | GPU 0 peak B | GPU 1 peak B | Peak B in one poll |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| maxmemory | 2824642 | 457.77 | 23.97 | 432.41 | 51.258 | 12,617,777,152 | 12,605,194,240 | 25,195,708,416 |
| maxmemory | 4df550d | 425.85 | 8.50 | 415.92 | 53.290 | 5,551,554,560 | 5,551,554,560 | 11,103,109,120 |
| balanced | 2824642 | 478.75 | 39.74 | 437.68 | 50.641 | 10,737,811,456 | 10,737,811,456 | 21,475,622,912 |
| balanced | 4df550d | 451.68 | 2.45 | 448.05 | 49.468 | 5,315,493,888 | 5,315,493,888 | 10,630,987,776 |

All four calls exhausted the frontier after 22,164,361,129 states
at depth 78. Each pair matched all 79 counts. Independent row operations
checked the first six counts. All four terminal samples of 1,000 distinct
rows agreed and satisfied the projection test. They cover a subset of
the terminal layer of 1,191,016. The nominal 5 ms device-wide NVML
sampling covered the whole API call, including all pilots. Every call
started at 712,245,248 bytes per device. The highest simultaneous sample
fell by factors of 2.27 and 2.02 respectively.

The [native inventory](../crates/mgbfs-runtime/src/generic_session.rs)
reported 12,499,812,352 total CUDA bytes per rank. The selector used that
total, including allocated bytes. The 12 GiB replay input and device-wide
NVML counters have different scopes. This explains why the live
balanced pilot crossed its ceiling one layer earlier than the replay.

| Preset | Row B | Ceiling H | Stop depth | Committed C | Largest layer L | min(C, 3L) |
|---|---:|---:|---:|---:|---:|---:|
| maxmemory | 108 | 231,478,006 | 19 | 307,615,837 | 125,665,434 | 307,615,837 |
| balanced | 140 | 178,568,746 | 18 | 181,950,403 | 79,829,152 | 181,950,403 |

Each baseline paid for a HASH pilot that returned RESOURCE_10. Each
candidate stopped its only pilot at PROFILE_HASH_FOOTPRINT and verified
the planes and geometry again in production. The maxmemory pair used the
sparse affine program with normal route geometry. The balanced pair used
the tagged affine program. The selected production route stayed unchanged
within each pair. The API savings were 31.92 s and 27.07 s. Selection
accounted for 15.47 s and 37.29 s. In balanced, native time rose by 10.37 s.
One pair per preset cannot attribute the native variance to the selector.
The capacity decision keeps its unverified performance status. These
measurements predate the [live pilot pricing change](committed-pilot-pricing.md).

### A bound on the next placement experiment

Every production call submitted 702,590,899,328 candidate bytes, equally
split between the senders, plus 2,029,800 metadata bytes in 253,725 NCCL
sends. Each remote row used one eight-byte owner-local ID. This measures
submitted payload. It does not measure link utilization.

For a radix q, let B be the number of ranks per value of the highest
digit, so D = qB. Under w balanced contiguous owner intervals, consider a
label translating just that digit by h modulo q. First hold all lower
digits fixed. A crossing can occur only within `min(h,q-h) B` ranks
of a cut on the circle. Count at most w cuts including the wrap.
If a label also changes lower digits, add B per distinct highest-digit
bin split by an internal cut. Only these bins can change the owner again.
Cap the result at D and use D for any label whose highest digit is not a
translation. Summing over labels includes multiplicity. The bound counts
one expansion per state. A reachable subset can only reduce the count.

For this certificate B = 53⁵. Two labels translate the highest digit by
one unit in opposite directions and leave the lower digits unchanged.
Four alter only lower digits. There is one split bin. This yields at most
8B = 3,345,563,944 cross-owner candidates, or 26,764,511,552 bytes at
the same ID width. The 87,823,862,416 cyclic sends are measured records.
The interval value is an upper bound on logical crossings. It gives no
speed ratio, message count, load balance or guarantee of a legal binary.

## Measurements on 26 December 2026 before the storage bound

Each pair used two 12 GiB RTX 3060 GPUs, the same SM86 artifacts and
one warmed run per input and revision. Both installations reported the
same native executable and CUDA library digests. No artificial memory load
was added. The pilot phase is separate from the production deadline.

[Host A measurements and benchmark sources](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/890991f60776bede8be5a5a8b71dfa1d2e2e6cf2/runs/ut-capacity-3771828-20261226-a)
cover the 41 comparison and the 53 preset and balanced comparisons.
[Host B measurements and benchmark sources](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/388ce0224311ff4ca9b75f7f0901910679c9a6f7/runs/ut-capacity-3771828-20261226-b)
cover the clean 53 maxmemory comparison. Each archive includes
`provenance.json`, full selection attempts, physical measurements,
the traversal counters and the sampled rows used by the independent check.

| Host and input | Commit | Preset | API s | Selection s | Native s | Depth | States | Native M states/s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A, UT(4,41) | 27dc2fb | maxmemory | 106.41 | 73.38 | 32.10 | 60 | 4,750,104,241 | 148.0 |
| A, UT(4,41) | 3771828 | maxmemory | 52.68 | 19.42 | 32.35 | 60 | 4,750,104,241 | 146.9 |
| B, UT(4,53) | 27dc2fb | maxmemory | 710.73 | 108.73 | 600.08 | 22 | 1,039,120,187 | incomplete |
| B, UT(4,53) | 3771828 | maxmemory | 209.51 | 18.06 | 189.97 | 78 | 22,164,361,129 | 116.7 |
| A, UT(4,53) | 3771828 | balanced | 325.88 | 109.33 | 215.69 | 78 | 22,164,361,129 | 102.8 |
| A, UT(4,53) | 3771828 | maxmemory | 216.86 | 19.40 | 196.53 | 78 | 22,164,361,129 | 112.8 |
| A, UT(4,53) | 8231b72 | balanced | 253.12 | 36.82 | 215.48 | 78 | 22,164,361,129 | 102.9 |

On A at m=41, all 61 layer counts and both samples of 1,000 terminal states matched.
Selection went from four launches to two. Both traversals sent
75,076,700,608 candidate bytes in 54,419 NCCL sends. The API improvement
comes from selection. The native times differed by less than one percent.

On B at m=53, the hash reference hit its series limit at depth 17. The
old version exhausted the wall allowance of all three remaining probes
without usable receipts. Its pilot replan started a two-bit route with
batch 682 and queue capacity 2,048. It made 2,432,048 NCCL sends before
the deadline. The new version checked depth 18 with a three-plane arena
and kept normal routing. All 23 common counts matched. The completed run
sent 702,590,899,328 candidate bytes in 253,725 sends. The work differs,
so the two API times do not define a full-traversal speed ratio. The pair
changes both the frontier representation and the route. Neither change
alone has an isolated speed measurement.

The corresponding full calls on A with both presets established that
balanced could already finish. This case demonstrates recovery from a
maxmemory regression. It cannot establish an increase in the largest
graph that fits. A separate old m=53 run on A shared part of its pilot
window with an unrelated GPU admission attempt. It is diagnostic only.

In the balanced pair on A, the direct plan committed depth 26. The hash
pilot stopped at depth 16 on the segment budget. The follow-up skipped
two probes that had previously timed out, saving 72.5 s of selection time.
All 79 counts and the 1,000 sampled terminal rows matched between presets
and balanced revisions on A. The 1,000-row sample digest also matched B.
These calls did not enter the optional Bayesian challenger branch.

| Host, input, preset, commit | GPU 0 peak bytes | GPU 1 peak bytes | Maximum sum in one NVML poll |
|---|---:|---:|---:|
| A, 41, maxmemory, 27dc2fb | 12,604,342,272 | 12,616,925,184 | 25,208,684,544 |
| A, 41, maxmemory, 3771828 | 12,616,925,184 | 12,616,925,184 | 25,233,850,368 |
| B, 53, maxmemory, both revisions | 12,617,646,080 | 12,617,646,080 | 25,235,292,160 |
| A, 53, balanced, both revisions | 10,739,056,640 | 10,739,056,640 | 21,478,113,280 |
| A, 53, maxmemory, 3771828 | 12,616,925,184 | 12,604,342,272 | 25,166,741,504 |

The 5 ms device-wide samples include the hash pilot, contexts and all later
attempts. At m=53, maxmemory had a higher sampled API peak than balanced
on A. There is no measured memory saving. Throughput above divides all
visited states by native seconds for complete traversals only.

## Reproduction

[Archive checksums, replay and original packing procedure](resident-capacity-evidence.md)

Use a remote GPU worker. Check out the benchmark directory from
[8231b72](https://github.com/TryDotAtwo/MultiGPUBFS/tree/8231b72b1a1dc6214280977592da2b14a3eeb2a7/benchmarks/preset-capacity)
as `bench`, alongside two empty output directories `before` and `after`.
Install each revision separately on the same host with the same native index.
From independent working directories, run the baseline and then the candidate.
The script warms the public session and samples device-wide usage. The API
interval includes selection. The native interval covers the returned traversal.

```sh
# Set m to 41 or 53. Use separate Python installations for the two revisions.
(cd before && "$BASE_PYTHON" ../bench/unitriangular.py "$m" --gpus 2)
(cd after && "$NEW_PYTHON" ../bench/unitriangular.py "$m" --gpus 2 --reference ../before)
"$NEW_PYTHON" bench/verify_unitriangular.py "$m" before/ut-4-"$m"-maxmemory.json after/ut-4-"$m"-maxmemory.json
```

For the balanced comparison use m=53, 3771828 before and 8231b72 after.
Pass `--preset balanced` to both runs and change `maxmemory` to `balanced`
in the two JSON paths. For the archived runs, use the revision and
directory names recorded in each archive. Preserve each JSON file and
its matching directory of sampled states together.

These examples use UT(4,m), the identity start, the six adjacent signed
transvections, automatic tuning, counts only, and a 600 s production limit.
They are validation inputs. The recovery rule does not branch on m, the
group name or an expected answer. The host and GPU count are measurement
conditions.

The benchmark checks initial layers by independent row operations.
Commutators generate all upper entries, so the total must be
`m^(d(d-1)/2)`. Projecting to the first superdiagonal gives a product of
cycles. Every edge changes just one of those entries by one unit. For odd
m the states with each projected digit antipodal to zero have distance
at least `(d-1) floor(m/2)`. In dimension four there are `8 m^3` of them.
When both the measured depth and terminal count attain these bounds, the
projected boundary characterizes the last layer assuming the reported
complete traversal. Check the returned samples separately. Their digest
does not cover unreturned states.

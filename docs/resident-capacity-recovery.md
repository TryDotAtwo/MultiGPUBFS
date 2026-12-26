# Recovery after a hash capacity stop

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

## Measurements on 26 December 2026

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

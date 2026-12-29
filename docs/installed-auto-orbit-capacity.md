# Installed auto selection on large orbits

All rows used the public CayleyPy BFS entry point with balanced selection.
Times are seconds. The API column already includes selection. Native BFS
does not include all setup or publication. The gap between these columns
and the pilot time must not be attributed to one operation without a trace.

| Package | Input | Production ranks | API | Pilots | Native BFS |
| --- | --- | ---: | ---: | ---: | ---: |
| [dev113](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52428632863) | lifted matrix | 8 | 209.22 | 44.60 | 125.07 |
| [dev114](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52437334574) | permutation, 5 visible | 1 | 37.02 | 17.20 | 7.89 |
| [dev115](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52441923179) | permutation, 5 visible | 1 | 24.84 | 4.82 | 7.89 |
| dev115, same installation | permutation, 3 visible | 1 | 22.18 | 4.45 | 7.85 |

The [matrix record](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/05ee7d3050f3b0d61e155ba4e8f8caabfe9dcb0e/runs/portability-52428632863/observation.tar.gz)
reports world 8 and devices 0 through 7 despite a request field of 5.
The count was automatic. This is not a five-rank acceptance result.
The traversal reached 4,750,104,241 vertices through depth 60.
The independent check covered cardinality, a prefix and 1,000 samples.
One simultaneous poll recorded 84,581,810,176 bytes across devices.
This is process-level evidence including baseline allocations.

The [paired visibility observations](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/33029d7207ebf3ec95ecb086a187fe51b65c12fb/runs/portability-52441923179/observation.tar.gz)
used multiple devices during selection. Production used one rank with zero
inter-rank traffic. All permutation rows reached 6,227,020,800 vertices
through depth 27 with matching layer counts and output digest. The
difference in API time tracks selection overhead. Separate leases cannot
isolate the causal contribution of a single code change.

## Capacity implication

For a rank space of D positions, three independent word-aligned bitmaps
need at least 24 ceil(D/64) bytes in aggregate. Even allowing arbitrary
cuts, rank budgets B_i can cover at most sum_i 64 floor(B_i/24) positions.
The bound concerns this layout alone. It does not rule out other encodings,
prove that all auxiliary storage fits, or predict the fastest plan.
A certified orbit projection can open a smaller rank space even when no
closed formula describes the distances. The rows above precede the change
to retain this projection until live admission.

[CPU contracts](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52445552389) cover the capacity boundary and the missing native capability case. GPU performance after this change remains unmeasured.

## Installed dev116 with fixed production counts

[Run 52448444257](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52448444257)
used one installation on a host with eight RTX 3060 devices.
[Archived observations](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/48e332f677270abdbd9a840a2df4f41979bb3904/runs/portability-52448444257/observation.tar.gz)
record devices, rank plans and the coordinate certificate. The caller
specified counts. The program selected the devices and representation.

| CUDA ranks | API s | Selection s | Native BFS s | Simultaneous visible pool peak bytes |
| --- | ---: | ---: | ---: | ---: |
| 0–2 | 163.77 | 34.08 | 96.64 | 6,682,312,704 |
| 0–4 | 164.46 | 140.53 | 128.95 | 7,765,491,712 |

Both runs projected 49 entries to 7 and 194,754,273,881 hull positions to
4,750,104,241 reachable states. Every layer size from depth 0 through 60
matched dev113. The independent oracle checked cardinality, a short prefix
and 1,000 terminal samples per run. This evidence concerns layer counts
and sampled states, not exhaustive validation of an archive.

The three-rank isolated probe stopped at depth 26. Its largest layer
required at least 554,613,780 hash rows across three planes against an
optimistic ceiling of 550,956,333. Selection discarded the prefix and
launched full production. At five ranks the isolated probe exhausted the
graph and supplied the answer. Native BFS time there is already part of
selection time. No full replay was charged. Neither decision certifies
speed optimality. Timing differences between hosts cannot measure
the isolated effect of projection.

## Rank traffic for the returned traversal

[Readback from pinned archives](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52451612812)
uses the executed world, selected count and device list where available.
The requested width can differ from all three. Only complete sets of
counters are summed. Submitted bytes already include metadata. They do
not measure physical link traffic or include separate discarded probes.

| Production ranks | Candidate records | Payload bytes | Metadata bytes | Submitted NCCL bytes | Largest rank submission |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 22,166,379,814 | 88,665,519,256 | 3,551,984 | 88,669,071,240 | 29,556,363,160 |
| 5 | 24,467,004,032 | 97,868,016,128 | 7,102,552 | 97,875,118,680 | 19,575,025,880 |
| 8 | 7,996,421,184 | 63,971,369,472 | 5,868,136 | 63,977,237,608 | 14,830,998,496 |

The projected layouts sent four bytes per candidate against eight in
the earlier run, but sent more records. Fewer total bytes did not imply
balanced work. The eight-rank minimum was 1,514,748,624 bytes. Placement,
width and representation all varied. These observations cannot rank two
layouts on a new host or separate the cost of communication from compute.

[Existing two-rank evidence](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52451546640)
also covers a different matrix graph with 25,937,424,601 states and
depth 23. Runs 52044083165 and 52082871453 both verified cardinality on
devices 0 and 1. The latter reported 176.51 s API time, 77.44 s pilots,
75,460,923,224 NCCL bytes and sampled peaks of 6,388,187,136 and
6,378,487,808 bytes. These are historical package observations, not
validation of later changes to the isolated checkpoint policy.

## Installed dev117 on the same large input

[Run 52454596695](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52454596695)
used the [universal wheel](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52454138482)
and three requested ranks on a four-device host. The
[immutable observation](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/25c81e1a31df0083045769aca3c908036d6c7e73/runs/portability-52454596695/observation.tar.gz)
matches the dev116 three-rank graph, projected graph, decoder, native
executable and CUDA library digests. The sessions used different hosts.

| Three production ranks | dev116 | dev117 |
| --- | ---: | ---: |
| API seconds including selection | 163.77 | 80.19 |
| Returned traversal native seconds | 96.64 | 52.49 |
| Candidate records sent | 22,166,379,814 | 695,150,662 |
| Submitted NCCL bytes including metadata | 88,669,071,240 | 2,781,282,984 |
| Largest rank submission, bytes | 29,556,363,160 | 927,106,952 |
| Simultaneous visible pool peak, bytes | 6,682,312,704 | 5,081,137,152 |

The first launch used a transformed basis and contiguous rank intervals.
The exact full-box calculation gave 695,150,662 crossing arcs, with
231,719,130 on the busiest sender. Ranks 0, 1 and 2 reported 231,715,766,
231,719,130 and 231,715,766 sent records. Here both totals and the peak
matched. This is not a general packet prediction. A final layer may be
left unexpanded, and filtering and batching can change physical traffic.
In particular, the cyclic lower bound of 22,169,038,086 for a full stencil
is not a lower bound on the earlier run's transmitted records.

The first isolated launch exhausted the graph within its existing budget.
Its returned counts were published directly. The 61.13 seconds in
selection include the successful BFS. No second production traversal
ran. Neither speed optimality nor the separate effects of host, placement
and avoided replay were established.

All 61 layer counts equal the earlier three-rank result, totalling
4,750,104,241 vertices. The independent oracle checked cardinality,
depths 0 through 4 and validity of 1,000 distinct late samples outside
that prefix. The states-file digests differ. Only a sample of the 551,368
terminal vertices was requested, so complete terminal-set equality and
individual sampled distances remain unverified.

## Installed dev118 with caller-ordered devices

[Run 52477076085](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52477076085)
used the [installed universal package](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52475580187)
and CayleyPy 0.2.0 on two GTX 1660 SUPER GPUs. The caller opened a
count-only session and passed device ordinals (1, 0) through NativeOptions.
The observation hook and production report both returned (1, 0). Both
ranks allocated traversal storage and sent records. The algorithm remained
automatic and selected ranked_dense_affine_matrix_layout_interval_aggregate.

The [HF observation](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/537712a61bcaa78c8d8cf5d271a7774c6a4ebb07/runs/portability-52477076085/observation.tar.gz)
reports 53.28 s from observer start through the result, including 50.45 s
inside the BFS API. The 38.46 s selection and 30.79 s native BFS timings
overlap. Do not sum them. Provisioning and installation are outside this
clock. Peak simultaneous sampled GPU memory was 3,498,573,824 bytes,
including baseline. Ranks sent 231,577,923 and 231,439,999 records.
Submitted NCCL bytes totalled 1,852,483,120 including metadata.

The graph digest and all 61 layer sizes matched dev117. The frontier
exhausted after 4,750,104,241 states. The independent check covered
cardinality, depths 0 through 4 and 1,000 terminal samples. These are
single-host counts, not a full state archive, a multi-node measurement,
or a causal speed comparison across GPU types.

[The preceding attempt](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52476246687)
stopped before activation because the transport clock entered the native
override namespace. The worker now consumes it before spawning the
observer. No traversal on that host is included.

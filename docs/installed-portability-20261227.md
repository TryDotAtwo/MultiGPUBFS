# Installed automatic BFS observations

Each graph links to its immutable HF archive. All three installed CayleyPy jobs exhausted the frontier. Their graphs and hardware differ. The timings cannot establish GPU scaling or serve as speed priors for another system.

| Graph | GPU | Version | Vertices | Last depth | Install s | Session total s | API s | Selection s | Native BFS s | Peak GiB | Submitted bytes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [UT(6,5)](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/9e154664fc5dc0bb3a992ee8ae0f06c18fc6371b/runs/portability-52081531736/observation.tar.gz) | 3 × RTX 3060 Ti | dev88 | 30,517,578,125 | 22 | 25.64 | 514.86 | 497.19 | 31.80 | 458.76 | 16.47 | 293,106,002,864 |
| [UT(5,11)](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/aedea4061e4251f313d429b133aac1c76a682889/runs/portability-52082871453/observation.tar.gz) | 2 × RTX 2060 SUPER | dev88 | 25,937,424,601 | 23 | 53.43 | 225.64 | 176.51 | 77.44 | 83.59 | 11.89 | 75,460,923,224 |
| [S₁₃](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/e22f354a63e9f33cb0548fa7ee7d40b77b847e83/runs/portability-52099903185/observation.tar.gz) | 1 × RTX 2080 Ti | dev89 | 6,227,020,800 | 27 | 54.48 | 78.21 | 32.39 | 27.97 | 3.63 | 5.91 | 0 |

The session total includes activation and selection. Installation is separate. API, selector and native times overlap. In particular, the one-device result reused a completed pilot from `rotation_dense_0_3bit`. Its speed ranking was unverified. The two matrix jobs selected `ranked_dense_affine_matrix_layout_interval_aggregate_sparse_delta` for fixed-domain capacity after a hash storage bound.

The [archive readback](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52133673674) verified file digests. Each run checked the first five layer counts, theoretical cardinality and terminal samples. No independent oracle checked all intermediate layers. Peak is the largest simultaneous sum of device-wide memory usage sampled every 10 ms, including baseline allocations.

The [rank reports](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52133865826) give the sum of `remote_submitted_nccl_bytes` from the selected traversal. Payload plus metadata was 75,459,483,584 + 1,439,640 bytes for two ranks and 293,093,951,520 + 12,051,344 bytes for three ranks. These counters exclude separate selection launches and do not measure physical link traffic. The single-device report records zero bytes sent.

## Five active ranks

The [dev90 attempt](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52121206492) exhausted the 2,400-second API deadline during selection on five RTX 3080 GPUs. It returned no verified traversal. The 28 initial trials and 28 entries in the second round include refusals and timeouts. Their depths do not constitute a published exact result.

The [dev91 attempt](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52131432425) requested five ranks on an eight-device host. The outer guest timed out while waiting for the worker. The [recovered archive inspection](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52139031459) found only source and start status. This leaves rank participation, depth, selection cost, traffic and traversal outcome unknown. The lease was destroyed. No performance comparison with dev90 follows from this attempt.

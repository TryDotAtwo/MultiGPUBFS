# Productive replay on an installed MultiGPUBFS wheel

The public CayleyGraph.bfs call used balanced auto with a count of three and a traversal ceiling of 1800 seconds. Both jobs used the same input digest b8daff31d3e2b0d200985584941dc08334d154846e32660e199a1ee3ae7be852. The device pool and selected execution algorithm changed. These are observations on different systems and do not establish a causal speedup.

| Observed quantity | [dev97 job](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52307056378) | [dev99 job](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52314130058) |
| --- | ---: | ---: |
| Hardware | RTX 3060 | RTX 4070 SUPER |
| CUDA ordinals | 0,1,2 | 1,2,3 |
| Screening attempts | 59 | 2 |
| Final attempts | 21 | 1 |
| API seconds | 1271.787 | 24.245 |
| Total observer seconds through return | 1276.423 | 27.097 |
| Selection seconds | 964.382 | 16.430 |
| Final native BFS seconds | 286.904 | 4.796 |
| Peak simultaneous sampled bytes | 32215400448 | 6248923136 |
| Transport accounting | 133781363584 bytes submitted to NCCL | 25082265240 bytes sent by orbit backend |
| Evidence | [archive](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/08661992699346ef93c5e57284661ef28beabb09/runs/portability-52307056378/observation.tar.gz) | [archive](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/997d99c6d2ea38d30bd10b8f2e1f0272cafb747d/runs/portability-52314130058/observation.tar.gz) |

In dev99 the first two trials reached depth 16. The measured launch paths took 2.068 and 8.217 seconds. The next prospective rank-worker prefix was priced at 8.217 seconds. The selector instead replayed the observed two-bit decoded rotation candidate with lower worst conditional posterior regret. It reached exhaustion on that replay and retained the counts. Its 6.094 seconds of wall time, including native BFS, are already included in selection. The result status COMPLETION_FALLBACK_UNVERIFIED makes no optimality claim. Traffic counters have different scopes and cannot identify wire bandwidth.

Both runs returned 6227020800 states through depth 27. All 28 layer sizes and the terminal set digest 95af06e4fc4d7c2d5478c2a9cada23ca936c536f307b541dbe8e8846e0f841c9 agreed. Verification included independent group order, the prefix through depth 4 and 73 terminal samples. In dev99 measured device peaks in rank order were 2428305408, 2434596864 and 2409431040 bytes. Peak utilization of the four visible devices was 0%, 94%, 92% and 93%.

These jobs predate the shared CUDA resource selector. They do not validate that kernel change. No observed time or device identity is a default for later decisions.

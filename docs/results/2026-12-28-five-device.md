# Five-device installed auto run

[Actions 52310800023](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52310800023) ran CayleyGraph.bfs on the installed 0.2.0.dev98 package with balanced auto selection.
[Observation archive](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/96535ea3274b32f9a172e14edd0302f9e753b9d9/runs/portability-52310800023/observation.tar.gz)
contains the graph identity, layers and rank reports.

All five RTX 3060 ranks submitted NCCL traffic, 488,327,643,424 bytes in total.
Peak reported bytes by rank were 3,473,211,392 on rank zero and 3,471,114,240 on each other rank.
The run completed at depth 22 with 30,517,578,125 states. The unitriangular certificate
gave the expected cardinality. Checks covered the prefix through depth four and
12 terminal samples. These checks do not independently reconstruct every layer.

Total time was 1801.70 s including 1798.81 s in the API. Selection took 92.22 s.
Four prefix trials reached depth 13. The selected aggregate interval layout took
1677.66 s in native BFS. The hash footprint bound ended the comparison.
The selected route was feasible. Full-run speed superiority was unverified.

Each rank reported 42,103 admitted rows and a queue ceiling of 10,525.
The measured prefix already included a layer larger than the sum of those
ceilings. This run therefore does not demonstrate a gain from correcting
the equal-wave-floor exclusion in 7e8618ac. The aggregate traffic alone
cannot separate synchronization, link throughput and compute costs.
No device-specific rates or cutoffs are inferred.

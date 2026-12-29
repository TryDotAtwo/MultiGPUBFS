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

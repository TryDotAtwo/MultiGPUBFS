# Unconstrained placement on four visible GPUs

[Installed dev109 package](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52377560584)
from 59021d869c51708f4b667355814db9033480b270, [physical run](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52378041764),
[HF observation](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/604cff2e7ddf386c72fc32f5b85c908de5b7fd6f/runs/portability-52378041764).

The host provided four RTX 4060 devices. CayleyGraph.bfs used an auto
session without a count or ordinal constraint. The catalogue contained
96, 160, 128 and 32 program/placement entries at widths 1 through 4.
These are proposals, not measured alternatives.

| Prefix trial | Wall s | Heavy commit s | Reported sent bytes |
|---|---:|---:|---:|
| rotation_dense_0_2bit on 0,1,2,3 | 2.983 | 0.244 | 86,279,808 |
| current | 5.239 | 0.687 | unavailable |
| rotation_dense_0_2bit on 2 | 1.403 | 0.138 | 0 |

All three trials reached depth 16 with 49,333,292 states. Positive measured
traffic permitted a logical coarsening. The conditional incumbent replay
range was 3.304–657.765 s. Half the low endpoint capped the unmeasured
trial at 1.652 s since a fresh production call would repeat its prefix.
This was a spending ceiling. The choice to try the fewest owners first
is still a structural preference. Neither width 2 nor 3 was timed here.
The later selection used heavy commit time. This result does not show
that device 2 or a single GPU was globally optimal.

The selected single-device plan completed in 23.346 s from the API call,
including 9.728 s selection and 6.514 s reported native BFS. No inter-rank
bytes were sent in production. The sampled peak on ordinal 2 was
2,241,331,200 bytes including baseline. Sampling covers the call including
pilots. Provisioning and installation are outside the API measurement.

The 6,227,020,800 states match the independent symmetric group order.
All 28 layer counts and terminal digest agreed with the earlier three-device
observation on the same graph. The verifier checked 73 terminal samples.
This comparison is about correctness, not speed across different hosts.

Vast instance 68607680 was confirmed absent by the controller. Billing
posted at cleanup was USD 0.017 and may settle later.

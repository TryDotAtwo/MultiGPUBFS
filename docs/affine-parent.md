# Dense endpoint launches

The fast route requires the certified endpoint structure. It can write
the two ends of the queue directly when no interior destination exists.
This proof justifies the routing algorithm. It gives no CUDA launch width.

The [CUDA dispatcher](../cuda/segmented_batch_route.cu) queries the current
device and the instantiated kernel. The warp, block and grid limits, registers,
local memory, shared memory and active blocks per SM come from CUDA. The
kernel uses a warp ballot with a 32-bit mask. It checks the warp contract
before offering every resident whole-warp width. The grid covers the parents
up to the device's grid limit and the loop uses a grid stride.

[The runtime](../crates/mgbfs-runtime/src/segmented_distributed_native/packet/endpoint.rs)
orders widths by resident work supply and retains intermediate widths.
It compares complete, count-checked tiles within one rank and execution
range. It accounts for delivery when a local claim is fused into generation.
Retry boundaries discard the comparison. Two observed timing endpoints
supply an empirical sensitivity model. The two orders test whether an
apparent advantage persists. The posterior is conditional on exchangeable
tiles. It is not a general GPU speed prediction.

[The recorded GPU runs](selector-generality-audit.md) support the route
on their tested workloads. Increasing the number of comparisons on those
machines did not justify the added probing policy. The installed controller
uses the earlier priced comparisons. The
[SM86 build](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52005464056)
and [universal build](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52008062979)
have identical CUDA source digests. Both use the
[shared executable](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52018752347).
This confirms build identity. Execution on a new architecture or across
multiple physical hosts requires separate evidence.

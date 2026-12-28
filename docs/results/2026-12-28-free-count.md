# Free GPU count on the installed public API

[Run 52342682978](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52342682978) used the [dev104 package](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52339698355) from 668285550d52c407b72cd9e1fe04aa952a29fc95. The stand requested at least three physical cards. Both open_session and CayleyGraph.bfs omitted the GPU count and ordinals. All four visible RTX 3060s participated. The [raw observation](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/a23e19ac11877999e17dcb45171b054ffb7517a9/runs/portability-52342682978/observation.tar.gz) includes the selection record.

The traversal exhausted 6,227,020,800 states. All 28 layer counts and the digest of the 73 terminal states matched [dev99](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52314130058) for the same graph digest. Independent checks cover the group order and layer counts through depth four.

The public call took 28.460 s including 11.951 s selection and 6.873 s native BFS. Observer time through return was 31.442 s. The native report recorded 28,217,548,448 sent bytes in 81,348 messages. Sampled simultaneous peak device memory was 6,246,629,376 bytes. Per-device peak utilization during the call was 93%, 87%, 87% and 87%.

The selection stopped after two depth-16 probes. Of 474 candidates, 472 were deferred, including all 416 placement alternatives. The slowest observed call priced 194 slots, less than the pending catalogue. The final round was skipped with EXTENSION_OUTSIDE_REMAINING_WALL. No physical comparison of cardinalities occurred. This observation establishes successful unpinned execution and exposes a scheduling failure. It does not establish the optimal count or validate subsequent changes.

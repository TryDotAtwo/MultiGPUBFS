# Free placement and replay cost on a large traversal

[Installed dev106](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52351571054) at 6423932d99bda20fe29c4e3756d06b6604463869, [remote run](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52352028037), [public evidence](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/79ff8713da906f7cfd12e45a8d5ddc00427aaf3b/runs/portability-52352028037).

The question was whether a cold placement trial would fit the two-prefix acquisition window and enter the production decision. The allocation supplied four RTX 4060 devices. The caller left device count open. All four devices were active during the API call.

All three probes reached depth 16 with 49,333,292 states. The four-device orbit probe sent 86,279,808 bytes and took 2.801 s wall. The ordinary reference took 4.542 s. The predicted purchase ceiling for one device was 2.088 s before any timing on that placement. Actual wall was 1.322 s. The prefix leader also minimized worst conditional posterior replay regret. Its range of model means was 2.249 to 480.393 s, far too wide to interpret as a calibrated prediction. No full counterfactual speedup was measured.

The API finished in 24.403 s including 8.793 s of selection. Native production on GPU 0 took 8.637 s and sent zero bytes. Pool peaks in rank order were 2,239,234,048, 1,488,584,704, 1,492,713,472 and 1,488,519,168 bytes. The largest sum in a single 10 ms poll was 5,958,336,512 bytes. These sampled pool peaks include tuning.

All 28 layer counts and the digest of 73 terminal states matched [the previous traversal](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52344686932). The symmetric group argument independently gives 6,227,020,800 reachable states. The full layer comparison is a regression check against a prior run. This run predates the certified remaining-input model in 6182c0a. It does not establish cluster behavior or optimality among untested placements.

The owner verified deletion. Posted rental charges at cleanup were USD 0.012.

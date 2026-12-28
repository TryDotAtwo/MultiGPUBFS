# Automatic placement on the installed dev105 wheel

[Run 52344686932](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52344686932) used the [universal package](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52344291706) built at f5bc756a763d1691e15e80b2e95e694f6d711cdf. The [archive](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/12c9e2f37504aa4e6ba365eef9749f7a8be70c85/runs/portability-52344686932/observation.tar.gz) includes hardware, actual attempts, selection, monitoring and the returned counts.

Four RTX 4060s were visible. The installed CayleyPy call omitted both count and ordinals. All three probes reached depth 16 on the same 49,333,292 states.

| Executed program | Devices | Wall s | Heavy window s | Native reported sends in bytes |
| --- | --- | ---: | ---: | ---: |
| Dense rotation with two-bit storage and decoding | 0,1,2,3 | 3.319 | 0.233 | 86,279,808 |
| Current reference | Reported separately by rank | 5.244 | 0.715 | Unavailable in pilot summary |
| Same rotation on a subset | 0 | 1.538 | 0.179 | 0 |

The new exchange contrast ran when catalogue pricing would have deferred the queue. It selected ordinal 0 for production. The one-device run reported zero sent bytes. The four-device pilot still incurred communication. Peak utilization across physical indices during the call was 100%, 87%, 26% and 70%. Simultaneous sampled pool memory peaked at 5,960,433,664 bytes, including baseline. The selected device peaked at 2,239,234,048 bytes across the call.

The public API took 25.096 s including 10.214 s of selection and 8.315 s of native production BFS. Time from observer start through return was 28.203 s. Independent checks covered cardinality and depths zero through four. All 28 counts, the graph digest and the digest of all 73 terminal states matched [dev99](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52314130058). Total cardinality was 6,227,020,800.

The four-device conditional replay forecast was 249.744 s. The acquisition cap was 124.872 s, much larger than the actual 1.538 s pilot. The full four-device counterfactual was not run, so the forecast error and production speedup are unknown. Different hardware prevents a causal timing comparison with [dev104](2026-12-28-free-count.md). This test establishes a change of placement on the ordinary API path. It cannot establish optimality or validate the later posterior replay policy.

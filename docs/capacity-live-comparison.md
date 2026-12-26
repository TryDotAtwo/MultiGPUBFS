# Capacity selection with a live arena

For measured recovery after a hash resource stop, see
[Recovery after a hash capacity stop](resident-capacity-recovery.md).

[Raw comparisons and reproduction scripts](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/0a1cb98e8cb416dce548b0aac6a96ae7c836a232/runs/capacity-892ad6b-20261226)

On 26 December 2026 one host with two RTX 3060s ran one warmed pair per
input, first 1793d00 from GitHub with the dev76 index, then the installed
892ad6b candidate wheel. Both used the same automatic SM86 CUDA library.
Run `python benchmarks/preset-capacity/pilot_transfer.py chord --cases 16,4 --preset maxmemory`
and repeat with `16,6` in a separate process. Use --reference with the earlier directory on the second run.
No artificial VRAM pressure was added.

| Input | Version | Attempts | API s | Selection s | Native s | M states/s | Peak bytes by rank | Simultaneous peak bytes |
|---|---|---:|---:|---:|---:|---:|---|---:|
| 16,4 | 1793d00 | 5 | 5.8512 | 5.5783 | 0.9435 | 862 | 1376124928 / 1350041600 | 2726166528 |
| 16,4 | 892ad6b | 2 | 2.1545 | 1.8783 | 1.1403 | 713 | 1321598976 / 1295515648 | 2617114624 |
| 16,6 | 1793d00 | 4 | 2.2868 | 1.9897 | 0.1432 | 631 | 1237712896 / 1211629568 | 2449342464 |
| 16,6 | 892ad6b | 2 | 1.2432 | 0.9613 | 0.2528 | 357 | 1231421440 / 1205338112 | 2436759552 |

Selection includes the returned traversal. Each new run kept the reference
prefix and completed the first certified arena. Both older runs returned a
faster three-bit traversal after additional probes. API savings therefore
coexist with lower native throughput. These are whole-version comparisons.

Layer sizes, terminal set hashes, graph digests and CUDA library hashes
matched within each pair. The executable hash was unavailable. The two
full searches visited 812,851,200 and 90,316,800 states respectively.
Candidate traffic was unchanged at 406,425,576 bytes in 275 messages and
45,158,400 bytes in 122 messages. Neither case measures recovery after
a balanced capacity stop. Later route recovery and archive screening
changes are outside this wheel.

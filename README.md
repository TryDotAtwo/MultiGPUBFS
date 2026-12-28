# MultiGPUBFS

Exact breadth-first traversal on NVIDIA GPUs for implicit Cayley graphs and supported matrix actions. The runtime distributes state ownership across ranks and checks exact equality on hash collisions.

## Run

The install command below pins dev91. For the newer source selector, see
[automatic device selection](docs/bfs-session.md#automatic-device-selection)
and the [installed dev105 experiment](docs/results/2026-12-28-exchange-contrast.md).

The [dev91 wheel](docs/install-native-package.md#dev91-universal-package)
uses one native runtime for all supported targets. The selector prices
optional storage and decoding experiments from comparable observations
in the current call. It budgets deeper comparisons using observed prefix costs,
frontier growth bounds and the cost of replaying control runs.

On Linux x86_64, use a fresh Python 3.10+ environment. The wheel
includes the Python selector and a component index. The first native
call downloads the required GPU binaries. Git is optional.

If only MultiGPUBFS needs CUDA, [install CPU PyTorch first](docs/install-native-package.md#install-multigpubfs-on-linux).
Otherwise pip may download a separate CUDA stack for CayleyPy.

```bash
python -m pip install "multigpubfs[cayleypy] @ https://github.com/TryDotAtwo/MultiGPUBFS/releases/download/native-runtime-universal-20261227-r52098307262/multigpubfs-0.2.0.dev91-py3-none-any.whl#sha256=4dfe216e41eb88b90a13061ff6849bf712d1d00b4d156ab1ec4da6fea87d3b2d"
```

For `nearest` and `window`, replace `[cayleypy]` with `[cayleypy,search]`
in the same command. This installs PyArrow for the Parquet path output.

For an existing environment, follow the [update instructions](docs/install-native-package.md#update-an-existing-environment).
Then run the [two-GPU CayleyPy example](docs/cayleypy-native-integration.md).

For repeated requests, [pass an open session to graph.bfs](docs/cayleypy-native-integration.md#repeat-calls-in-one-open-session)
to reuse GPU workers and communication setup.

Select `preset="balanced"` for a fast traversal. On a storage limit it returns
the completed layers. With automatic selection, `preset="maxmemory"` can
restart with another exact storage plan to finish a graph that did not fit.
Each attempt shares the request's time limit. See [capacity recovery and
its limits](docs/bfs-session.md#finishing-a-traversal-under-memory-pressure).

- [Install the Linux CUDA runtime](docs/install-native-package.md)
- [Reuse a session for traversal and exact route searches](docs/bfs-session.md)
- [Launch a graph locally or with allocated ranks](docs/unified-launch.md)
- [Use the CayleyPy adapter](docs/cayleypy-native-integration.md)
- [Understand exact coordinates and execution proofs](docs/coordinate-codecs.md)
- [Reuse verified profiles and publish committed results to BFS Atlas](docs/bfs-session.md#profile-registry-and-atlas)

## Remote execution and measurements

The [MultiGPUBFS controller](scripts/vast_bfs/README.md) assembles the
installed-package comparison on GitHub, runs the public API on the
leased worker and verifies the [public dataset](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results)
after releasing the worker. See the [matched capacity results](docs/resident-capacity-recovery.md#measured-storage-boundary-on-26-december-2026)
for the executed revisions, sampling scope and limitations.

## Code

| Area | Entry point |
| --- | --- |
| Python session and admission | [api.py](multigpubfs/api.py), [memory_admission.py](multigpubfs/memory_admission.py) |
| Python local and cluster launch | [launch.py](multigpubfs/launch.py), [cluster.py](multigpubfs/cluster.py) |
| Rust CLI and request validation | [mgbfs-cli](crates/mgbfs-cli), [mgbfs-core](crates/mgbfs-core) |
| Segmented traversal | [rank runtime](crates/mgbfs-runtime/src/segmented_distributed_native.rs), [packet exchange, hash index and layer commit](crates/mgbfs-runtime/src/segmented_distributed_native) |
| Exact routes and window output | [native path runtime](crates/mgbfs-runtime/src/generic_path_native.rs), [route output](multigpubfs/path_search.py), [rank-owned CSR](multigpubfs/path_window_files.py) |
| CUDA FFI and kernels | [mgbfs-cuda](crates/mgbfs-cuda), [cuda](cuda) |
| Contracts and integration tests | [tests](tests), [native CI](.github/workflows/native-contracts.yml) |

Build CPU contracts with `cargo test --locked` and see the [reference CLI](docs/reference-cli.md) for the reference benchmarks. Native GPU execution requires the matching executable and CUDA library.

Default session results, tuning diagnostics and benchmark outputs go to the user state directory. Set `MGBFS_ARTIFACT_ROOT` to choose a base directory. Explicit output paths and `MGBFS_TUNING_EVIDENCE_ROOT` take precedence.

[Development history, reports and experiments](https://github.com/TryDotAtwo/MultiGPUBFS-archive)

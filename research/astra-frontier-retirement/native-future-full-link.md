# Full native link diagnostic (2027-01-01)

CUDA source at 4b167b6528ce57c7e1a420731ea7034720a5eb19 is byte-identical
to the CUDA source at 34a12949989c05ae2bbdb16ea928f165d627e100.
All forty CUDA/C++ build targets ultimately completed and the shared library
linked. The normal sm86 Release build was killed in the unchanged
generic_sorted_native.cu, both with two build jobs and then one. The existing
project option MGBFS_SORTED_FAST_COMPILE=max, with one job, compiled that
translation unit; all other CUDA units retained the Release configuration.
This is a compilation/link diagnostic, not a standard Release performance
artifact. CUDA 12.9.86, CMake 3.31.6, NCCL 2.30.7 and the pinned CUTLASS
revision were used. The temporary SDK's glibc header compatibility adaptation
was the previously recorded local-only change, not part of the repository.

The Rust CLI was rebuilt from a separate source archive of 34a1294, cleaning
the runtime and CLI package targets because preserved archive mtimes had
allowed stale Cargo output to be reused. Rust 1.75.0, locked dependencies,
CUDA feature enabled. The linked executable reports
segmented_future_history_v3=true. The shared library exports
mgbfs_future_scan_pages_v3. Dynamic loader resolves the exact built library,
CUDA runtime and NCCL without missing dependencies.

SHA-256:
- libmgbfs_cuda.so: 211ab7e6e9c11b18fe3488e99fe78f82f2d2aeb55b411086a9f1151cf7413e52
- CLI: 174cb23c985aa48e4c9bc4e1eeb5606a52379a6b710b2df7bc38b30566b542ab

graph-count returned CUDA error 35 from cudaGetDeviceCount. This CPU worker
does not expose a working CUDA GPU. The 1/2/3/5 GPU physical acceptance gate,
GPU throughput, and real allocation/exchange measurements remain UNVERIFIED.
No new paid host was rented.

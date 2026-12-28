#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>

namespace mgbfs::launch {
struct EndpointResources {
    int device = -1;
    uint32_t sm = 0, warp = 0, max_grid = 0, max_threads = 0;
    uint32_t regs = 0, shared_bytes = 0, local_bytes = 0;
    std::unique_ptr<uint32_t[]> active;
};

template<class Kernel>
cudaError_t kernel_resources(int device, EndpointResources& table, Kernel kernel) {
    if (table.device == device) return cudaSuccess;
    cudaDeviceProp gpu{};
    auto status = cudaGetDeviceProperties(&gpu, device);
    if (status != cudaSuccess) return status;
    cudaFuncAttributes fn{};
    status = cudaFuncGetAttributes(&fn, kernel);
    if (status != cudaSuccess) return status;
    // __ballot_sync's uint32_t mask and the kernel lane extraction agree.
    if (gpu.warpSize != std::numeric_limits<uint32_t>::digits ||
        gpu.multiProcessorCount <= 0 || gpu.maxGridSize[0] <= 0)
        return cudaErrorInvalidConfiguration;
    table.device = -1;
    table.sm = gpu.multiProcessorCount;
    table.warp = gpu.warpSize;
    table.max_grid = gpu.maxGridSize[0];
    table.max_threads = std::min(fn.maxThreadsPerBlock,
        std::min(gpu.maxThreadsPerBlock, gpu.maxThreadsDim[0]));
    table.regs = fn.numRegs;
    table.shared_bytes = uint32_t(fn.sharedSizeBytes);
    table.local_bytes = uint32_t(fn.localSizeBytes);
    const uint32_t widths = table.max_threads / table.warp;
    table.active.reset(new (std::nothrow) uint32_t[widths]);
    if (!table.active) return cudaErrorMemoryAllocation;
    for (uint32_t i = 0; i < widths; ++i) {
        int active = 0;
        status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,
            kernel, (i + 1) * table.warp, 0);
        if (status != cudaSuccess) return status;
        table.active[i] = uint32_t(active);
    }
    table.device = device;
    return cudaSuccess;
}


// Bounds on useful resident work, not measured throughput. Kernels
// without grid-stride loops must cover the whole input in one grid.
template<class Shape>
void resident_shapes(const EndpointResources& table, uint32_t work, Shape& result,
                     bool grid_stride, uint32_t max_warps) {
    uint64_t best_lanes = 0;
    uint32_t best_sms = 0;
    for (uint32_t t = table.warp; t <= table.max_threads; t += table.warp) {
        if (t / table.warp > max_warps) break;
        if (!grid_stride && (work - 1) / t >= table.max_grid) continue;
        const uint32_t active = table.active[t / table.warp - 1];
        if (!active) continue;
        const uint32_t blocks = std::min(1 + (work - 1) / t, table.max_grid);
        const uint32_t sms = std::min(blocks, table.sm);
        const uint64_t lanes = std::min<uint64_t>(work,
            std::min<uint64_t>(blocks, uint64_t(table.sm) * active) * t);
        if (lanes < best_lanes || (lanes == best_lanes && sms < best_sms)) continue;
        if (lanes > best_lanes || sms > best_sms) {
            best_lanes = lanes;
            best_sms = sms;
            result.compact = t;
            result.compact_active = active;
        }
        result.wide = t;
        result.wide_active = active;
    }
}
}  // namespace mgbfs::launch

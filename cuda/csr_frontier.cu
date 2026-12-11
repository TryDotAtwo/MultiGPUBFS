#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cstddef>
#include <cstdint>

namespace {

constexpr uint32_t block_size = 256;
constexpr uint32_t max_parent_rows = 4096;
constexpr uint32_t max_grid_blocks = 65535;
constexpr uint32_t invalid_frontier = 1u;

struct SaturatingAdd {
    __device__ uint64_t operator()(uint64_t left, uint64_t right) const {
        return right > UINT64_MAX - left ? UINT64_MAX : left + right;
    }
};

__global__ void csr_frontier_prefix(const uint64_t* parents, uint32_t rows,
                                    const uint64_t* offsets, uint64_t local_vertices,
                                    uint64_t edge_count, uint64_t* prefix, uint32_t* error) {
    using Scan = cub::BlockScan<uint64_t, block_size>;
    __shared__ Scan::TempStorage temporary;
    const uint32_t lane = threadIdx.x;
    if (lane == 0) prefix[0] = 0;

    const SaturatingAdd add;
    uint64_t carry = 0;
    for (uint32_t base = 0; base < rows; base += block_size) {
        const uint32_t index = base + lane;
        uint64_t degree = 0;
        if (index < rows) {
            const uint64_t parent = parents[index];
            if (parent < local_vertices) {
                const uint64_t begin = offsets[parent];
                const uint64_t end = offsets[parent + 1];
                if (begin <= end && end <= edge_count) {
                    degree = end - begin;
                } else {
                    atomicOr(error, invalid_frontier);
                }
            } else {
                atomicOr(error, invalid_frontier);
            }
        }

        uint64_t end, stripe_total;
        Scan(temporary).InclusiveScan(degree, end, add, stripe_total);
        if (index < rows) prefix[index + 1] = add(carry, end);
        carry = add(carry, stripe_total);
        // All threads finish reading the scan scratch before its next use.
        __syncthreads();
    }
    if (lane == 0 && carry > edge_count) atomicOr(error, invalid_frontier);
}

__global__ void csr_gather(const uint64_t* parents, uint32_t parent_rows,
                           const uint64_t* offsets, const uint64_t* destinations,
                           const uint64_t* prefix, uint64_t edge_begin, uint32_t edge_rows,
                           uint64_t* output) {
    const uint64_t total = prefix[parent_rows];
    for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < edge_rows; index += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t edge = edge_begin + index;
        if (edge >= total) break;

        // Upper-bound search skips zero-degree parents even across repeated offsets.
        uint32_t low = 0, high = parent_rows;
        while (low < high) {
            const uint32_t mid = low + (high - low) / 2;
            if (prefix[mid + 1] <= edge) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        const uint64_t first = offsets[parents[low]];
        output[index] = destinations[first + (edge - prefix[low])];
    }
}

}  // namespace

extern "C" int mgbfs_csr_frontier_prefix_v1(
    const uint64_t* parents, uint32_t rows, const uint64_t* offsets,
    uint64_t local_vertices, uint64_t edge_count, uint64_t* prefix,
    uint32_t* error, void* stream) {
    constexpr uint64_t max_device_rows = SIZE_MAX / sizeof(uint64_t);
    if (!prefix || !error || rows > max_parent_rows || (rows && (!parents || !offsets)) ||
        local_vertices >= max_device_rows || edge_count > max_device_rows) {
        return int(cudaErrorInvalidValue);
    }
    csr_frontier_prefix<<<1, block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        parents, rows, offsets, local_vertices, edge_count, prefix, error);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_csr_gather_v1(
    const uint64_t* parents, uint32_t parent_rows, const uint64_t* offsets,
    const uint64_t* destinations, const uint64_t* prefix, uint64_t edge_begin,
    uint32_t edge_rows, uint64_t* output, void* stream) {
    if (edge_rows == 0) return int(cudaSuccess);
    if (!parents || !offsets || !destinations || !prefix || !output || parent_rows == 0 ||
        parent_rows > max_parent_rows || edge_begin > UINT64_MAX - edge_rows) {
        return int(cudaErrorInvalidValue);
    }
    const uint32_t blocks = (edge_rows - 1) / block_size + 1;
    const uint32_t grid = blocks < max_grid_blocks ? blocks : max_grid_blocks;
    csr_gather<<<grid, block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        parents, parent_rows, offsets, destinations, prefix, edge_begin, edge_rows, output);
    return int(cudaGetLastError());
}

#include <cuda_runtime.h>
#include "csr_frontier_access.cuh"
#include "dense_bitmap_active.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cstddef>
#include <cstdint>

namespace {

using mgbfs_csr::edge_owner;
using mgbfs_csr::max_parent_rows;

constexpr uint32_t block_size = 256;
constexpr uint32_t warp_size = 32;
constexpr uint32_t degree_block_size = 128;
constexpr uint32_t degree_warps = degree_block_size / warp_size;
constexpr uint32_t max_grid_blocks = 65535;
constexpr uint32_t invalid_frontier = 1u;
static_assert(block_size % warp_size == 0);
static_assert(degree_block_size % warp_size == 0);

struct SaturatingAdd {
    __device__ uint64_t operator()(uint64_t left, uint64_t right) const {
        return right > UINT64_MAX - left ? UINT64_MAX : left + right;
    }
};

// Every two-rank launch admits at most 32768 remote records. The v2
// directory stores min(remote_degree, UINT16_MAX). A saturated row can
// never pass the whole-slab test and the sum of a full slab fits u32.
static_assert(uint64_t(max_parent_rows) * UINT16_MAX < UINT32_MAX);
template <bool check_locality, bool count_remote = false>
__global__ void csr_frontier_prefix(const uint64_t* parents, uint32_t rows,
                                    const uint64_t* offsets, uint64_t local_vertices,
                                    uint64_t edge_count, uint64_t* prefix, uint32_t* error,
                                    const uint32_t* remote_rows) {
    using Scan = cub::BlockScan<uint64_t, block_size>;
    __shared__ Scan::TempStorage temporary;
    const uint32_t lane = threadIdx.x;
    if (lane == 0) prefix[0] = 0;

    const SaturatingAdd add;
    uint64_t carry = 0;
    bool may_cross = false;
    uint32_t remote_sum = 0;
    for (uint32_t base = 0; base < rows; base += block_size) {
        const uint32_t index = base + lane;
        uint64_t degree = 0;
        bool remote = false;
        if (index < rows) {
            const uint64_t parent = parents[index];
            if (parent < local_vertices) {
                const uint64_t begin = offsets[parent];
                const uint64_t end = offsets[parent + 1];
                if (begin <= end && end <= edge_count) {
                    degree = end - begin;
                    if constexpr (count_remote) {
                        const uint32_t count = reinterpret_cast<const uint16_t*>(remote_rows)[parent];
                        if (count > degree) atomicOr(error, invalid_frontier);
                        remote_sum += count;
                    } else if constexpr (check_locality) {
                        remote = (remote_rows[parent / 32] >> (parent % 32)) & 1u;
                    }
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
        if constexpr (check_locality && !count_remote) {
            const bool stripe_crosses = __syncthreads_or(remote);
            may_cross |= stripe_crosses;
        } else {
            __syncthreads();
        }
    }
    if (lane == 0 && carry > edge_count) atomicOr(error, invalid_frontier);
    if constexpr (count_remote) {
        using Reduce = cub::BlockReduce<uint32_t, block_size>;
        __shared__ typename Reduce::TempStorage sums;
        const uint32_t count = Reduce(sums).Sum(remote_sum);
        if (lane == 0) {
            // The host reads the existing status words. Keep the same proof
            // alongside the prefix for the v2 route's pre-claim check.
            error[1] = count;
            prefix[rows + 1] = count;
        }
    } else if constexpr (check_locality) {
        if (lane == 0) error[1] = uint32_t(may_cross);
    }
}

template <bool count_remote>
__global__ void csr_mark_remote_rows(
    const uint64_t* offsets, const uint64_t* destinations, uint64_t edges,
    uint64_t owner_begin, uint64_t owner_end, uint32_t* remote_rows) {
    constexpr uint32_t all_lanes = 0xffffffffu;
    const uint32_t lane = threadIdx.x % warp_size;
    const uint64_t step = uint64_t(gridDim.x) * (blockDim.x / warp_size);
    for (uint64_t row = uint64_t(blockIdx.x) * (blockDim.x / warp_size) + threadIdx.x / warp_size;
         row < owner_end - owner_begin; row += step) {
        const uint64_t begin = offsets[row];
        const uint64_t end = offsets[row + 1];
        uint32_t remote = begin > end || end > edges ? UINT16_MAX : 0u;
        for (uint64_t base = begin; base < end && remote < (count_remote ? UINT16_MAX : 1u);
             base += warp_size) {
            bool crosses = false;
            if (lane < end - base) {
                const uint64_t id = destinations[base + lane];
                crosses = id < owner_begin || id >= owner_end;
            }
            if constexpr (count_remote)
                remote += __popc(__ballot_sync(all_lanes, crosses));
            else
                remote = __any_sync(all_lanes, crosses);
        }
        if constexpr (count_remote) {
            if (lane == 0)
                reinterpret_cast<uint16_t*>(remote_rows)[row] = uint16_t(min(remote, uint32_t(UINT16_MAX)));
        } else if (remote && lane == 0) {
            atomicOr(remote_rows + row / 32, 1u << (row % 32));
        }
    }
}

__global__ void csr_claim_local(
    CsrGatherView slab, uint32_t rows, uint64_t owner_begin, uint64_t owner_end,
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t* accepted,
    uint32_t* error) {
    const uint64_t total = slab.prefix[slab.parent_rows];
    if (slab.edge_begin > total || rows > total - slab.edge_begin) {
        if (!blockIdx.x && !threadIdx.x) atomicOr(error, invalid_frontier);
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x - lane;
         base < rows; base += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t id = mgbfs_csr::warp_destination(slab, base, rows);
        if (base + lane >= rows) continue;
        if (id < owner_begin || id >= owner_end) {
            atomicOr(error, invalid_frontier);
            continue;
        }
        mgbfs_csr_claim_word(visited, frontier, banks, id - owner_begin, accepted);
    }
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

        output[index] = mgbfs_csr::scalar_destination(
            parents, parent_rows, offsets, destinations, prefix, edge);
    }
}

__global__ void csr_gather_warp(const uint64_t* parents, uint32_t parent_rows,
                                const uint64_t* offsets, const uint64_t* destinations,
                                const uint64_t* prefix, uint64_t edge_begin, uint32_t edge_rows,
                                uint64_t* output) {
    constexpr uint32_t all_lanes = 0xffffffffu;
    const uint32_t lane = threadIdx.x % warp_size;
    const uint64_t total = prefix[parent_rows];
    for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x - lane;
         index < edge_rows; index += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t edge = edge_begin + index;
        if (edge >= total) break;

        const uint32_t rows = min(uint64_t(warp_size), min(uint64_t(edge_rows) - index, total - edge));
        uint32_t first = 0;
        uint64_t first_end = 0;
        if (lane == 0) {
            first = edge_owner(prefix, edge, 0, parent_rows);
            first_end = prefix[first + 1];
        }
        first = __shfl_sync(all_lanes, first, 0);
        first_end = __shfl_sync(all_lanes, first_end, 0);
        const uint64_t last_edge = edge + rows - 1;

        // All lanes execute the shuffles, including the inactive tail of the tile.
        // Hubs get one prefix lookup and one CSR index read per consecutive edge group.
        if (last_edge < first_end) {
            uint64_t csr_edge = 0;
            if (lane == 0) csr_edge = offsets[parents[first]] + (edge - prefix[first]);
            csr_edge = __shfl_sync(all_lanes, csr_edge, 0);
            if (lane < rows) output[index + lane] = destinations[csr_edge + lane];
        } else {
            uint32_t last = 0;
            if (lane == warp_size - 1) {
                last = edge_owner(prefix, last_edge, first + 1, parent_rows);
            }
            last = __shfl_sync(all_lanes, last, warp_size - 1);
            if (lane < rows) {
                const uint64_t lane_edge = edge + lane;
                const uint32_t owner = lane_edge < first_end
                    ? first : edge_owner(prefix, lane_edge, first + 1, last);
                output[index + lane] = destinations[offsets[parents[owner]] + (lane_edge - prefix[owner])];
            }
        }
    }
}

__global__ void csr_gather_degree(const uint64_t* parents, uint32_t parent_rows,
                                  const uint64_t* offsets, const uint64_t* destinations,
                                  const uint64_t* prefix, uint64_t edge_begin, uint32_t edge_rows,
                                  uint64_t* output) {
    __shared__ uint32_t bounds[2];
    const uint32_t thread = threadIdx.x;
    const uint64_t total = prefix[parent_rows];
    const uint64_t stride = uint64_t(gridDim.x) * degree_block_size;
    for (uint64_t index = uint64_t(blockIdx.x) * degree_block_size;
         index < edge_rows; index += stride) {
        const uint64_t begin = edge_begin + index;
        if (begin >= total) break;
        const uint32_t rows = min(uint64_t(degree_block_size), min(uint64_t(edge_rows) - index, total - begin));
        const uint64_t end = begin + rows;
        if (thread < 2) {
            bounds[thread] = edge_owner(prefix, thread == 0 ? begin : end - 1, 0, parent_rows);
        }
        __syncthreads();
        const uint32_t first = bounds[0];
        const uint32_t last = bounds[1];
        if (first == last) {
            // A whole CTA copies a segment of one long CSR row.
            if (thread < rows) {
                const uint64_t csr_begin = offsets[parents[first]] + (begin - prefix[first]);
                output[index + thread] = destinations[csr_begin + thread];
            }
        } else if (last - first < degree_warps) {
            // Each intersecting row owns a warp. A continuation may clip
            // either end of the row, and interior empty rows write nothing.
            const uint32_t row = first + thread / warp_size;
            if (row <= last) {
                const uint64_t row_begin = prefix[row];
                const uint64_t from = max(begin, row_begin);
                const uint64_t through = min(end, prefix[row + 1]);
                if (from < through) {
                    const uint64_t csr_begin = offsets[parents[row]] + (from - row_begin);
                    for (uint64_t lane = thread % warp_size; lane < through - from; lane += warp_size) {
                        output[index + (from - begin) + lane] = destinations[csr_begin + lane];
                    }
                }
            }
        } else if (thread < rows) {
            // Dense short rows keep the scalar mapping, with the CTA's
            // bounds shrinking the per-edge search.
            const uint64_t edge = begin + thread;
            const uint32_t owner = edge_owner(prefix, edge, first, last + 1);
            output[index + thread] = destinations[offsets[parents[owner]] + (edge - prefix[owner])];
        }
        if (index + stride < edge_rows) __syncthreads();
    }
}

enum class GatherStrategy { Scalar, Warp, Degree };

template <GatherStrategy strategy>
int launch_gather(const uint64_t* parents, uint32_t parent_rows, const uint64_t* offsets,
                  const uint64_t* destinations, const uint64_t* prefix, uint64_t edge_begin,
                  uint32_t edge_rows, uint64_t* output, void* stream) {
    if (edge_rows == 0) return int(cudaSuccess);
    if (!parents || !offsets || !destinations || !prefix || !output || parent_rows == 0 ||
        parent_rows > max_parent_rows || edge_begin > UINT64_MAX - edge_rows) {
        return int(cudaErrorInvalidValue);
    }
    const bool use_degree = strategy == GatherStrategy::Degree && edge_rows > warp_size;
    const uint32_t threads = use_degree ? degree_block_size : block_size;
    const uint32_t blocks = (edge_rows - 1) / threads + 1;
    const uint32_t grid = blocks < max_grid_blocks ? blocks : max_grid_blocks;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if constexpr (strategy == GatherStrategy::Warp) {
        csr_gather_warp<<<grid, threads, 0, cuda_stream>>>(
            parents, parent_rows, offsets, destinations, prefix, edge_begin, edge_rows, output);
    } else if (use_degree) {
        csr_gather_degree<<<grid, threads, 0, cuda_stream>>>(
            parents, parent_rows, offsets, destinations, prefix, edge_begin, edge_rows, output);
    } else {
        csr_gather<<<grid, threads, 0, cuda_stream>>>(
            parents, parent_rows, offsets, destinations, prefix, edge_begin, edge_rows, output);
    }
    return int(cudaGetLastError());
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
    csr_frontier_prefix<false><<<1, block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        parents, rows, offsets, local_vertices, edge_count, prefix, error, nullptr);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_csr_frontier_locality_v1(
    const uint64_t* parents, uint32_t rows, const uint64_t* offsets,
    uint64_t local_vertices, uint64_t edge_count, uint64_t* prefix,
    uint32_t* status, const uint32_t* remote_rows, void* stream) {
    constexpr uint64_t max_device_rows = SIZE_MAX / sizeof(uint64_t);
    if (!prefix || !status || !remote_rows || rows > max_parent_rows ||
        (rows && (!parents || !offsets)) || local_vertices >= max_device_rows ||
        edge_count > max_device_rows) {
        return int(cudaErrorInvalidValue);
    }
    csr_frontier_prefix<true><<<1, block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        parents, rows, offsets, local_vertices, edge_count, prefix, status, remote_rows);
    return int(cudaGetLastError());
}

// v2 requires rows+2 u64 prefix words and one u16 per physical source.
extern "C" int mgbfs_csr_frontier_locality_v2(
    const uint64_t* parents, uint32_t rows, const uint64_t* offsets,
    uint64_t local_vertices, uint64_t edge_count, uint64_t* prefix,
    uint32_t* status, const uint32_t* remote_rows, void* stream) {
    constexpr uint64_t max_device_rows = SIZE_MAX / sizeof(uint64_t);
    if (!prefix || !status || !remote_rows || rows > max_parent_rows ||
        (rows && (!parents || !offsets)) || local_vertices >= max_device_rows ||
        edge_count > max_device_rows) {
        return int(cudaErrorInvalidValue);
    }
    csr_frontier_prefix<true, true><<<1, block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        parents, rows, offsets, local_vertices, edge_count, prefix, status, remote_rows);
    return int(cudaGetLastError());
}

template <bool count_remote>
static int mark_remote_rows(
    const uint64_t* offsets, const uint64_t* destinations, uint64_t edges,
    uint64_t owner_begin, uint64_t owner_end, uint32_t* remote_rows, void* stream) {
    constexpr uint64_t max_device_rows = SIZE_MAX / sizeof(uint64_t);
    if (!offsets || !destinations || !remote_rows || owner_end <= owner_begin ||
        owner_end - owner_begin >= max_device_rows || edges > max_device_rows) {
        return int(cudaErrorInvalidValue);
    }
    const uint64_t blocks = (owner_end - owner_begin - 1) / (block_size / warp_size) + 1;
    const uint32_t grid = blocks < max_grid_blocks ? uint32_t(blocks) : max_grid_blocks;
    csr_mark_remote_rows<count_remote><<<grid, block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        offsets, destinations, edges, owner_begin, owner_end, remote_rows);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_csr_mark_remote_rows_v1(
    const uint64_t* offsets, const uint64_t* destinations, uint64_t edges,
    uint64_t owner_begin, uint64_t owner_end, uint32_t* remote_rows, void* stream) {
    return mark_remote_rows<false>(offsets, destinations, edges, owner_begin, owner_end, remote_rows, stream);
}

extern "C" int mgbfs_csr_mark_remote_rows_v2(
    const uint64_t* offsets, const uint64_t* destinations, uint64_t edges,
    uint64_t owner_begin, uint64_t owner_end, uint32_t* remote_rows, void* stream) {
    return mark_remote_rows<true>(offsets, destinations, edges, owner_begin, owner_end, remote_rows, stream);
}

extern "C" int mgbfs_csr_claim_local_v1(
    const CsrGatherView* slab, uint32_t rows, uint64_t owner_begin, uint64_t owner_end,
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t* accepted,
    uint32_t* error, void* stream) {
    if (!slab || !slab->parents || !slab->offsets || !slab->destinations || !slab->prefix ||
        !slab->parent_rows || slab->parent_rows > max_parent_rows || slab->reserved ||
        slab->edge_begin > UINT64_MAX - rows || !rows || rows > (1u << 16) ||
        owner_end <= owner_begin || !visited || !frontier || !mgbfs_dense_banks(banks) ||
        !accepted || !error) {
        return int(cudaErrorInvalidValue);
    }
    const uint32_t grid = (rows - 1) / block_size + 1;
    csr_claim_local<<<grid, block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        *slab, rows, owner_begin, owner_end, visited, frontier, banks, accepted, error);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_csr_gather_v1(
    const uint64_t* parents, uint32_t parent_rows, const uint64_t* offsets,
    const uint64_t* destinations, const uint64_t* prefix, uint64_t edge_begin,
    uint32_t edge_rows, uint64_t* output, void* stream) {
    return launch_gather<GatherStrategy::Scalar>(
        parents, parent_rows, offsets, destinations, prefix, edge_begin, edge_rows, output, stream);
}

extern "C" int mgbfs_csr_gather_v2(
    const uint64_t* parents, uint32_t parent_rows, const uint64_t* offsets,
    const uint64_t* destinations, const uint64_t* prefix, uint64_t edge_begin,
    uint32_t edge_rows, uint64_t* output, void* stream) {
    return launch_gather<GatherStrategy::Warp>(
        parents, parent_rows, offsets, destinations, prefix, edge_begin, edge_rows, output, stream);
}

extern "C" int mgbfs_csr_gather_v3(
    const uint64_t* parents, uint32_t parent_rows, const uint64_t* offsets,
    const uint64_t* destinations, const uint64_t* prefix, uint64_t edge_begin,
    uint32_t edge_rows, uint64_t* output, void* stream) {
    return launch_gather<GatherStrategy::Degree>(
        parents, parent_rows, offsets, destinations, prefix, edge_begin, edge_rows, output, stream);
}

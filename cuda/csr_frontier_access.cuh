#pragma once

#include <cstdint>

// Shared by the versioned CUDA ABIs that read a validated resident CSR slab.
struct CsrGatherView {
    const uint64_t* parents;
    const uint64_t* offsets;
    const uint64_t* destinations;
    const uint64_t* prefix;
    uint64_t edge_begin;
    uint32_t parent_rows;
    uint32_t reserved;
};
static_assert(sizeof(CsrGatherView) == 48);

namespace mgbfs_csr {

constexpr uint32_t max_parent_rows = 4096;

// Upper-bound search skips zero-degree parents even across repeated offsets.
__device__ __forceinline__ uint32_t edge_owner(
    const uint64_t* prefix, uint64_t edge, uint32_t low, uint32_t high) {
    while (low < high) {
        const uint32_t mid = low + (high - low) / 2;
        if (prefix[mid + 1] <= edge) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

// The prefix and its parent slab have been validated by csr_frontier_prefix.
__device__ __forceinline__ uint64_t scalar_destination(
    const uint64_t* parents, uint32_t parent_rows, const uint64_t* offsets,
    const uint64_t* destinations, const uint64_t* prefix, uint64_t edge) {
    const uint32_t owner = edge_owner(prefix, edge, 0, parent_rows);
    const uint64_t first = offsets[parents[owner]];
    return destinations[first + (edge - prefix[owner])];
}

}  // namespace mgbfs_csr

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

// Every lane of a full warp calls this helper with the same aligned row.
// Even unused tail lanes participate in the shuffles. The caller validates
// the whole window against prefix[parent_rows] before reading destinations.
__device__ __forceinline__ uint64_t warp_destination(
    CsrGatherView view, uint64_t aligned_row, uint32_t rows) {
    constexpr uint32_t full = 0xffffffffu;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t valid = uint32_t(min(uint64_t(32), uint64_t(rows) - aligned_row));
    const uint64_t edge = view.edge_begin + aligned_row;
    // Find both ends in the same instruction stream. In a mixed window
    // the last lookup used to wait for the entire first prefix search.
    // Adjacent lanes probe the same cache lines until their paths diverge.
    uint32_t bound = 0;
    if (lane < 2) {
        const uint64_t probe = lane == 0 ? edge : edge + (valid - 1);
        bound = edge_owner(view.prefix, probe, 0, view.parent_rows);
    }
    const uint32_t first = __shfl_sync(full, bound, 0);
    const uint32_t last = __shfl_sync(full, bound, 1);
    if (first == last) {
        uint64_t csr_edge = 0;
        if (lane == 0)
            csr_edge = view.offsets[view.parents[first]] + edge - view.prefix[first];
        csr_edge = __shfl_sync(full, csr_edge, 0);
        return lane < valid ? view.destinations[csr_edge + lane] : UINT64_MAX;
    }
    if (lane >= valid) return UINT64_MAX;
    const uint64_t lane_edge = edge + lane;
    // last is a valid inclusive upper bound, including across empty rows.
    const uint32_t owner = edge_owner(view.prefix, lane_edge, first, last);
    return view.destinations[view.offsets[view.parents[owner]] + lane_edge - view.prefix[owner]];
}

}  // namespace mgbfs_csr

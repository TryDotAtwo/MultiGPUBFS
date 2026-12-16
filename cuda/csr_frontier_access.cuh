#pragma once

#include <cstdint>
#include "dense_bitmap_active.cuh"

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
    uint32_t first = 0;
    uint64_t first_end = 0;
    if (lane == 0) {
        first = edge_owner(view.prefix, edge, 0, view.parent_rows);
        first_end = view.prefix[first + 1];
    }
    first = __shfl_sync(full, first, 0);
    first_end = __shfl_sync(full, first_end, 0);
    const uint64_t last_edge = edge + valid - 1;
    if (last_edge < first_end) {
        uint64_t csr_edge = 0;
        if (lane == 0)
            csr_edge = view.offsets[view.parents[first]] + edge - view.prefix[first];
        csr_edge = __shfl_sync(full, csr_edge, 0);
        return lane < valid ? view.destinations[csr_edge + lane] : UINT64_MAX;
    }
    uint32_t last = 0;
    if (lane == 31) last = edge_owner(view.prefix, last_edge, first + 1, view.parent_rows);
    last = __shfl_sync(full, last, 31);
    if (lane >= valid) return UINT64_MAX;
    const uint64_t lane_edge = edge + lane;
    const uint32_t owner = lane_edge < first_end ? first
        : edge_owner(view.prefix, lane_edge, first + 1, last);
    return view.destinations[view.offsets[view.parents[owner]] + lane_edge - view.prefix[owner]];
}

// Each participating lane owns one validated local endpoint. Claims race
// with RX and other windows, so only the returned visited bits establish
// novelty. The frontier (including its active index) can have many writers.
__device__ __forceinline__ void claim_local(
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t local, uint64_t* accepted) {
#if __CUDA_ARCH__ >= 800
    const unsigned live = __activemask();
    const unsigned lane = threadIdx.x & 31u;
    const uint64_t word = local >> 6;
    const unsigned peers = __match_any_sync(live, static_cast<unsigned long long>(word));
    const auto bit = 1ull << (local & 63u);
    auto merged = bit;
    if (peers & (peers - 1u)) {
        const unsigned lo = __reduce_or_sync(peers, unsigned(bit));
        const unsigned hi = __reduce_or_sync(peers, unsigned(bit >> 32));
        merged = (static_cast<unsigned long long>(hi) << 32) | lo;
    }
    unsigned count = 0;
    if (lane == unsigned(__ffs(int(peers)) - 1)) {
        const auto old = atomicOr(reinterpret_cast<unsigned long long*>(visited) + word, merged);
        const auto fresh = merged & ~old;
        if (fresh) {
            auto* out = reinterpret_cast<unsigned long long*>(frontier) + word;
            const auto prior = atomicOr(out, fresh);
            if (!prior && banks == mgbfs_dense_active_banks)
                mgbfs_dense_register_tile(mgbfs_dense_active(frontier), word / mgbfs_dense_words_per_tile);
            count = __popcll(fresh);
        }
    }
    const unsigned total = __reduce_add_sync(live, count);
    if (total && lane == unsigned(__ffs(int(live)) - 1))
        atomicAdd(reinterpret_cast<unsigned long long*>(accepted), total);
#else
    mgbfs_dense_claim(visited, frontier, banks, local, accepted);
#endif
}

}  // namespace mgbfs_csr

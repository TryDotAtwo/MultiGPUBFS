#pragma once

#include "bitmap_owner_page.cuh"
#include "generic_action.cuh"
#include "generic_route.h"

// The host certifies the full distinct ordinal domain and exactly one swap
// of each consecutive position. Layouts determine how exact ranks are owned.
struct DenseAdjacentRankArgs {
    const uint64_t* parent_locals;
    const uint32_t* owner_map;
    uint64_t domain;
    uint64_t owner_rows;
    uint32_t parents, degree, world, owner, shards, queue_capacity, rank_layout;
    uint32_t* counts;
    uint32_t* error;
    GenericRouteRecord* output;
};
static_assert(sizeof(DenseAdjacentRankArgs) == 88);

template<uint32_t Places>
constexpr uint64_t dense_adjacent_weight = mgbfs_bitmap_order_domain(Places);

// In the canonical orientation the lower of the two highest labels comes
// first. Before this position every lower label has half the ordinary
// completions. On return, tail is the ordinary rank after the first high label.
template<uint32_t Degree, uint32_t Position = 0>
__device__ __forceinline__ uint32_t dense_relative_first_high(uint64_t& tail) {
    constexpr uint32_t remaining = Degree - Position;
    if constexpr (remaining > 2) {
        constexpr uint64_t half = dense_adjacent_weight<remaining - 1> / 2;
        constexpr uint64_t lower_labels = (remaining - 2) * half;
        if (tail < lower_labels) {
            tail %= half;
            return dense_relative_first_high<Degree, Position + 1>(tail);
        }
        tail -= lower_labels;
    }
    return Position;
}

template<uint32_t Degree, uint32_t Left>
__device__ __forceinline__ uint64_t dense_relative_child_id(
    uint64_t rank, uint64_t child, uint64_t high_tail, uint32_t first_high,
    uint32_t right_digit, uint32_t owner) {
    if (Left == first_high) {
        if (right_digit == Degree - 2 - Left) {
            // Swapping the two high labels changes only the orientation.
            return rank + high_tail + (owner ^ 1u);
        }
        return child + child % dense_adjacent_weight<Degree - 2 - Left> + owner;
    }
    if (Left + 1 == first_high) {
        return child + child % dense_adjacent_weight<Degree - 1 - Left> + owner;
    }
    // A move before the first high label preserves the tail. After that
    // label it preserves the ordinary prefix, so the tail changes by delta.
    const uint64_t tail = Left < first_high ? high_tail : child - (rank - high_tail);
    return child + tail + owner;
}

template<uint32_t Degree, uint32_t Left, bool Relative>
__device__ __forceinline__ void dense_emit_adjacent(
    const DenseAdjacentRankArgs& args, uint32_t parent, uint64_t rank, uint64_t tail,
    uint32_t a, uint32_t first_high, uint64_t high_tail,
    uint32_t* keys, uint32_t* origins, uint64_t* identities) {
    constexpr auto left_weight = dense_adjacent_weight<Degree - 1 - Left>;
    constexpr auto right_weight = dense_adjacent_weight<Degree - 2 - Left>;
    const uint32_t b = uint32_t(tail / right_weight);
    // a <= b iff the two symbols are increasing. Only these two Lehmer
    // digits change. All four weighted terms are in the exact rank domain.
    const bool increasing = a <= b;
    const uint64_t child = rank - uint64_t(a) * left_weight - uint64_t(b) * right_weight
        + uint64_t(b + increasing) * left_weight + uint64_t(a - !increasing) * right_weight;
    uint64_t id;
    if constexpr (Relative) {
        id = dense_relative_child_id<Degree, Left>(rank, child, high_tail, first_high, b, args.owner);
    } else {
        id = args.rank_layout == mgbfs_bitmap_rank_interval
            ? mgbfs_interval_owner_id(child, args.world, args.domain)
            : child;
    }
    const uint32_t owner = uint32_t(id % args.world);
    const uint32_t target = args.owner_map ? args.owner_map[owner] : owner;
    const uint32_t shard = uint32_t((uint64_t(uint32_t(mix64(id))) * args.shards) >> 32);
    const uint32_t index = Left * args.parents + parent;
    if (target >= args.world) atomicOr(args.error, 2u);
    keys[index] = target < args.world ? target * args.shards + shard : 0;
    origins[index] = index;
    identities[index] = id;
    if constexpr (Left + 2 < Degree)
        dense_emit_adjacent<Degree, Left + 1, Relative>(
            args, parent, rank, tail - uint64_t(b) * right_weight, b,
            first_high, high_tail, keys, origins, identities);
}

template<uint32_t Degree, bool Relative>
__global__ void dense_prepare_adjacent_ranks(DenseAdjacentRankArgs args, uint32_t* keys,
                                              uint32_t* origins, uint64_t* identities) {
    constexpr auto weight = dense_adjacent_weight<Degree - 1>;
    const uint64_t interval = args.rank_layout == mgbfs_bitmap_rank_interval
        ? mgbfs_interval_owner_begin(args.owner, args.world, args.domain)
        : 0;
    for (uint32_t parent = blockIdx.x * blockDim.x + threadIdx.x; parent < args.parents;
         parent += blockDim.x * gridDim.x) {
        const uint64_t local = args.parent_locals[parent];
        const uint64_t interleaved = args.rank_layout == mgbfs_bitmap_rank_interval
            ? interval + local : local * args.world + args.owner;
        if (local >= args.owner_rows || interleaved >= args.domain) {
            atomicOr(args.error, 8u);
            for (uint32_t gen = 0; gen < Degree - 1; ++gen) {
                const uint32_t index = gen * args.parents + parent;
                keys[index] = 0;
                origins[index] = index;
                identities[index] = UINT64_MAX;
            }
            continue;
        }
        uint32_t first_high = 0;
        uint64_t high_tail = 0;
        uint64_t rank = interleaved;
        if constexpr (Relative) {
            high_tail = local;
            first_high = dense_relative_first_high<Degree>(high_tail);
            // The canonical ordinary prefix has twice as many completions.
            rank = 2 * local - high_tail;
        }
        const uint32_t first = uint32_t(rank / weight);
        dense_emit_adjacent<Degree, 0, Relative>(
            args, parent, rank, rank - uint64_t(first) * weight, first,
            first_high, high_tail, keys, origins, identities);
    }
}

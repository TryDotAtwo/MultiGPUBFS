#pragma once
#include <stdint.h>
#include <limits.h>

// Internal layout tags reserved above the maximum ordinary owner page.
constexpr uint32_t mgbfs_bitmap_weighted_rank_interval = 1u << 28;
constexpr uint32_t mgbfs_bitmap_mixed_rank_interval = 1u << 29;
constexpr uint32_t mgbfs_bitmap_rank_interval = 1u << 30;
constexpr uint32_t mgbfs_bitmap_suffix_mask = 31;

__host__ __device__ constexpr bool mgbfs_bitmap_has_rank_interval(uint32_t layout) {
    return (layout & ~mgbfs_bitmap_suffix_mask) == mgbfs_bitmap_rank_interval;
}

__device__ __forceinline__ uint64_t mgbfs_interval_owner_begin(uint32_t owner,
                                                              uint32_t world, uint64_t total) {
    const uint64_t remainder = total % world;
    return uint64_t(owner) * (total / world) + (owner < remainder ? owner : remainder);
}

__device__ __forceinline__ uint64_t mgbfs_interval_owner_id(uint64_t rank,
                                                           uint32_t world, uint64_t total) {
    if (world == 1) return rank;
    if (world == 2) {
        const uint64_t half = total / 2 + total % 2;
        const uint32_t owner = rank >= half;
        return (rank - half * owner) * 2 + owner;
    }
    const uint64_t rows = total / world;
    const uint64_t remainder = total % world;
    const uint64_t wide_prefix = remainder * (rows + 1);
    uint64_t owner, local;
    if (rank < wide_prefix) {
        owner = rank / (rows + 1);
        local = rank % (rows + 1);
    } else {
        owner = remainder + (rank - wide_prefix) / rows;
        local = (rank - wide_prefix) % rows;
    }
    return local * world + owner;
}

// The host agrees on complete, strictly increasing exclusive ends before use.
__device__ __forceinline__ uint32_t mgbfs_weighted_bitmap_owner(
    uint64_t rank, const uint64_t* ends, uint32_t world) {
    uint32_t low = 0, high = world;
    while (low < high) {
        const uint32_t middle = low + (high - low) / 2;
        if (rank < ends[middle]) high = middle;
        else low = middle + 1;
    }
    return low;
}

__device__ __forceinline__ uint32_t mgbfs_suffix_coordinate(uint32_t i, uint32_t elements,
                                                           uint32_t suffix) {
    return i < suffix ? elements - 1 - i : i - suffix;
}

constexpr uint32_t mgbfs_bitmap_relative_order = 1u << 31;
constexpr uint64_t mgbfs_bitmap_order_domain(uint32_t n) {
    return n < 2 ? 1 : n * mgbfs_bitmap_order_domain(n - 1);
}
constexpr uint32_t mgbfs_pack4_bits = 4;
constexpr uint32_t mgbfs_pack4_elements = sizeof(uint64_t) * CHAR_BIT / mgbfs_pack4_bits;

constexpr uint32_t mgbfs_factorial_degree_limit() {
    uint64_t product = 1;
    uint32_t degree = 1;
    while (product <= UINT64_MAX / (degree + 1)) product *= ++degree;
    return degree;
}
constexpr uint32_t mgbfs_rank_elements = mgbfs_factorial_degree_limit();
static_assert(mgbfs_rank_elements < sizeof(uint32_t) * CHAR_BIT, "distinct symbol mask too narrow");
struct MgbfsFactorials {
    uint64_t values[mgbfs_rank_elements + 1];
    __device__ __forceinline__ uint64_t operator[](uint32_t i) const { return values[i]; }
};
constexpr MgbfsFactorials mgbfs_make_factorials() {
    MgbfsFactorials table{};
    table.values[0] = 1;
    for (uint32_t i = 1; i <= mgbfs_rank_elements; ++i) table.values[i] = table.values[i - 1] * i;
    return table;
}
static __device__ __constant__ MgbfsFactorials mgbfs_bitmap_factorials = mgbfs_make_factorials();

// A permutation of [0,total): full stripes are rotated among owners; the
// final incomplete stripe keeps its original cyclic ordering. Each bit and
// stored state still has one exact ID, and per-owner bitmap lengths stay put.
static __device__ __forceinline__ uint64_t mgbfs_bitmap_page_mix(uint64_t x){
 x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);
}
static __device__ __forceinline__ uint64_t mgbfs_bitmap_permute_owner_id(
 uint64_t id,uint32_t world,uint32_t page,uint64_t boundary){
 if(!page||id>=boundary)return id;
 const unsigned shift=31u-__clz(page);
 const uint64_t page_index=id>>shift,stripe=page_index/world;
 const uint64_t slot=page_index%world,owner=(slot+(mgbfs_bitmap_page_mix(stripe)%world))%world;
 const uint64_t local=(stripe<<shift)+(id&(uint64_t(page)-1));
 return local*world+owner;
}

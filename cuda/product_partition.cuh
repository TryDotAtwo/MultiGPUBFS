#pragma once

#include <cstddef>
#include "dense_adjacent_rank.cuh"

struct DenseProductRankArgs {
    DenseAdjacentRankArgs base;
    const uint64_t* program;
    uint32_t generators;
};
static_assert(sizeof(DenseProductRankArgs) == 104);

// Optional, append-only via a new symbol. V1 route callers use the
// occupancy candidate and need no knowledge of the host launch receipt.
struct EndpointLaunchV1 {
    uint32_t sm, warp, max_grid, max_threads, regs, shared_bytes, local_bytes;
    uint32_t compact, compact_active, wide, wide_active, threads, blocks;
};
static_assert(sizeof(EndpointLaunchV1) == 13 * sizeof(uint32_t));

// Optional dense push on a private, cleared future bank. The transient
// acceptance counter is separate from every ordinary RX owner counter.
struct EndpointClaimV1 {
    uint64_t *visited, *frontier;
    uint32_t* accepted;
    uint32_t banks, rank;
};
static_assert(sizeof(EndpointClaimV1) == 32);

// The scheduler supplies a width or zero for the resource fallback. A
// caller-owned array can collect every legal whole-warp residency in a
// single ordinary launch; index i addresses (i+1)*warp threads.
struct EndpointScheduleV1 {
    uint32_t* active;
    uint32_t capacity, threads;
};
static_assert(sizeof(EndpointScheduleV1) == 16);

// Product routes with interior buckets. These host-only fields describe
// the admitted scan workspace, the exact tiling and the branch that ran.
// Neither an allocation nor the wire format depends on this choice.
struct ProductPartitionV1 {
    uint64_t scan_bytes, available_bytes;
    uint32_t tiles, cells, eligible, active;
};
static_assert(sizeof(ProductPartitionV1) == 32);

extern "C" int mgbfs_segmented_product_partition_v1(
    const DenseProductRankArgs* input, const uint64_t* owner_ends, uint32_t mixed,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream,
    const EndpointScheduleV1* schedule, EndpointLaunchV1* receipt, uint32_t requested,
    ProductPartitionV1* info);

// Cartesian product of the two producer layouts (cached parent or
// independently scheduled labels) and two delivery modes. Interior
// buckets offer stable radix or counting. Exterior buckets offer normal
// emission or a checked private claim. A zero entry is unavailable.
struct ProductProfilesV1 {
    EndpointLaunchV1 mode[2][2]; // [alternate delivery][split labels]
};
static_assert(sizeof(ProductProfilesV1) == 4 * sizeof(EndpointLaunchV1));

struct ProductRegisterV1 {
    ProductProfilesV1* inspect; // optional output on a productive control
    uint32_t split;            // requested lifetime
    uint32_t active;           // lifetime that actually ran
    uint32_t workers;          // productive lanes before grid capping
    // Bit (2*alternate + split) requests a profile. Zero requests all.
    // The baseline is always included whenever inspect is non-null.
    uint32_t inspect_mask;
};
static_assert(sizeof(ProductRegisterV1) == 24);

extern "C" int mgbfs_segmented_product_register_v1(
    const DenseProductRankArgs* input, const uint64_t* owner_ends, uint32_t mixed,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream,
    const EndpointScheduleV1* schedule, EndpointLaunchV1* receipt,
    const EndpointClaimV1* admissible_claim, uint32_t alternate,
    ProductPartitionV1* partition, ProductRegisterV1* policy);

#ifndef MGBFS_TOPSPIN_FRONTIER_H
#define MGBFS_TOPSPIN_FRONTIER_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(MGBFS_TOPSPIN_BUILD)
#define MGBFS_TOPSPIN_EXPORT __declspec(dllexport)
#else
#define MGBFS_TOPSPIN_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum MgbfsTopspinMode {
    MGBFS_TOPSPIN_DENSE = 0,
    MGBFS_TOPSPIN_RING = 1,
    MGBFS_TOPSPIN_PARITY_COMPRESSED = 4,
    MGBFS_TOPSPIN_PARITY_TWO_BIT = 8,
    MGBFS_TOPSPIN_DIHEDRAL_TWO_BIT = 16,
    MGBFS_TOPSPIN_DIHEDRAL_FOUR_BIT = 32,
    MGBFS_TOPSPIN_DIHEDRAL_EIGHT_BIT = 64,
    MGBFS_ORBIT_PACKED_THREE_BIT = 128,
    MGBFS_ORBIT_PACKED_FIVE_BIT = 256,
    MGBFS_ORBIT_PACKED_SIX_BIT = 512,
    MGBFS_ORBIT_PACKED_SEVEN_BIT = 1024,
};
enum MgbfsTopspinStatus {
    MGBFS_TOPSPIN_COMPLETE = 0,
    MGBFS_TOPSPIN_CANCELLED = 1,
    MGBFS_TOPSPIN_RING_CAPACITY = 2,
    MGBFS_TOPSPIN_LAYER_CAPACITY = 3,
};

typedef struct MgbfsTopspinResultV1 {
    uint64_t states;
    uint64_t wall_ns;
    uint64_t warmup_ns;
    uint64_t frontier_peak_bytes;
    uint64_t allocated_bytes[2];
    uint64_t sampled_used_bytes[2];
    uint64_t sent_bytes;
    uint64_t sent_messages;
    uint32_t layer_count;
    uint32_t penultimate_count;
    uint32_t terminal_count;
    uint32_t status;
} MgbfsTopspinResultV1;

// Local exact TopSpin for one or two distinct CUDA ordinals. V2 accepts all k
// for 1 <= n <= 13, and small cycle/dihedral and parity-partitioned rank domains
// through n=16. V1 retains the original TopSpin(n,4) support for n=9,12,13.
// V2 mode PARITY_COMPRESSED is dense TopSpin(18,9) on two devices, or (14,9)
// as a smaller validation of the same rank codec.
// V2 mode PARITY_TWO_BIT uses the same exact rank and a shared 2-bit arena.
// Ring capacity is in records per bank per device. Zero uses the rank domain.
// Optional terminal buffers have terminal_capacity entries each, and are filled
// in increasing exact rank order. UINT32_MAX means the result was unavailable.
// Return value is zero for completed or bounded partial results and nonzero for
// invalid arguments or CUDA failures. A nonzero cancel result ends traversal at
// the last committed layer. The callback is invoked on the calling CPU thread.
// The capability reports supported opt-in arena bits without starting CUDA.
// Last traversal on the calling thread, excluding warmups.
// After a successful traversal on the same thread, write world*world
// payload bytes in source-major rank order. Returns world or zero on mismatch.
MGBFS_TOPSPIN_EXPORT uint32_t mgbfs_orbit_peer_bytes_v1(uint64_t* out, uint32_t world);

MGBFS_TOPSPIN_EXPORT void mgbfs_orbit_width_stats_v1(uint64_t out[4]);
MGBFS_TOPSPIN_EXPORT uint32_t mgbfs_orbit_packed_modes_v1(void);
MGBFS_TOPSPIN_EXPORT uint32_t mgbfs_topspin_arena_modes_v1(void);

MGBFS_TOPSPIN_EXPORT int mgbfs_topspin_traverse_v1(
    uint32_t n, uint32_t k, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity_per_device, uint64_t* layer_counts,
    uint32_t layer_capacity, uint32_t* penultimate_ids, uint32_t* terminal_ids,
    uint32_t terminal_capacity, MgbfsTopspinResultV1* result, int (*cancel)(void*),
    void* cancel_context, char* error, size_t error_capacity);

MGBFS_TOPSPIN_EXPORT int mgbfs_topspin_traverse_v2(
    uint32_t n, uint32_t k, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity_per_device, uint64_t* layer_counts,
    uint32_t layer_capacity, uint64_t* penultimate_ids, uint64_t* terminal_ids,
    uint32_t terminal_capacity, MgbfsTopspinResultV1* result, int (*cancel)(void*),
    void* cancel_context, char* error, size_t error_capacity);

// V3 accepts distinct local devices up to the advertised ABI limit. The two
// required telemetry arrays have metric_capacity entries each, in device order.
// The first two entries are also written into the original result fields.
MGBFS_TOPSPIN_EXPORT uint32_t mgbfs_topspin_max_devices_v3(void);

MGBFS_TOPSPIN_EXPORT int mgbfs_topspin_traverse_v3(
    uint32_t n, uint32_t k, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity_per_device, uint64_t* layer_counts,
    uint32_t layer_capacity, uint64_t* penultimate_ids, uint64_t* terminal_ids,
    uint32_t terminal_capacity, MgbfsTopspinResultV1* result, int (*cancel)(void*),
    void* cancel_context, char* error, size_t error_capacity, uint64_t* allocated_bytes_by_rank,
    uint64_t* sampled_used_bytes_by_rank, uint32_t metric_capacity);

// Observed rank intervals and resident Dense state storage. The intervals
// count rings, not bytes or reached states. A ring traversal has no fixed
// Dense frontier certificate, so it returns zero planes and arena bytes.
typedef struct MgbfsOrbitRankV1 {
    uint64_t owner_end;
    uint64_t addressable_states;
    uint64_t arena_bytes;
    uint32_t bits_per_state;
    uint32_t planes;
} MgbfsOrbitRankV1;

// Optional observation interface to the same traversal as the legacy
// entrypoints. Omit permutations for TopSpin(n,k). Otherwise supply move
// rows, with dihedral=1 for a dihedral codec (optionally tokens and stride).
// The three rank arrays have metric_capacity entries. committed_ns has
// layer_capacity entries. Its initialized prefix is exactly layer_count,
// including the root, on the result.wall_ns clock excluding ID extraction.
// stop_at_commit=1 stops a bounded prefix before another expansion.
MGBFS_TOPSPIN_EXPORT int mgbfs_orbit_traverse_profile_v1(
    uint32_t n, uint32_t k, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity_per_device, uint64_t* layer_counts,
    uint32_t layer_capacity, uint64_t* penultimate_ids, uint64_t* terminal_ids,
    uint32_t terminal_capacity, MgbfsTopspinResultV1* result, int (*cancel)(void*),
    void* cancel_context, char* error, size_t error_capacity, uint64_t* allocated_bytes_by_rank,
    uint64_t* sampled_used_bytes_by_rank, uint32_t metric_capacity,
    const uint32_t* permutations, uint32_t move_count, uint32_t dihedral,
    const uint32_t* start_tokens, const uint64_t* owner_ends, uint32_t block_stride,
    uint64_t* committed_ns, MgbfsOrbitRankV1* rank_storage, uint32_t stop_at_commit);

// Exact Dense traversal for distinct labels in canonical cycle coordinates.
// Each row has n source positions. An explicit row (1,2,...,n-1,0) is
// required. Terminal IDs use the factorial rank of the suffix after the
// anchor label, with the odd-degree even-permutation discount when certified.
MGBFS_TOPSPIN_EXPORT int mgbfs_rotation_traverse_v1(
    uint32_t n, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity_per_device, uint64_t* layer_counts,
    uint32_t layer_capacity, uint64_t* penultimate_ids, uint64_t* terminal_ids,
    uint32_t terminal_capacity, MgbfsTopspinResultV1* result, int (*cancel)(void*),
    void* cancel_context, char* error, size_t error_capacity, uint64_t* allocated_bytes_by_rank,
    uint64_t* sampled_used_bytes_by_rank, uint32_t metric_capacity, const uint32_t* permutations,
    uint32_t move_count);

// Exact Dense traversal for distinct labels in dihedral coordinates. Each of the 2*n phases
// is a separate state, and only the supplied permutation rows generate edges.
// Once layer_capacity layers have been committed, stop before expanding the
// last one unless all states in the admitted domain have been reached.
MGBFS_TOPSPIN_EXPORT uint32_t mgbfs_dihedral_max_degree_v1(void);
MGBFS_TOPSPIN_EXPORT uint32_t mgbfs_dihedral_antipodal_v1(void);
MGBFS_TOPSPIN_EXPORT uint32_t mgbfs_dihedral_adjacent_rank_v1(void);
MGBFS_TOPSPIN_EXPORT uint32_t mgbfs_dihedral_multiset_adjacent_rank_v1(void);
MGBFS_TOPSPIN_EXPORT uint32_t mgbfs_dihedral_conjugate_batch_v1(void);
MGBFS_TOPSPIN_EXPORT void mgbfs_dihedral_conjugate_groups_stats_v1(uint32_t out[2]);
MGBFS_TOPSPIN_EXPORT int mgbfs_dihedral_traverse_v1(
    uint32_t n, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity_per_device, uint64_t* layer_counts,
    uint32_t layer_capacity, uint64_t* penultimate_ids, uint64_t* terminal_ids,
    uint32_t terminal_capacity, MgbfsTopspinResultV1* result, int (*cancel)(void*),
    void* cancel_context, char* error, size_t error_capacity, uint64_t* allocated_bytes_by_rank,
    uint64_t* sampled_used_bytes_by_rank, uint32_t metric_capacity, const uint32_t* permutations,
    uint32_t move_count);

// Free action with repeated labels. Even degrees require a third singleton
// (ordinal 2) to orient the ring when the first two are opposite.
// start_tokens contains n contiguous label ordinals in the supplied coordinate
// order. Ordinals 0 and 1 each occur once. Terminal IDs use the exact multiset
// rank within an anchor separation, followed by a distinct phase for each state.
MGBFS_TOPSPIN_EXPORT int mgbfs_dihedral_multiset_traverse_v1(
    uint32_t n, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity_per_device, uint64_t* layer_counts,
    uint32_t layer_capacity, uint64_t* penultimate_ids, uint64_t* terminal_ids,
    uint32_t terminal_capacity, MgbfsTopspinResultV1* result, int (*cancel)(void*),
    void* cancel_context, char* error, size_t error_capacity, uint64_t* allocated_bytes_by_rank,
    uint64_t* sampled_used_bytes_by_rank, uint32_t metric_capacity, const uint32_t* permutations,
    uint32_t move_count, const uint32_t* start_tokens);

// Optional start_tokens selects the exact multiset codec. Optional owner_ends
// has device_count exclusive orbit-ID bounds in physical CUDA device order.
// committed_ns, when provided, has room for layer_capacity timing samples.
// This entry also accepts DIHEDRAL_TWO_BIT, DIHEDRAL_FOUR_BIT and
// DIHEDRAL_EIGHT_BIT when advertised by mgbfs_topspin_arena_modes_v1.
MGBFS_TOPSPIN_EXPORT int mgbfs_dihedral_traverse_v2(
    uint32_t n, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity_per_device, uint64_t* layer_counts,
    uint32_t layer_capacity, uint64_t* penultimate_ids, uint64_t* terminal_ids,
    uint32_t terminal_capacity, MgbfsTopspinResultV1* result, int (*cancel)(void*),
    void* cancel_context, char* error, size_t error_capacity, uint64_t* allocated_bytes_by_rank,
    uint64_t* sampled_used_bytes_by_rank, uint32_t metric_capacity, const uint32_t* permutations,
    uint32_t move_count, const uint32_t* start_tokens, const uint64_t* owner_ends,
    uint64_t* committed_ns);

// Like v2 with a certified residue-class product instead of an ambient
// multiset rank. The first two tokens are unique orientation anchors.
MGBFS_TOPSPIN_EXPORT int mgbfs_dihedral_blocks_v1(
    uint32_t n, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity_per_device, uint64_t* layer_counts,
    uint32_t layer_capacity, uint64_t* penultimate_ids, uint64_t* terminal_ids,
    uint32_t terminal_capacity, MgbfsTopspinResultV1* result, int (*cancel)(void*),
    void* cancel_context, char* error, size_t error_capacity, uint64_t* allocated_bytes_by_rank,
    uint64_t* sampled_used_bytes_by_rank, uint32_t metric_capacity, const uint32_t* permutations,
    uint32_t move_count, const uint32_t* start_tokens, const uint64_t* owner_ends,
    uint64_t* committed_ns, uint32_t stride);

#ifdef __cplusplus
}
#endif

#undef MGBFS_TOPSPIN_EXPORT
#endif

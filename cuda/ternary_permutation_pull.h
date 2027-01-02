#pragma once
#include "topspin_frontier.h"
#if defined(_WIN32) && defined(MGBFS_TOPSPIN_BUILD)
#define MGBFS_TERNARY_EXPORT __declspec(dllexport)
#else
#define MGBFS_TERNARY_EXPORT
#endif
#ifdef __cplusplus
extern "C" {
#endif
// Optional exact count/terminal-rank ABI. Actual rows must be inverse-closed.
// Contiguous root ordinals may repeat; IDs are ordinary multiset lexicographic
// ranks. Owner intervals partition 20-state uint32 words. Every participating
// ordered peer pair must support native system-scope atomics.
MGBFS_TERNARY_EXPORT uint32_t mgbfs_ternary_permutation_pull_v1(void);
// Matrix in the supplied device order. A true off-diagonal entry requires
// both direct peer access and native atomics; no allocation or kernel launch.
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_peers_v1(
    const uint32_t* devices,uint32_t world,uint32_t* matrix);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_traverse_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank);
// Optional sparse circular frontier cache. Statistics: push layers, pull
// layers, rebuilt lists, list overflow layers, push labelled edges, pull
// neutral rank decodes. UINT64_MAX means a saturated statistic. Actual
// scratch capacity can shrink after a live allocation refusal.
MGBFS_TERNARY_EXPORT uint32_t mgbfs_ternary_permutation_hybrid_v1(void);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_traverse_hybrid_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_word_ends,
    uint64_t* layers,uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,
    uint64_t requested_entries,uint64_t scratch_headroom,uint64_t* actual_entries,uint64_t* statistics);
// Owner-distributed hybrid; metadata size in bytes is negotiated by
// the capability. All entry/headroom/actual arrays are in device order.
MGBFS_TERNARY_EXPORT uint32_t mgbfs_ternary_permutation_owned_hybrid_v1(void);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_traverse_owned_hybrid_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_word_ends,
    uint64_t* layers,uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,
    uint64_t* actual_entries,uint64_t* statistics);
// Peer modes probe returns 0=no direct read, 1=direct read, 3=also
// native atomics. Execution reports 1=single, 2=parallel atomic,
// 3=serialized owners with immutable remote reads.
MGBFS_TERNARY_EXPORT uint32_t mgbfs_ternary_permutation_peer_modes_v1(void);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_probe_peer_modes_v1(
    const uint32_t* devices,uint32_t world,uint32_t* matrix);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_traverse_peer_modes_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_word_ends,
    uint64_t* layers,uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,uint32_t* actual_mode);
// Dihedral ring/phase rank coordinates with independently checked actual
// labels. Returns the byte width of one native move descriptor.
MGBFS_TERNARY_EXPORT uint32_t mgbfs_ternary_permutation_dihedral_v1(void);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_traverse_dihedral_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_word_ends,
    uint64_t* layers,uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,
    uint64_t* statistics,uint32_t* actual_mode,uint32_t* actual_local);
// Mixed owners: seven counters (the seventh is mixed-layer overlap).
// Original hybrid ABIs retain mutually exclusive layer modes.
MGBFS_TERNARY_EXPORT uint32_t mgbfs_ternary_permutation_mixed_v1(void);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_traverse_mixed_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_word_ends,
    uint64_t* layers,uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,
    uint64_t* statistics,uint32_t use_dihedral,uint32_t* actual_mode,uint32_t* actual_local);
// Previous-only snapshot: eighth counter counts compressed push layers.
MGBFS_TERNARY_EXPORT uint32_t mgbfs_ternary_permutation_snapshot_v1(void);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_traverse_snapshot_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_word_ends,
    uint64_t* layers,uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,
    uint64_t* statistics,uint32_t use_dihedral,uint32_t* actual_mode,uint32_t* actual_local);
// One-pass chunk snapshot: ninth counter counts chunk-encoded layers.
MGBFS_TERNARY_EXPORT uint32_t mgbfs_ternary_permutation_chunk_snapshot_v1(void);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_traverse_chunk_snapshot_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_word_ends,
    uint64_t* layers,uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,
    uint64_t* statistics,uint32_t use_dihedral,uint32_t* actual_mode,uint32_t* actual_local);
// Native committed-layer clock and cooperative finite pure-pull budget.
// The nine-counter statistics and actual topology receipts are retained.
MGBFS_TERNARY_EXPORT uint32_t mgbfs_ternary_permutation_clock_v1(void);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_traverse_clock_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_word_ends,
    uint64_t* layers,uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,
    uint64_t* statistics,uint32_t use_dihedral,uint32_t allow_serial,
    uint32_t* actual_mode,uint32_t* actual_local,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop);
// Actual phase cost/work rows, plus conservative same-run selector evidence.
MGBFS_TERNARY_EXPORT uint32_t mgbfs_ternary_permutation_cost_v1(void);
MGBFS_TERNARY_EXPORT int mgbfs_ternary_permutation_traverse_cost_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_word_ends,
    uint64_t* layers,uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,
    uint64_t* statistics,uint32_t use_dihedral,uint32_t allow_serial,
    uint32_t* actual_mode,uint32_t* actual_local,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint64_t* costs);
#ifdef __cplusplus
}
#endif

#undef MGBFS_TERNARY_EXPORT

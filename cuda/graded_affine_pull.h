#pragma once
#include "topspin_frontier.h"
#if defined(_WIN32) && defined(MGBFS_TOPSPIN_BUILD)
#define MGBFS_GRADED_EXPORT __declspec(dllexport)
#else
#define MGBFS_GRADED_EXPORT
#endif
#ifdef __cplusplus
extern "C" {
#endif
// Exact count-only affine grade planes. Nonfixed root-relative ideal
// digits have a proved cyclic grade increment; power/direct witnesses
// certify a positive return of length period-1. Returned terminal IDs
// are ordinary mixed-radix ideal ordinals, not class ordinals.
// owner_word_ends partition ceil((domain/period)/32) words of each plane.
// Every nonempty participating ordered GPU pair must have direct peer access.
MGBFS_GRADED_EXPORT uint32_t mgbfs_graded_affine_pull_v1(void);
MGBFS_GRADED_EXPORT int mgbfs_graded_affine_traverse_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank);
MGBFS_GRADED_EXPORT uint32_t mgbfs_graded_affine_clock_v1(void);
MGBFS_GRADED_EXPORT int mgbfs_graded_affine_traverse_clock_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop);
MGBFS_GRADED_EXPORT uint32_t mgbfs_graded_affine_push_v1(void);
MGBFS_GRADED_EXPORT int mgbfs_graded_affine_traverse_push_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,
    const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats);
MGBFS_GRADED_EXPORT uint32_t mgbfs_graded_affine_compact_push_v1(void);
MGBFS_GRADED_EXPORT int mgbfs_graded_affine_traverse_compact_push_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,
    const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows);
MGBFS_GRADED_EXPORT uint32_t mgbfs_graded_affine_compact_cost_v1(void);
MGBFS_GRADED_EXPORT int mgbfs_graded_affine_traverse_compact_cost_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,
    const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint64_t* cost_rows);
#ifdef __cplusplus
}
#endif

#undef MGBFS_GRADED_EXPORT

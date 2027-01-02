#pragma once
#include "topspin_frontier.h"
#if defined(_WIN32) && defined(MGBFS_TOPSPIN_BUILD)
#define MGBFS_ROLLING_EXPORT __declspec(dllexport)
#else
#define MGBFS_ROLLING_EXPORT
#endif
#ifdef __cplusplus
extern "C" {
#endif
MGBFS_ROLLING_EXPORT uint32_t mgbfs_rolling_graded_affine_pull_v1(void);
MGBFS_ROLLING_EXPORT int mgbfs_rolling_graded_affine_traverse_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint64_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_rolling_graded_affine_rolling_push_v1(void);
MGBFS_ROLLING_EXPORT int mgbfs_rolling_graded_affine_traverse_rolling_push_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint64_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_rolling_graded_affine_word_v1(void);
MGBFS_ROLLING_EXPORT int mgbfs_rolling_graded_affine_traverse_word_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint64_t* witnesses,uint64_t witness_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_rolling_graded_affine_word_push_v1(void);
MGBFS_ROLLING_EXPORT int mgbfs_rolling_graded_affine_traverse_word_push_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint64_t* witnesses,uint64_t witness_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_rolling_graded_affine_rolling_push_v2(void);
MGBFS_ROLLING_EXPORT int mgbfs_rolling_graded_affine_traverse_rolling_push_v2(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint64_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_rolling_graded_affine_word_push_v2(void);
MGBFS_ROLLING_EXPORT int mgbfs_rolling_graded_affine_traverse_word_push_v2(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint64_t* witnesses,uint64_t witness_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_rolling_graded_affine_rolling_push_v3(void);
MGBFS_ROLLING_EXPORT int mgbfs_rolling_graded_affine_traverse_rolling_push_v3(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint64_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_rolling_graded_affine_word_push_v3(void);
MGBFS_ROLLING_EXPORT int mgbfs_rolling_graded_affine_traverse_word_push_v3(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint64_t* witnesses,uint64_t witness_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs);
#ifdef __cplusplus
}
#endif
#undef MGBFS_ROLLING_EXPORT

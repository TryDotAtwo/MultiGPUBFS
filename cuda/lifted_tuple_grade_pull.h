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
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_pull_v1(void);
MGBFS_ROLLING_EXPORT int mgbfs_lifted_tuple_grade_traverse_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_compact_push_v1(void);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_rolling_push_v1(void);
MGBFS_ROLLING_EXPORT int mgbfs_lifted_tuple_grade_traverse_compact_push_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_compact_cost_v1(void);
MGBFS_ROLLING_EXPORT int mgbfs_lifted_tuple_grade_traverse_compact_cost_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_word_v1(void);
MGBFS_ROLLING_EXPORT int mgbfs_lifted_tuple_grade_traverse_word_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_word_cost_v1(void);
MGBFS_ROLLING_EXPORT int mgbfs_lifted_tuple_grade_traverse_word_cost_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_word_push_v1(void);
MGBFS_ROLLING_EXPORT int mgbfs_lifted_tuple_grade_traverse_word_push_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_compact_cost_v2(void);
MGBFS_ROLLING_EXPORT int mgbfs_lifted_tuple_grade_traverse_compact_cost_v2(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_word_cost_v2(void);
MGBFS_ROLLING_EXPORT int mgbfs_lifted_tuple_grade_traverse_word_cost_v2(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_compact_cost_v3(void);
MGBFS_ROLLING_EXPORT int mgbfs_lifted_tuple_grade_traverse_compact_cost_v3(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows);
MGBFS_ROLLING_EXPORT uint32_t mgbfs_lifted_tuple_grade_word_cost_v3(void);
MGBFS_ROLLING_EXPORT int mgbfs_lifted_tuple_grade_traverse_word_cost_v3(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows);
#ifdef __cplusplus
}
#endif
#undef MGBFS_ROLLING_EXPORT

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
#ifdef __cplusplus
}
#endif
#undef MGBFS_ROLLING_EXPORT

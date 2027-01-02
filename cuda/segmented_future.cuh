#pragma once
#include "segmented_history.cuh"
#include "future_membership.h"
#include "affine_packed.h"

// Immutable sealed directed page. The host must enforce that this
// certificate applies to the already committed expansion depth.
// A cursor is the first row not yet proved to have zero future arrivals.
struct MgbfsFuturePage {
    MgbfsSegment history;
    uint64_t initialized_rows;
    uint64_t* cursor;
    uint64_t* proposed_cursor;
    uint32_t* scan_suffix;
};
enum : uint32_t {
    MGBFS_FUTURE_BAD_PAGE=1u<<21,
    MGBFS_FUTURE_BAD_COVER=1u<<22,
    MGBFS_FUTURE_BAD_CURSOR=1u<<23
};

// No incoming occurrence counter or debit is needed. Caller retains
// all page/state/cover buffers through the full drain, provides the
// correct proof at monotone committed depth, and only drops detector
// entries at cursor==initialized_rows. Physical storage still needs
// independent frontier/archive/lookup lease release.
extern "C" int mgbfs_future_scan_pages(uint32_t state_bytes,MgbfsFutureCover cover,
    const MgbfsFuturePage* pages,uint32_t page_count,uint32_t* error,void* stream);

// v2 distinguishes a common quotient ring from the physical domain.
extern "C" int mgbfs_future_scan_pages_v2(uint32_t state_bytes,MgbfsFutureCover cover,
    uint64_t physical_bound,const MgbfsFuturePage* pages,uint32_t page_count,uint32_t* error,void* stream);

// v3: branch-specific physical ranges with checked common-ring constraints.
extern "C" int mgbfs_future_scan_pages_v3(uint32_t state_bytes,MgbfsFutureCoverV3 cover,
    const MgbfsFuturePage* pages,uint32_t page_count,uint32_t* error,void* stream);

// Packed affine v1: cover.rows is rank+1 and cover.cols=1; the last
// homogeneous coordinate is 1, the others are exact packed digits.
extern "C" int mgbfs_future_scan_packed_homogeneous_v1(uint32_t state_bytes,MgbfsFutureCoverV3 cover,
    const MgbfsFuturePage* pages,uint32_t page_count,uint32_t* error,void* stream);


// Ideal key metadata, actual q-ring congruences and the already checked
// immutable affine program share the same owning device and lifetime.
extern "C" int mgbfs_future_scan_packed_ideal_v1(uint32_t state_bytes,MgbfsFutureCoverV3 cover,
    MgbfsAffinePackedProgramV1 program,const uint32_t* program_status,
    const MgbfsFuturePage* pages,uint32_t page_count,uint32_t* error,void* stream);

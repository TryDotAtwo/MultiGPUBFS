#pragma once
#include "segmented_history.cuh"

// Experimental directed credit pages. The history ABI is unchanged;
// state/slots are immutable during the credit pass. Only one-bank pages
// are supported. The initialized count and live-key count are device
// u64 scalars, initialized to zero when the page is allocated.
struct MgbfsCreditSegment {
    MgbfsSegment history;
    void* credits;
    uint64_t* initialized;
    uint64_t* live_keys;
    uint32_t counter_bytes; // 4 or 8; selected by the certified U
    uint32_t reserved;
};
enum : uint32_t {
    MGBFS_CREDIT_BAD_PAGE = 1u << 16,
    MGBFS_CREDIT_BAD_EPOCH = 1u << 17,
    MGBFS_CREDIT_MISSING_KEY = 1u << 18,
    MGBFS_CREDIT_OVERDRAW = 1u << 19,
    MGBFS_CREDIT_BAD_LIVE_COUNT = 1u << 20
};

// Exclusive after every accepting lane and spill have drained. Initialize
// exactly [begin,end). A failed initialization/accounting is TERMINAL;
// never retry it on the same pages. Error scalar must be zero on entry.
extern "C" int mgbfs_credit_initialize(MgbfsCreditSegment page, uint64_t begin,
    uint64_t end, uint64_t incoming_cap, uint32_t* error, void* stream);

// Count every ORIGINAL committed occurrence exactly once, not accepted
// rows or spill survivors. All pages must be present and initialized;
// pending slots are forbidden. No page may be released until the entire
// credit pass and the rank-wide commit barrier finish.
extern "C" int mgbfs_credit_flat_u8(const uint8_t* input, const uint64_t* hashes,
    uint32_t count, uint32_t elements, const MgbfsCreditSegment* pages,
    uint32_t page_count, uint32_t* error, void* stream);
extern "C" int mgbfs_credit_flat_i64(const int64_t* input, const uint64_t* hashes,
    uint32_t count, uint32_t elements, const MgbfsCreditSegment* pages,
    uint32_t page_count, uint32_t* error, void* stream);

// Ordinary bounded local/remote dense route inbox; all original queue
// counts are preserved. No compact/deduplicating transport is admitted.
extern "C" int mgbfs_credit_routes(uint32_t state_bytes, uint32_t elements,
    const void* local, const void* remote, const GenericRouteRecord* local_meta,
    const GenericRouteRecord* remote_meta, const uint32_t* local_counts,
    const uint32_t* remote_counts, uint32_t rank, uint32_t world,
    uint32_t shard, uint32_t shards, uint32_t q, uint32_t packed,
    const MgbfsCreditSegment* pages, uint32_t page_count,
    uint32_t* error, void* stream);

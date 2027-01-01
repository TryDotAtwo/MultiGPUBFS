#pragma once
#include "segmented_credit.cuh"

// Keep these masks in lockstep with segmented_history.cu. Lookup is
// separated from atomic debit so the exact collision and payload contract
// can be exercised by a normal C++ compiler without a CUDA installation.
namespace mgbfs_credit_lookup {
constexpr uint64_t empty = ~uint64_t(0);
constexpr uint64_t retired = empty-1;
constexpr uint64_t pending = uint64_t(1)<<63;
constexpr uint64_t prefix_mask = 0x7ffffffc00000000ULL;
constexpr uint64_t row_mask = (uint64_t(1)<<32)-1;
constexpr uint64_t payload_mask = (uint64_t(1)<<34)-1;
constexpr uint64_t local_rows = uint64_t(1)<<32;

#ifdef __CUDACC__
#define MGBFS_CREDIT_HD __host__ __device__
#define MGBFS_CREDIT_LOOKUP __device__
#else
#define MGBFS_CREDIT_HD
#define MGBFS_CREDIT_LOOKUP
#endif
MGBFS_CREDIT_HD inline bool valid_page_shape(const MgbfsCreditSegment& p) {
    const auto& h=p.history;
    return h.slots && h.states && h.banks==1 && h.capacity && h.capacity<=local_rows &&
           h.slots_count && !(h.slots_count&(h.slots_count-1)) &&
           p.credits && p.initialized && p.live_keys && !p.reserved &&
           (p.counter_bytes==4 || p.counter_bytes==8);
}

struct Match {
    uint32_t page;
    uint64_t row;
    uint32_t error;
};
template<class State,class Input,class Bucket>
MGBFS_CREDIT_LOOKUP inline Match find(const Input& input,uint32_t child,
    const MgbfsCreditSegment* pages,uint32_t page_count,Bucket bucket) {
    const uint64_t hash=input.hash(child,0,64),prefix=hash&prefix_mask;
    for(uint32_t k=0;k<page_count;++k) {
        const MgbfsCreditSegment p=pages[k];
        if(!valid_page_shape(p)||*p.initialized>p.history.capacity)
            return {0,0,MGBFS_CREDIT_BAD_PAGE};
        const auto& h=p.history;
        const uint64_t start=bucket(hash,h.slots_count);
        for(uint64_t probe=0;probe<h.slots_count;++probe) {
            const uint64_t observed=h.slots[(start+probe)&(h.slots_count-1)];
            if(observed==empty) break;
            if(observed==retired) continue;
            if(observed&pending) return {0,0,MGBFS_CREDIT_BAD_EPOCH};
            if((observed&prefix_mask)!=prefix) continue;
            const uint64_t payload=observed&payload_mask,row=payload&row_mask;
            if(payload!=row||row>=*p.initialized)
                return {0,0,MGBFS_CREDIT_BAD_PAGE};
            const auto* states=static_cast<const State*>(h.states);
            bool equal=true;
            for(uint32_t e=0;e<input.elements;++e)
                if(input.value(child,e)!=int64_t(states[uint64_t(e)*h.capacity+row])) {
                    equal=false;break;
                }
            if(equal) return {k,row,0};
        }
    }
    return {0,0,MGBFS_CREDIT_MISSING_KEY};
}
#undef MGBFS_CREDIT_HD
#undef MGBFS_CREDIT_LOOKUP
} // namespace mgbfs_credit_lookup

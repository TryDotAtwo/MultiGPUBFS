#pragma once
#include <cstdint>
#include <algorithm>
#include <vector>
#include <new>

namespace mgbfs::ternary_layer_cost {
// All counts are logical work, not claims about physical traffic.
struct Row {
    uint64_t total_ns=0,prepare_ns=0,sample_ns=0,push_ns=0,clear_ns=0,pull_ns=0;
    uint64_t prepare_words=0,snapshot_payload_bytes=0,source_scan_words=0,
        push_edges=0,pull_words=0,pull_neutral=0,clear_previous=0;
    uint64_t previous=0,current=0,following=0,push_owners=0,pull_owners=0;
    uint64_t decision=0,push_lo=0,push_hi=0,pull_lo=0,pull_hi=0;
    uint64_t push_mask_lo=0,push_mask_hi=0,pull_mask_lo=0,pull_mask_hi=0,
        scan_mask_lo=0,scan_mask_hi=0;
};
constexpr unsigned fields=29;
static_assert(sizeof(Row)==fields*sizeof(uint64_t));
inline void set_owner(uint64_t& lo,uint64_t& hi,unsigned i){(i<64?lo:hi)|=uint64_t{1}<<(i%64);}
inline void add(uint64_t& a,uint64_t b){a=b>UINT64_MAX-a?UINT64_MAX:a+b;}

// An empirical range from actual same-run observations. Coordinates
// are unweighted work/shape features, not a proof of monotone runtime.
// Require a sample on each side of every coordinate; no extrapolation.
struct Point {uint64_t a=0,b=0,ns=0;};
struct Envelope {uint64_t lo=0,hi=0;bool valid=false;};
inline Envelope bracket(const std::vector<Point>& samples,uint64_t a,uint64_t b){
    uint64_t lo=UINT64_MAX,hi=0,lower_max=0,upper_min=UINT64_MAX;
    for(const auto& p:samples){
        if(p.a<=a&&p.b<=b){lo=std::min(lo,p.ns);lower_max=std::max(lower_max,p.ns);}
        if(p.a>=a&&p.b>=b){hi=std::max(hi,p.ns);upper_min=std::min(upper_min,p.ns);}
    }
    return lo!=UINT64_MAX&&hi&&lower_max<=upper_min?Envelope{lo,hi,true}:Envelope{};
}
struct Evidence {
    std::vector<Point> push,pull;
    bool disabled=false;
    void observe(bool pushed,uint64_t a,uint64_t b,uint64_t ns){
        // A zero-resolution observation cannot price another action.
        if(!ns||disabled)return;
        try{(pushed?push:pull).push_back({a,b,ns});}
        catch(const std::bad_alloc&){disabled=true;push.clear();pull.clear();}
    }
    bool ready()const{return !disabled&&!push.empty()&&!pull.empty();}
    // Return 0 for no empirical override, 1 for push, 2 for pull.
    // Pull may discard a useful complete ring; only choose it over
    // push when any nonempty next layer would invalidate that ring too.
    unsigned choose(uint64_t edges,uint64_t previous,uint64_t neutral,uint64_t complement,
                    bool full_ring,Row& receipt)const{
        const auto p=bracket(push,edges,previous),l=bracket(pull,neutral,complement);
        if(!p.valid||!l.valid)return 0;
        receipt.push_lo=p.lo;receipt.push_hi=p.hi;receipt.pull_lo=l.lo;receipt.pull_hi=l.hi;
        if(p.hi<l.lo)return 1;
        if(full_ring&&l.hi<p.lo)return 2;
        return 0;
    }
};
}

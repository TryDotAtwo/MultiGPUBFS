#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>

namespace mgbfs::low_bit_deadline {
using Clock=std::chrono::steady_clock;
inline uint64_t ns(Clock::time_point start){
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());
}
// Deadline is a duration on the current native steady clock, supplied
// by the worker immediately before entry. The callback remains the
// authoritative external cancellation check.
struct Budget {
    const uint64_t duration;
    const Clock::time_point start=Clock::now();
    explicit Budget(uint64_t d):duration(d){}
    bool finite()const{return duration!=UINT64_MAX;}
    uint64_t remaining()const{
        if(!finite())return UINT64_MAX;
        const uint64_t elapsed=ns(start);
        return elapsed>=duration?0:duration-elapsed;
    }
    bool stop(int (*cancel)(void*),void* context)const{
        const bool external=cancel&&cancel(context);
        return external||!remaining();
    }
};
struct Meter {
    // Conservative envelope over actual completed chunks in this very
    // rank/kernel. It is not a bound on an unseen device or layer.
    uint64_t slow_ns_per_word=0;
    void observe(uint64_t elapsed,uint64_t words){
        if(words&&elapsed)
            slow_ns_per_word=std::max(slow_ns_per_word,elapsed/words+(elapsed%words!=0));
    }
    uint64_t next(uint64_t pending,uint64_t first_wave,uint64_t remaining)const{
        if(!pending||!remaining)return 0;
        if(remaining==UINT64_MAX)return pending;
        if(!slow_ns_per_word)return std::min(pending,first_wave);
        return std::min(pending,remaining/slow_ns_per_word);
    }
};
// Returned status distinguishes observed-duration deferral from external
// cancellation; neither is a proof of impossibility.
enum ScanStop : uint32_t { NONE=0, EXPIRED_OR_CANCELLED=1, OBSERVED_CHUNK_DEFERRED=2 };
// Launch disjoint chunks, measured only after successful synchronization.
// Each rank owns a persistent meter for exactly its admitted kernel.
// A serial peer sweep preserves immutable remote reads; concurrent mode
// observes the whole synchronized batch for every participating rank.
template<class Ranks,class Launch,class Sync>
ScanStop bounded_scan(Ranks& ranks,unsigned world,const Budget& budget,int (*cancel)(void*),
    void* context,bool serial,Launch launch,Sync sync){
    std::array<uint64_t,std::tuple_size<Ranks>::value> offset{},count{};
    if(serial){
        for(unsigned i=0;i<world;++i){
            auto& r=ranks[i];
            while(offset[i]<r.words){
                if(budget.stop(cancel,context))return EXPIRED_OR_CANCELLED;
                const uint64_t wave=uint64_t(r.blocks)*r.threads/32;
                const uint64_t n=r.meter.next(r.words-offset[i],wave,budget.remaining());
                if(!n)return OBSERVED_CHUNK_DEFERRED;
                auto start=Clock::now();launch(i,offset[i],n);sync(i);
                r.meter.observe(ns(start),n);offset[i]+=n;
            }
        }
        return NONE;
    }
    while(true){
        bool pending=false;
        for(unsigned i=0;i<world;++i)pending|=offset[i]<ranks[i].words;
        if(!pending)return NONE;
        if(budget.stop(cancel,context))return EXPIRED_OR_CANCELLED;
        const auto remaining=budget.remaining();
        for(unsigned i=0;i<world;++i){
            auto& r=ranks[i];
            const uint64_t wave=uint64_t(r.blocks)*r.threads/32;
            count[i]=r.meter.next(r.words-offset[i],wave,remaining);
            if(offset[i]<r.words&&!count[i])return OBSERVED_CHUNK_DEFERRED;
        }
        auto start=Clock::now();
        for(unsigned i=0;i<world;++i)if(count[i])launch(i,offset[i],count[i]);
        for(unsigned i=0;i<world;++i)if(count[i])sync(i);
        const auto elapsed=ns(start);
        for(unsigned i=0;i<world;++i)if(count[i]){
            ranks[i].meter.observe(elapsed,count[i]);offset[i]+=count[i];
        }
    }
}

}

#pragma once
#include "rolling_grade_radix.hpp"
#include "graded_plane_push.hpp"
#include "graded_compact_snapshot.hpp"

namespace mgbfs::rolling_grade_push {
using namespace mgbfs::rolling_grade;
using Counter=mgbfs::graded_plane_push::Counter;
struct AgeCodec {
    Radix radix{};
    unsigned width=0;
    __device__ uint32_t mask(uint32_t value,unsigned age,uint64_t word,uint64_t domain)const{
        return age_mask(radix,value,age,word,domain);
    }
    __device__ void clear(uint32_t* arena,uint64_t id,unsigned age,Counter* errors)const{
        auto* at=arena+id/width;const unsigned lane=id%width;
        uint32_t before=atomicAdd(at,0u);
        while(radix.digit(before,lane)==age){
            uint32_t after=before-age*radix.powers[lane];
            const uint32_t observed=atomicCAS(at,before,after);
            if(observed==before)return;
            before=observed;
        }
        atomicAdd(errors,Counter(1));
    }
};
using Launches=mgbfs::graded_compact_snapshot::CodecLaunches<AgeCodec>;
using Plan=mgbfs::graded_compact_snapshot::CodecPlan<AgeCodec>;
struct View {
    mgbfs::graded_plane_push::View owners;
    Radix radix;
    unsigned age;
};
template<bool Distributed>
__device__ inline void discover(View view,uint64_t id){
    const uint64_t word=id/view.radix.slots;const unsigned lane=id%view.radix.slots;
    uint32_t* target;Counter* count;
    if constexpr(Distributed){
        unsigned lo=0,hi=view.owners.world;
        while(lo<hi){unsigned m=(lo+hi)/2;if(word<view.owners.owners[m].end)hi=m;else lo=m+1;}
        const auto& dst=view.owners.owners[lo];if(!dst.target)return;
        target=dst.target+word-(lo?view.owners.owners[lo-1].end:0);count=dst.count;
    }else{
        target=view.owners.target+word-view.owners.begin;count=view.owners.count;
    }
    const auto delta=view.age*view.radix.powers[lane];
    // Until all generators synchronize, every nonzero digit is a blocker.
    if constexpr(Distributed){
        cuda::atomic_ref<uint32_t,cuda::thread_scope_system> a(*target);
        auto old=a.load(cuda::memory_order_relaxed);
        while(!view.radix.digit(old,lane)){
            if(a.compare_exchange_weak(old,old+delta,cuda::memory_order_relaxed)){
                cuda::atomic_ref<Counter,cuda::thread_scope_system> c(*count);
                c.fetch_add(1,cuda::memory_order_relaxed);return;
            }
        }
    }else{
        auto old=atomicAdd(target,0u);
        while(!view.radix.digit(old,lane)){
            const auto got=atomicCAS(target,old,old+delta);
            if(got==old){atomicAdd(count,Counter(1));return;}
            old=got;
        }
    }
}
// Full snapshot is the old packed words, retained only until generation
// ends. Unique writing threads remove exactly the reused old age.
static __global__ void clear_full(Radix radix,unsigned age,uint64_t domain,uint64_t words,
                           const uint32_t* old,uint32_t* arena,Counter* errors){
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(uint64_t w=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;w<words;w+=stride){
        const uint32_t mask=age_mask(radix,old[w],age,w,domain);
        const uint32_t observed=arena[w];
        if((age_mask(radix,observed,age,w,domain)&mask)!=mask){atomicAdd(errors,Counter(1));continue;}
        arena[w]=clear_age_mask(radix,observed,age,mask);
    }
}
}

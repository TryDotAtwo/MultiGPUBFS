#pragma once
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdint>

namespace mgbfs::graded_plane_push {
using Counter=unsigned long long;
struct Meta {
    uint32_t* target=nullptr;
    const uint32_t* previous=nullptr;
    Counter* count=nullptr;
    uint64_t end=0;
};
static_assert(sizeof(Meta)==32);
struct View {
    uint32_t* target=nullptr;
    const uint32_t* previous=nullptr;
    Counter* count=nullptr;
    uint64_t begin=0;
    const Meta* owners=nullptr;
    unsigned world=0;
};
template<bool Distributed>
__device__ inline void discover(View view,uint64_t index){
    const uint64_t word=index/32;
    const uint32_t bit=uint32_t{1}<<(index%32);
    if constexpr(Distributed){
        unsigned lo=0,hi=view.world;
        while(lo<hi){unsigned mid=(lo+hi)/2;if(word<view.owners[mid].end)hi=mid;else lo=mid+1;}
        const auto& dst=view.owners[lo];const uint64_t begin=lo?view.owners[lo-1].end:0;
        if(!dst.target)return;
        if(dst.previous&&(dst.previous[word-begin]&bit))return;
        cuda::atomic_ref<uint32_t,cuda::thread_scope_system> a(dst.target[word-begin]);
        if(!(a.fetch_or(bit,cuda::memory_order_relaxed)&bit)){
            cuda::atomic_ref<Counter,cuda::thread_scope_system> c(*dst.count);
            c.fetch_add(1,cuda::memory_order_relaxed);
        }
    }else{
        if(view.previous&&(view.previous[word-view.begin]&bit))return;
        if(!(atomicOr(view.target+word-view.begin,bit)&bit))atomicAdd(view.count,Counter(1));
    }
}
}

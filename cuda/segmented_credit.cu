// Experimental: separately build-gated until real GPU acceptance.
#include "segmented_credit.cuh"
#include "credit_retirement.h"
#include "segmented_credit_lookup.h"
#include "generic_action.cuh"
#include "generic_incoming_action.cuh"
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
static uint32_t blocks(uint64_t count) {
    const uint64_t n=(count+255)/256;
    return uint32_t(n>65535?65535:n);
}
using mgbfs_credit_lookup::valid_page_shape;
__device__ bool failed(uint32_t* error) {
    return cuda::atomic_ref<uint32_t,cuda::thread_scope_device>(*error).load(cuda::memory_order_relaxed)!=0;
}

__global__ void check_init(MgbfsCreditSegment p,uint64_t begin,uint64_t end,uint32_t* error) {
    if(threadIdx.x||blockIdx.x||failed(error)) return;
    if(*p.initialized!=begin || *p.live_keys>begin || end<begin || end>p.history.capacity)
        atomicOr(error,uint32_t(MGBFS_CREDIT_BAD_EPOCH));
}

template<class Counter>
__global__ void initialize_range(MgbfsCreditSegment p,uint64_t begin,uint64_t end,
                                 Counter cap,uint32_t* error) {
    if(failed(error)) return;
    auto* credits=static_cast<Counter*>(p.credits);
    for(uint64_t i=begin+uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<end;
        i+=uint64_t(blockDim.x)*gridDim.x) credits[i]=cap;
}
__global__ void finish_init(MgbfsCreditSegment p,uint64_t begin,uint64_t end,
                            uint64_t cap,uint32_t* error) {
    if(threadIdx.x||blockIdx.x||failed(error)) return;
    // Exclusive maintenance: no other initializer or debit can run.
    if(*p.initialized!=begin || *p.live_keys>begin) {
        atomicOr(error,uint32_t(MGBFS_CREDIT_BAD_EPOCH));return;
    }
    if(cap) *p.live_keys += end-begin;
    *p.initialized=end;
}

template<class Counter>
__device__ void debit(MgbfsCreditSegment p,uint64_t row,uint32_t* error) {
    auto* ptr=static_cast<Counter*>(p.credits);
    cuda::atomic_ref<Counter,cuda::thread_scope_device> credit(ptr[row]);
    auto r=mgbfs_credit_consume(credit,Counter(1));
    if(r==MgbfsCreditResult::Drained) {
        cuda::atomic_ref<uint64_t,cuda::thread_scope_device> live(*p.live_keys);
        auto page=mgbfs_credit_consume(live,uint64_t(1));
        if(page==MgbfsCreditResult::Overdraw||page==MgbfsCreditResult::Invalid)
            atomicOr(error,uint32_t(MGBFS_CREDIT_BAD_LIVE_COUNT));
    } else if(r==MgbfsCreditResult::Overdraw||r==MgbfsCreditResult::Invalid)
        atomicOr(error,uint32_t(MGBFS_CREDIT_OVERDRAW));
}

template<class T>
struct CreditFlatInput {
    uint32_t elements,count;const T* input;const uint64_t* hashes;
    __device__ uint32_t child(uint32_t i)const{return i;}
    __device__ bool valid(uint32_t i,uint32_t* error)const{
        if(i<count)return true;atomicOr(error,uint32_t(MGBFS_CREDIT_BAD_PAGE));return false;
    }
    __device__ int64_t value(uint32_t i,uint32_t e)const{return int64_t(input[uint64_t(e)*count+i]);}
    __device__ uint64_t hash(uint32_t i,uint64_t,uint32_t)const{return hashes[i];}
};

struct DeviceBucket {
    __device__ uint64_t operator()(uint64_t hash,uint64_t capacity) const {
        return mgbfs_shared_table_bucket(hash,capacity);
    }
};
template<class State,class Input>
__global__ void account(Input input,const MgbfsCreditSegment* pages,uint32_t page_count,uint32_t* error) {
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<input.count;
        i+=uint64_t(blockDim.x)*gridDim.x) {
        const uint32_t child=input.child(uint32_t(i));
        if(!input.valid(child,error)) continue; // pad is not an occurrence
        if(failed(error)) return;
        // All inserting/rehashing lanes have drained: the exact immutable
        // lookup is shared with the portable collision regression.
        auto match=mgbfs_credit_lookup::find<State>(input,child,pages,page_count,DeviceBucket{});
        if(match.error) {atomicOr(error,match.error);return;}
        const MgbfsCreditSegment p=pages[match.page];
        if(p.counter_bytes==4) debit<uint32_t>(p,match.row,error);
        else debit<uint64_t>(p,match.row,error);
    }
}

template<class T>
int flat(const T* states,const uint64_t* hashes,uint32_t count,uint32_t elements,
         const MgbfsCreditSegment* pages,uint32_t page_count,uint32_t* error,void* stream) {
    if(!elements||!pages||!page_count||!error||(count&&(!states||!hashes))) return int(cudaErrorInvalidValue);
    if(!count) return int(cudaSuccess);
    CreditFlatInput<T> input{elements,count,states,hashes};
    account<T><<<blocks(count),256,0,static_cast<cudaStream_t>(stream)>>>(input,pages,page_count,error);
    return int(cudaGetLastError());
}

template<class T,bool Packed>
int routes(uint32_t elements,const void* local,const void* remote,
           const GenericRouteRecord* lm,const GenericRouteRecord* rm,const uint32_t* lc,const uint32_t* rc,
           uint32_t rank,uint32_t world,uint32_t shard,uint32_t shards,uint32_t q,
           const MgbfsCreditSegment* pages,uint32_t page_count,uint32_t* error,void* stream) {
    IncomingAllAction<T,Packed,false> input{elements,world*q,q,1,rank,world,shard,shards,
        static_cast<const T*>(local),static_cast<const T*>(remote),lm,rm,lc,rc};
    account<T><<<blocks(uint64_t(world)*q),256,0,static_cast<cudaStream_t>(stream)>>>(input,pages,page_count,error);
    return int(cudaGetLastError());
}
} // namespace

extern "C" int mgbfs_credit_initialize(MgbfsCreditSegment p,uint64_t begin,uint64_t end,
    uint64_t cap,uint32_t* error,void* stream) {
    if(!valid_page_shape(p)||!error||begin>end||end>p.history.capacity||
       (p.counter_bytes==4&&cap>UINT32_MAX)) return int(cudaErrorInvalidValue);
    auto st=static_cast<cudaStream_t>(stream);
    check_init<<<1,1,0,st>>>(p,begin,end,error);
    auto rc=cudaGetLastError();if(rc!=cudaSuccess)return int(rc);
    if(begin!=end) {
        if(p.counter_bytes==4) initialize_range<uint32_t><<<blocks(end-begin),256,0,st>>>(p,begin,end,uint32_t(cap),error);
        else initialize_range<uint64_t><<<blocks(end-begin),256,0,st>>>(p,begin,end,cap,error);
        rc=cudaGetLastError();if(rc!=cudaSuccess)return int(rc);
    }
    finish_init<<<1,1,0,st>>>(p,begin,end,cap,error);
    return int(cudaGetLastError());
}
extern "C" int mgbfs_credit_flat_u8(const uint8_t* input,const uint64_t* hashes,
    uint32_t count,uint32_t elements,const MgbfsCreditSegment* pages,uint32_t page_count,uint32_t* error,void* stream) {
    return flat(input,hashes,count,elements,pages,page_count,error,stream);
}
extern "C" int mgbfs_credit_flat_i64(const int64_t* input,const uint64_t* hashes,
    uint32_t count,uint32_t elements,const MgbfsCreditSegment* pages,uint32_t page_count,uint32_t* error,void* stream) {
    return flat(input,hashes,count,elements,pages,page_count,error,stream);
}
extern "C" int mgbfs_credit_routes(uint32_t bytes,uint32_t elements,const void* local,const void* remote,
    const GenericRouteRecord* lm,const GenericRouteRecord* rm,const uint32_t* lc,const uint32_t* rc,
    uint32_t rank,uint32_t world,uint32_t shard,uint32_t shards,uint32_t q,uint32_t packed,
    const MgbfsCreditSegment* pages,uint32_t page_count,uint32_t* error,void* stream) {
    if(!elements||!world||world>128||rank>=world||!shards||shards>4096||shard>=shards||!q||
       uint64_t(world)*shards*q>=0x7fffffffULL||packed>1||!lm||!rm||!lc||!rc||
       !pages||!page_count||!error||(!packed&&(!local||!remote))||
       (packed&&(bytes!=1||elements>24))) return int(cudaErrorInvalidValue);
    if(bytes==1) {
        if(packed)return routes<uint8_t,true>(elements,local,remote,lm,rm,lc,rc,rank,world,shard,shards,q,pages,page_count,error,stream);
        return routes<uint8_t,false>(elements,local,remote,lm,rm,lc,rc,rank,world,shard,shards,q,pages,page_count,error,stream);
    }
    if(bytes==8&&!packed)return routes<int64_t,false>(elements,local,remote,lm,rm,lc,rc,rank,world,shard,shards,q,pages,page_count,error,stream);
    return int(cudaErrorInvalidValue);
}

#include "segmented_future.cuh"
#include "future_packed_membership.h"
#include <cuda/atomic>
#include <cuda_runtime.h>
static_assert(sizeof(MgbfsFutureCover)==56, "future cover ABI");
static_assert(sizeof(MgbfsFutureCoverV3)==56 && sizeof(MgbfsFutureBranch)==16, "future v3 ABI");
static_assert(sizeof(MgbfsFuturePage)==80, "future page ABI");

namespace {
static uint32_t blocks(uint64_t n){uint64_t b=(n+255)/256;return uint32_t(b>65535?65535:b);}
__device__ bool failed(uint32_t* e){
    return cuda::atomic_ref<uint32_t,cuda::thread_scope_device>(*e).load(cuda::memory_order_relaxed)!=0;
}
__device__ bool valid(const MgbfsFuturePage& p){
    return p.history.states&&p.history.banks==1&&p.history.capacity&&
           p.history.capacity<=(uint64_t(1)<<32)&&p.initialized_rows<=p.history.capacity&&
           p.cursor&&p.proposed_cursor&&p.scan_suffix;
}
template<class State> struct PageGetter {
    const State* states;uint64_t stride,row;
    __device__ int64_t operator()(uint32_t e) const{return int64_t(states[uint64_t(e)*stride+row]);}
};
template<class State>
__device__ MgbfsFutureMembership member(const MgbfsFuturePage& p,const MgbfsFutureCover& c,uint64_t physical_bound,uint64_t row){
    return mgbfs_future_membership_projected(c,physical_bound,PageGetter<State>{
        static_cast<const State*>(p.history.states),p.history.capacity,row});
}

template<class State>
__device__ MgbfsFutureMembership member(const MgbfsFuturePage& p,const MgbfsFutureCoverV3& c,uint64_t,uint64_t row){
    return mgbfs_future_membership_v3(c,PageGetter<State>{
        static_cast<const State*>(p.history.states),p.history.capacity,row});
}
struct PackedHomogeneousState{};
template<>
__device__ MgbfsFutureMembership member<PackedHomogeneousState>(const MgbfsFuturePage& p,
    const MgbfsFutureCoverV3& c,uint64_t,uint64_t row){
    return mgbfs_future_packed_member(c,static_cast<const uint8_t*>(p.history.states),p.history.capacity,row);
}
struct IdealPackedCover{
    MgbfsFutureCoverV3 cover;
    MgbfsAffinePackedProgramV1 program;
    const uint32_t* status;
};
template<class State>
__device__ MgbfsFutureMembership member(const MgbfsFuturePage& p,const IdealPackedCover& c,uint64_t,uint64_t row){
    return mgbfs_future_packed_ideal_member(c.cover,c.program,c.status,
        static_cast<const uint8_t*>(p.history.states),p.history.capacity,row);
}
template<class State,class Cover>
__global__ void witness(Cover cover,uint64_t physical_bound,const MgbfsFuturePage* pages,uint32_t count,uint32_t* error){
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=uint64_t(blockDim.x)*gridDim.x){
        if(failed(error))return;
        auto p=pages[i];
        if(!valid(p)){atomicOr(error,uint32_t(MGBFS_FUTURE_BAD_PAGE));return;}
        const uint64_t old=*p.cursor;
        if(old>p.initialized_rows){atomicOr(error,uint32_t(MGBFS_FUTURE_BAD_CURSOR));return;}
        *p.scan_suffix=0;*p.proposed_cursor=old;
        if(old==p.initialized_rows)continue;
        auto r=member<State>(p,cover,physical_bound,old);
        if(r==MgbfsFutureMembership::Invalid){atomicOr(error,uint32_t(MGBFS_FUTURE_BAD_COVER));return;}
        if(r==MgbfsFutureMembership::Excluded){
            // The witness row itself is now proved impossible.
            *p.proposed_cursor=p.initialized_rows;*p.scan_suffix=1;
        }
    }
}

template<class State,class Cover>
__global__ void suffix(Cover cover,uint64_t physical_bound,const MgbfsFuturePage* pages,uint32_t count,uint32_t* error){
    // Only pages whose earlier witness failed need a parallel suffix.
    for(uint64_t i=blockIdx.x;i<count;i+=gridDim.x){
        if(failed(error))return;
        const auto p=pages[i];
        if(!*p.scan_suffix)continue;
        cuda::atomic_ref<uint64_t,cuda::thread_scope_device> proposed(*p.proposed_cursor);
        for(uint64_t row=*p.cursor+1+threadIdx.x;row<p.initialized_rows;row+=blockDim.x){
            uint64_t bound=proposed.load(cuda::memory_order_relaxed);
            if(row>=bound)break;
            auto r=member<State>(p,cover,physical_bound,row);
            if(r==MgbfsFutureMembership::Invalid){atomicOr(error,uint32_t(MGBFS_FUTURE_BAD_COVER));return;}
            if(r==MgbfsFutureMembership::Member)
                while(row<bound&&!proposed.compare_exchange_weak(bound,row,cuda::memory_order_acq_rel,cuda::memory_order_relaxed)){}
        }
    }
}
__global__ void finish(const MgbfsFuturePage* pages,uint32_t count,uint32_t* error){
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=uint64_t(blockDim.x)*gridDim.x){
        if(failed(error))return;
        auto p=pages[i];
        uint64_t next=*p.proposed_cursor;
        if(next<*p.cursor||next>p.initialized_rows){atomicOr(error,uint32_t(MGBFS_FUTURE_BAD_CURSOR));return;}
        *p.cursor=next;
    }
}
template<class State,class Cover>
int scan(Cover cover,uint64_t physical_bound,const MgbfsFuturePage* pages,uint32_t count,uint32_t* error,void* stream){
    auto st=static_cast<cudaStream_t>(stream);
    witness<State,Cover><<<blocks(count),256,0,st>>>(cover,physical_bound,pages,count,error);
    auto rc=cudaGetLastError();if(rc!=cudaSuccess)return int(rc);
    suffix<State,Cover><<<count>65535?65535:count,256,0,st>>>(cover,physical_bound,pages,count,error);
    rc=cudaGetLastError();if(rc!=cudaSuccess)return int(rc);
    finish<<<blocks(count),256,0,st>>>(pages,count,error);
    return int(cudaGetLastError());
}
}
extern "C" int mgbfs_future_scan_pages_v2(uint32_t bytes,MgbfsFutureCover cover,
    uint64_t physical_bound,const MgbfsFuturePage* pages,uint32_t count,uint32_t* error,void* stream){
    if(!mgbfs_future_physical_shape(cover,physical_bound)||!error||(count&&!pages)||(bytes!=1&&bytes!=8))
        return int(cudaErrorInvalidValue);
    if(!count)return int(cudaSuccess);
    return bytes==1?scan<uint8_t>(cover,physical_bound,pages,count,error,stream):
                    scan<int64_t>(cover,physical_bound,pages,count,error,stream);
}
extern "C" int mgbfs_future_scan_pages(uint32_t bytes,MgbfsFutureCover cover,
    const MgbfsFuturePage* pages,uint32_t count,uint32_t* error,void* stream){
    return mgbfs_future_scan_pages_v2(bytes,cover,cover.modulus,pages,count,error,stream);
}

extern "C" int mgbfs_future_scan_pages_v3(uint32_t bytes,MgbfsFutureCoverV3 cover,
    const MgbfsFuturePage* pages,uint32_t count,uint32_t* error,void* stream){
    if(!mgbfs_future_shape_v3(cover)||!error||(count&&!pages)||(bytes!=1&&bytes!=8))
        return int(cudaErrorInvalidValue);
    if(!count)return int(cudaSuccess);
    return bytes==1?scan<uint8_t>(cover,0,pages,count,error,stream):
                    scan<int64_t>(cover,0,pages,count,error,stream);
}

extern "C" int mgbfs_future_scan_packed_homogeneous_v1(uint32_t bytes,MgbfsFutureCoverV3 cover,
    const MgbfsFuturePage* pages,uint32_t count,uint32_t* error,void* stream){
    if(!mgbfs_future_packed_shape(cover)||!error||(count&&!pages)||bytes!=1)
        return int(cudaErrorInvalidValue);
    if(!count)return int(cudaSuccess);
    return scan<PackedHomogeneousState>(cover,0,pages,count,error,stream);
}


extern "C" int mgbfs_future_scan_packed_ideal_v1(uint32_t bytes,MgbfsFutureCoverV3 cover,
    MgbfsAffinePackedProgramV1 program,const uint32_t* program_status,
    const MgbfsFuturePage* pages,uint32_t count,uint32_t* error,void* stream){
    if(!mgbfs_future_packed_ideal_shape(cover,program)||!program_status||!error||
       (count&&!pages)||bytes!=1)return int(cudaErrorInvalidValue);
    if(!count)return int(cudaSuccess);
    return scan<PackedHomogeneousState>(IdealPackedCover{cover,program,program_status},0,pages,count,error,stream);
}

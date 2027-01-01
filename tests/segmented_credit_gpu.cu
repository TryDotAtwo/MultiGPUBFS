// Requires MGBFS_EXPERIMENTAL_CREDIT_HISTORY=ON and a real CUDA device.
#include "segmented_credit.cuh"
#include "segmented_future.cuh"
#include "generic_route.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#define CUDA_OK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));std::exit(1);}}while(0)
static void require(bool x,const char* n){if(!x){std::fprintf(stderr,"FAIL %s\n",n);std::exit(1);}}
template<class T> static T* device(size_t n){
    T* p=nullptr;CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));return p;
}
template<class T> static void write(T* p,const std::vector<T>& v){CUDA_OK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
template<class T> static T read(const T* p){T v{};CUDA_OK(cudaMemcpy(&v,p,sizeof(T),cudaMemcpyDeviceToHost));return v;}
struct Page {
    MgbfsCreditSegment desc{};
    uint64_t* accepted=nullptr;
    uint64_t* future=nullptr;
};
static Page make_page(uint32_t counter_bytes){
    Page p;
    p.desc.history.capacity=1;p.desc.history.banks=1;p.desc.history.slots_count=8;
    p.desc.history.slots=device<uint64_t>(8);
    p.desc.history.states=device<uint8_t>(2);
    p.desc.credits=counter_bytes==4?static_cast<void*>(device<uint32_t>(1)):static_cast<void*>(device<uint64_t>(1));
    p.desc.initialized=device<uint64_t>(1);p.desc.live_keys=device<uint64_t>(1);
    p.desc.counter_bytes=counter_bytes;p.accepted=device<uint64_t>(1);p.future=device<uint64_t>(1);
    CUDA_OK(cudaMemset(p.desc.history.slots,255,8*8));
    CUDA_OK(cudaMemset(p.desc.initialized,0,8));CUDA_OK(cudaMemset(p.desc.live_keys,0,8));
    CUDA_OK(cudaMemset(p.accepted,0,8));
    return p;
}
static void destroy(Page& p){
    CUDA_OK(cudaFree(p.desc.history.slots));CUDA_OK(cudaFree(p.desc.history.states));
    CUDA_OK(cudaFree(p.desc.credits));CUDA_OK(cudaFree(p.desc.initialized));CUDA_OK(cudaFree(p.desc.live_keys));
    CUDA_OK(cudaFree(p.accepted));CUDA_OK(cudaFree(p.future));
}
static void materialize(Page& p,uint8_t a,uint8_t b,uint64_t hash,uint32_t* error){
    auto* input=device<uint8_t>(2);auto* h=device<uint64_t>(1);
    write(input,std::vector<uint8_t>{a,b});write(h,std::vector<uint64_t>{hash});
    CUDA_OK((cudaError_t)mgbfs_segmented_accept_u8(input,h,1,2,nullptr,0,p.desc.history,0,p.accepted,p.future,error,nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    require(read(error)==0&&read(p.accepted)==1,"materialization");
    CUDA_OK((cudaError_t)mgbfs_credit_initialize(p.desc,0,1,2,error,nullptr));
    CUDA_OK(cudaDeviceSynchronize());require(read(error)==0,"initialize");
    require(read(p.desc.initialized)==1&&read(p.desc.live_keys)==1,"page live count");
    CUDA_OK(cudaFree(input));CUDA_OK(cudaFree(h));
}
static uint64_t credit(Page& p){
    return p.desc.counter_bytes==4?read(static_cast<uint32_t*>(p.desc.credits)):read(static_cast<uint64_t*>(p.desc.credits));
}
static void run(uint32_t bytes,bool route_mode){
    auto* error=device<uint32_t>(1);CUDA_OK(cudaMemset(error,0,4));
    Page a=make_page(bytes),b=make_page(bytes);
    constexpr uint64_t hash=0x1234567812345678ULL;
    materialize(a,1,11,hash,error);
    materialize(b,2,22,hash,error);
    auto* pages=device<MgbfsCreditSegment>(2);
    write(pages,std::vector<MgbfsCreditSegment>{a.desc,b.desc});
    // Both pages collide exactly; the original occurrence batch contains
    // each accepted destination twice, unlike the deduplicated history.
    auto* input=device<uint8_t>(8);auto* hashes=device<uint64_t>(4);
    write(input,std::vector<uint8_t>{1,2,1,2,11,22,11,22});
    write(hashes,std::vector<uint64_t>(4,hash));
    if(route_mode){
        auto* records=device<GenericRouteRecord>(4);auto* counts=device<uint32_t>(1);
        std::vector<GenericRouteRecord> meta(4);
        for(auto& m:meta)m.hash=hash;
        write(records,meta);write(counts,std::vector<uint32_t>{4});
        CUDA_OK((cudaError_t)mgbfs_credit_routes(1,2,input,input,records,records,counts,counts,
            0,1,0,1,4,0,pages,2,error,nullptr));
        CUDA_OK(cudaDeviceSynchronize());CUDA_OK(cudaFree(records));CUDA_OK(cudaFree(counts));
    }else{
        CUDA_OK((cudaError_t)mgbfs_credit_flat_u8(input,hashes,4,2,pages,2,error,nullptr));
        CUDA_OK(cudaDeviceSynchronize());
    }
    require(read(error)==0&&credit(a)==0&&credit(b)==0,"exact occurrence debit");
    require(read(a.desc.live_keys)==0&&read(b.desc.live_keys)==0,"zero live pages");
    // A replay is terminal and must not wrap credits.
    CUDA_OK((cudaError_t)mgbfs_credit_flat_u8(input,hashes,4,2,pages,2,error,nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    require((read(error)&MGBFS_CREDIT_OVERDRAW)&&credit(a)==0&&credit(b)==0,"overdraw detection");
    // Isolated negative control on a drained fixture: repeated init.
    CUDA_OK(cudaMemset(error,0,4));
    CUDA_OK((cudaError_t)mgbfs_credit_initialize(a.desc,0,1,2,error,nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    require((read(error)&MGBFS_CREDIT_BAD_EPOCH)&&credit(a)==0,"reinit detected");
    CUDA_OK(cudaFree(input));CUDA_OK(cudaFree(hashes));CUDA_OK(cudaFree(pages));CUDA_OK(cudaFree(error));
    destroy(a);destroy(b);
}

static void future_cursor(){
    auto* error=device<uint32_t>(1);CUDA_OK(cudaMemset(error,0,4));
    auto* states=device<uint8_t>(6);
    // rows (1,0), (1,1), (0,1)
    write(states,std::vector<uint8_t>{1,1,0,0,1,1});
    MgbfsFuturePage p{};
    p.history.states=states;p.history.capacity=3;p.history.banks=1;
    p.initialized_rows=3;p.cursor=device<uint64_t>(1);
    p.proposed_cursor=device<uint64_t>(1);p.scan_suffix=device<uint32_t>(1);
    CUDA_OK(cudaMemset(p.cursor,0,8));
    auto* pages=device<MgbfsFuturePage>(1);write(pages,std::vector<MgbfsFuturePage>{p});
    auto* images=device<MgbfsFutureImage>(1);
    auto* constraints=device<MgbfsFutureConstraint>(2);
    auto* terms=device<MgbfsFutureTerm>(2);
    write(images,std::vector<MgbfsFutureImage>{{0,1}});
    write(constraints,std::vector<MgbfsFutureConstraint>{{2,0,1},{2,1,1}});
    write(terms,std::vector<MgbfsFutureTerm>{{0,0,1},{1,0,1}});
    MgbfsFutureCover cover{2,2,1,1,2,2,images,constraints,terms};
    CUDA_OK((cudaError_t)mgbfs_future_scan_pages(1,cover,pages,1,error,nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    require(read(error)==0&&read(p.cursor)==2,"future cursor first member");
    // Same cover retains the actual live witness.
    CUDA_OK((cudaError_t)mgbfs_future_scan_pages(1,cover,pages,1,error,nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    require(read(error)==0&&read(p.cursor)==2,"future cursor witness");
    // Stricter target image x0=x1=0 excludes the last remaining row.
    write(images,std::vector<MgbfsFutureImage>{{0,2}});
    CUDA_OK((cudaError_t)mgbfs_future_scan_pages(1,cover,pages,1,error,nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    require(read(error)==0&&read(p.cursor)==3,"future cursor certified dead");
    // Reset the independent fixture. In the common quotient ring mod 2,
    // the physically valid row (2,5) is a member, not an out-of-range key.
    CUDA_OK(cudaMemset(p.cursor,0,8));
    write(states,std::vector<uint8_t>{1,2,4,0,5,3});
    write(images,std::vector<MgbfsFutureImage>{{0,1}});
    CUDA_OK((cudaError_t)mgbfs_future_scan_pages_v2(1,cover,6,pages,1,error,nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    require(read(error)==0&&read(p.cursor)==1,"projected future cursor");
    CUDA_OK(cudaMemset(p.cursor,0,8));
    write(states,std::vector<uint8_t>{3,2,4,0,5,3});
    auto* branches=device<MgbfsFutureBranch>(2);
    write(branches,std::vector<MgbfsFutureBranch>{{2,0,0},{6,0,1}});
    MgbfsFutureCoverV3 lifted{12,2,1,2,2,2,branches,constraints,terms};
    CUDA_OK((cudaError_t)mgbfs_future_scan_pages_v3(1,lifted,pages,1,error,nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    require(read(error)==0&&read(p.cursor)==1,"label-separated future cursor");
    CUDA_OK(cudaFree(branches));
    CUDA_OK(cudaFree(terms));CUDA_OK(cudaFree(constraints));CUDA_OK(cudaFree(images));
    CUDA_OK(cudaFree(pages));CUDA_OK(cudaFree(p.scan_suffix));CUDA_OK(cudaFree(p.proposed_cursor));
    CUDA_OK(cudaFree(p.cursor));CUDA_OK(cudaFree(states));CUDA_OK(cudaFree(error));
}
int main(){
    int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess||!n)return 77;
    run(4,false);run(8,true);future_cursor();
    std::puts("segmented credit drained collision/replay checks passed");
    return 0;
}

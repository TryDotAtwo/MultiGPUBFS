#pragma once
#include "rolling_grade_push.hpp"
#include "graded_layer_cost.hpp"
#include "topspin_frontier.h"
#include <array>
#include <stdexcept>

namespace mgbfs::rolling_grade_advance {
using namespace mgbfs::rolling_grade;
using namespace mgbfs::graded_plane_push;
namespace gc=mgbfs::graded_layer_cost;
using mgbfs::graded_compact_snapshot::check;
inline bool optional(cudaError_t status){
    if(status==cudaErrorMemoryAllocation){cudaGetLastError();return false;}
    check(status,"rolling push allocation");return true;
}
inline bool atomic_peers(int from,int to){
    int atomic=0;auto status=cudaDeviceGetP2PAttribute(&atomic,cudaDevP2PAttrNativeAtomicSupported,from,to);
    if(status!=cudaSuccess)cudaGetLastError();
    return status==cudaSuccess&&atomic;
}
template<class Rank,size_t Max,class Local,class Distributed>
bool initialize(std::array<Rank,Max>& ranks,unsigned world,const void* forward,uint64_t forward_bytes,
    Local local,Distributed distributed,const uint64_t* requested_core,const uint64_t* requested_aux,
    const uint64_t* headroom,uint64_t* actual_core,uint64_t* actual_aux,
    uint64_t* allocated,MgbfsTopspinResultV1* result){
    unsigned active=0;for(unsigned i=0;i<world;++i)active+=ranks[i].words!=0;
    const uint64_t meta_bytes=active>1?uint64_t(world)*sizeof(Meta):0;
    bool ready=true;
    for(unsigned i=0;i<world&&ready;++i)if(ranks[i].words)
        for(unsigned j=0;j<world;++j)if(i!=j&&ranks[j].words&&!atomic_peers(ranks[i].device,ranks[j].device)){ready=false;break;}
    for(unsigned i=0;i<world&&ready;++i){
        auto& r=ranks[i];if(!r.words)continue;
        check(cudaSetDevice(r.device),"rolling push device");
        size_t free=0,total=0;check(cudaMemGetInfo(&free,&total),"rolling push live memory");
        const uint64_t usable=free>headroom[i]?free-headroom[i]:0;
        if(requested_core[i]!=meta_bytes+forward_bytes||requested_core[i]>usable){ready=false;break;}
        if(meta_bytes)ready=optional(cudaMalloc(&r.push_meta,meta_bytes));
        if(ready&&forward_bytes){
            ready=optional(cudaMalloc(&r.push_forward,forward_bytes));
            if(ready)check(cudaMemcpy(r.push_forward,forward,forward_bytes,cudaMemcpyHostToDevice),"rolling forward rows");
        }
        if(ready){
            auto status=active>1?cudaOccupancyMaxPotentialBlockSize(&r.push_blocks,&r.push_threads,distributed,0,0):
                cudaOccupancyMaxPotentialBlockSize(&r.push_blocks,&r.push_threads,local,0,0);
            ready=status==cudaSuccess&&r.push_blocks>0&&r.push_threads>0;
            if(status!=cudaSuccess)cudaGetLastError();
        }
    }
    if(!ready){
        for(auto& r:ranks)if(r.words&&(r.push_meta||r.push_forward)){
            check(cudaSetDevice(r.device),"rolling release device");
            if(r.push_meta){check(cudaFree(r.push_meta),"rolling release metadata");r.push_meta=nullptr;}
            if(r.push_forward){check(cudaFree(r.push_forward),"rolling release rows");r.push_forward=nullptr;}
        }
        return false;
    }
    for(unsigned i=0;i<world;++i)if(ranks[i].words){
        auto& r=ranks[i];
        actual_core[i]=meta_bytes+forward_bytes;
        check(cudaSetDevice(r.device),"rolling snapshot device");
        if(requested_aux[i]){
            size_t free=0,total=0;check(cudaMemGetInfo(&free,&total),"rolling snapshot live memory");
            const uint64_t usable=free>headroom[i]?free-headroom[i]:0,full=r.words*sizeof(uint32_t);
            const uint64_t bytes=std::min({full,requested_aux[i],usable})/4*4;
            bool admitted=bytes!=0;
            if(admitted&&bytes<full){
                if(bytes<sizeof(uint32_t)+2*sizeof(uint64_t))admitted=false;
                else{
                    cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,r.device),"rolling snapshot properties");
                    admitted=r.age_launch.initialize(prop);
                }
            }
            if(admitted&&optional(cudaMalloc(&r.push_previous,bytes)))actual_aux[i]=bytes;
        }
        allocated[i]+=actual_core[i]+actual_aux[i];result->frontier_peak_bytes+=actual_core[i]+actual_aux[i];
        if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
    }
    return true;
}
struct Outcome {uint64_t next=0;uint32_t mode=0;};
// Requires a complete committed owner history. Runs only on the
// unbounded arm. All pull owners are excluded from concurrent writes.
template<class Rank,size_t Max,class Push,class Pull>
Outcome advance(std::array<Rank,Max>& ranks,unsigned world,const uint64_t* ends,
    uint64_t C,Radix radix,unsigned period,unsigned history,unsigned grade,unsigned slot,
    unsigned target_grade,unsigned target_slot,uint64_t index,uint64_t current,uint64_t labels,
    const uint64_t* layers,uint64_t* owner_rows,const uint64_t* aux,bool core_ready,
    gc::Row& cost,const uint64_t* cost_rows,uint32_t sample_cap,Push push,Pull pull,bool bidirectional=false){
    auto receipt=[&](uint64_t i,unsigned r,unsigned f)->uint64_t&{return owner_rows[(i*world+r)*4+f];};
    const uint64_t ages=std::min<uint64_t>(history,index/period);
    uint64_t old=0;for(uint64_t j=1;j<=ages;++j)old+=layers[index-j*period];
    if(old>C)throw std::runtime_error("rolling old target count exceeds class");
    std::array<uint64_t,Max> blocked{},reused{},src{},neutral{},next{};
    std::array<unsigned,Max> mode{};
    std::array<mgbfs::rolling_grade_push::Plan,Max> plans{};
    const mgbfs::rolling_grade_push::AgeCodec codec{radix,radix.slots};
    unsigned active=0;uint64_t old_check=0,src_check=0,relevant=0;
    const bool eligible=core_ready&&labels&&C>old;
    const bool useful=eligible&&current<=(C-old-1)/labels;
    unsigned available_owners=0;for(const auto& r:ranks)available_owners+=r.words!=0;
    const bool consider_empirical=eligible&&bidirectional&&available_owners==1&&cost_rows;
    auto owned=[&](const Rank& r){return std::min(C,(r.begin+r.words)*radix.slots)-r.begin*radix.slots;};
    for(unsigned i=0;i<world;++i){
        auto& r=ranks[i];if(!r.words)continue;++active;
        for(uint64_t j=1;j<=ages;++j)blocked[i]+=receipt(index-j*period,i,3);
        reused[i]=ages==history?receipt(index-uint64_t(history)*period,i,3):0;
        src[i]=receipt(index-1,i,3);const uint64_t size=owned(r);
        if(blocked[i]>size||src[i]>size)throw std::runtime_error("rolling owner count");
        old_check+=blocked[i];src_check+=src[i];neutral[i]=size-blocked[i];mode[i]=1;
        if(!useful&&!consider_empirical)continue;
        if(!reused[i])mode[i]=2;
        else if(aux[i]==r.words*sizeof(uint32_t))mode[i]=3;
        else if(useful&&aux[i]&&plans[i].admit(size,reused[i],r.words,aux[i],r.age_launch))mode[i]=4;
        if(mode[i]>1)relevant+=neutral[i];
    }
    if(old_check!=old||src_check!=current)throw std::runtime_error("rolling owner receipt mismatch");
    bool use_push=useful&&relevant&&current<=(relevant-1)/labels;
    bool empirical_push=false;
    if((use_push||consider_empirical)&&active==1&&cost_rows){
        for(unsigned i=0;i<world;++i)if(ranks[i].words){
            if(mode[i]==2||mode[i]==3){
                const auto decision=gc::prefer_rolling_pull(cost,cost_rows,layers,index,old,reused[i],current,C,labels,
                    period,history,sample_cap,mode[i],bidirectional,use_push);
                if(decision==1)use_push=false;
                if(decision==2)use_push=empirical_push=true;
            }
            break;
        }
    }
    if(use_push){
        for(unsigned i=0;i<world;++i)if(mode[i]==4){
            auto& r=ranks[i];check(cudaSetDevice(r.device),"rolling prepare device");
            try{
                plans[i].prepare(r.push_previous,aux[i],r.plane(target_grade),r.words,r.count,r.age_launch,target_slot,codec);
                const bool chunk=plans[i].chunk.geometry.chunks!=0;
                if(chunk)mode[i]=5;
                cost.mask(gc::PREP_MASK_LO,i);if(chunk)cost.mask(gc::CHUNK_MASK_LO,i);
                cost.inc(gc::PREPARE_WORDS,gc::mul(r.words,chunk?1:2));
                cost.inc(gc::SNAPSHOT_BYTES,chunk?plans[i].chunk.geometry.bytes():plans[i].geometry.bytes());
            }catch(const std::bad_alloc&){
                check(cudaDeviceSynchronize(),"rolling snapshot preparation sync");
                cost.inc(gc::PREP_FAILED,1);mode[i]=1;relevant-=neutral[i];
            }
        }
        use_push=empirical_push||(relevant&&current<=(relevant-1)/labels);
    }
    if(!use_push)for(unsigned i=0;i<world;++i)if(ranks[i].words)mode[i]=1;
    bool use_pull=false;for(unsigned i=0;i<world;++i)use_pull|=mode[i]==1;
    if(use_push){
        std::array<Meta,Max> metadata{};
        for(unsigned i=0;i<world;++i){
            auto& r=ranks[i];metadata[i].end=ends[i];if(mode[i]<2)continue;
            check(cudaSetDevice(r.device),"rolling snapshot copy device");
            if(mode[i]==3){
                check(cudaMemcpy(r.push_previous,r.plane(target_grade),r.words*4,cudaMemcpyDeviceToDevice),"rolling full snapshot");
                cost.inc(gc::COPY_WORDS,r.words);
            }
            metadata[i]={r.plane(target_grade),nullptr,r.count,ends[i]};
            // Compressed prepare already finished; clear its reused
            // error counter before it becomes a discovery counter.
            check(cudaMemset(r.count,0,sizeof(Counter)),"rolling discovery count");
        }
        for(unsigned i=0;i<world;++i)if(ranks[i].words){
            auto& r=ranks[i];check(cudaSetDevice(r.device),"rolling metadata device");
            if(r.push_meta&&src[i])check(cudaMemcpy(r.push_meta,metadata.data(),world*sizeof(Meta),cudaMemcpyHostToDevice),"rolling owner metadata");
            check(cudaDeviceSynchronize(),"rolling prepare sync");
        }
        cost.phase(gc::PREPARE);
        for(unsigned i=0;i<world;++i)if(ranks[i].words&&src[i]){
            auto& r=ranks[i];check(cudaSetDevice(r.device),"rolling generation device");
            cost.inc(gc::SOURCE_WORDS,r.words);
            View view{r.plane(target_grade),nullptr,r.count,r.begin,r.push_meta,world};
            push(i,active>1,grade,slot,mgbfs::rolling_grade_push::View{view,radix,target_slot});
        }
        for(unsigned i=0;i<world;++i)if(ranks[i].words){check(cudaSetDevice(ranks[i].device),"rolling generation device");check(cudaDeviceSynchronize(),"rolling generation sync");}
        cost.phase(gc::PUSH);cost.inc(gc::PUSH_EDGES,gc::mul(current,labels));
        for(unsigned i=0;i<world;++i)if(mode[i]>1){
            auto& r=ranks[i];check(cudaSetDevice(r.device),"rolling retirement device");Counter got=0;
            check(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost),"rolling discovery count");next[i]=got;
            if(mode[i]>=4)plans[i].clear(r.push_previous,r.plane(target_grade),r.words,r.count,r.age_launch,target_slot,codec);
            else if(mode[i]==3){
                check(cudaMemset(r.count,0,sizeof(Counter)),"rolling retirement errors");
                mgbfs::rolling_grade_push::clear_full<<<r.collect_blocks,r.collect_threads>>>(radix,target_slot,owned(r),r.words,r.push_previous,r.plane(target_grade),r.count);
                check(cudaGetLastError(),"rolling full clear");
                Counter errors=0;check(cudaMemcpy(&errors,r.count,sizeof(errors),cudaMemcpyDeviceToHost),"rolling retirement errors");
                if(errors)throw std::runtime_error("rolling full snapshot mismatch");
            }
            if(mode[i]>=3)cost.inc(gc::CLEAR_OLD,reused[i]);
        }
        cost.phase(gc::CLEAR);
    }else cost.phase(gc::PREPARE);
    if(use_pull){
        for(unsigned i=0;i<world;++i)if(mode[i]==1){
            // Includes an owner whose completed snapshot was discarded.
            auto& r=ranks[i];check(cudaSetDevice(r.device),"rolling pull device");
            check(cudaMemset(r.count,0,sizeof(Counter)),"rolling pull count");
            pull(i,0,r.words);
        }
        for(unsigned i=0;i<world;++i)if(mode[i]==1){check(cudaSetDevice(ranks[i].device),"rolling pull device");check(cudaDeviceSynchronize(),"rolling pull sync");}
        cost.phase(gc::PULL);
    }
    Outcome out{0,uint32_t((use_pull?1:0)|(use_push?2:0))};
    for(unsigned i=0;i<world;++i){
        auto& r=ranks[i];
        if(mode[i]==1){
            check(cudaSetDevice(r.device),"rolling pull count device");Counter got=0;
            check(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost),"rolling pull count");next[i]=got;
            cost.inc(gc::PULL_WORDS,r.words);cost.inc(gc::PULL_NEUTRAL,neutral[i]);
        }
        if(next[i]>neutral[i])throw std::runtime_error("rolling next exceeds neutral capacity");
        if(mode[i]>=4)out.mode|=4;if(mode[i]==5)out.mode|=8;
        out.next+=next[i];receipt(index,i,0)=mode[i];receipt(index,i,1)=blocked[i];
        receipt(index,i,2)=src[i];receipt(index,i,3)=next[i];
    }
    cost.phase(gc::COUNT);
    if(cost.out){
        cost.v[gc::OLD]=old;cost.v[gc::CURRENT]=current;cost.v[gc::FOLLOWING]=out.next;cost.v[gc::MODE]=out.mode;
        if(active==1&&use_push)for(unsigned r=0;r<world;++r)if(ranks[r].words){cost.v[gc::KIND]=mode[r];break;}
        cost.finish();
    }
    return out;
}
}

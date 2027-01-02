#define MGBFS_TOPSPIN_BUILD
#include "graded_affine_pull.h"
#include "graded_affine_index.hpp"
#include "low_bit_deadline.hpp"
#include "graded_plane_push.hpp"
#include "graded_compact_snapshot.hpp"
#include "graded_layer_cost.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace mgbfs::graded_affine;
constexpr uint32_t warp=32, max_ranks=128;
using Clock=std::chrono::steady_clock;
using Counter=unsigned long long;
void check(cudaError_t status,const char* what){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(status));
}
#define CHECK(x) check(x,#x)
struct View {
    const uint32_t* words[max_ranks]{};
    uint64_t ends[max_ranks]{};
    uint32_t world=0;
    __device__ bool contains(uint64_t index)const {
        uint64_t word=index/warp;
        uint32_t lo=0,hi=world;
        while(lo<hi){uint32_t m=(lo+hi)/2;if(word<ends[m])hi=m;else lo=m+1;}
        const uint64_t begin=lo?ends[lo-1]:0;
        return (words[lo][word-begin]>>(index%warp))&1u;
    }
};
// One full warp owns one word of the destination grade plane. The
// predecessor plane is distinct and immutable across all devices.
__global__ void step(Chart chart,unsigned target_color,uint64_t begin,uint64_t word_count,
    const uint32_t* rows,unsigned labels,View source,uint32_t* target,Counter* count){
    const unsigned lane=threadIdx.x%warp;
    uint64_t word=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x/warp;
    for(;word<word_count;word+=stride){
        const uint64_t index=(begin+word)*warp+lane;
        const uint32_t previous=target[word];
        bool next=false;
        if(index<chart.class_size&&!(previous&(1u<<lane))){
            uint32_t z[max_digits];
            decode(chart,target_color,index,z);
            for(unsigned j=0;j<labels;++j){
                if(source.contains(predecessor_rank(chart,z,rows+size_t(j)*chart.n*(chart.n+1)))){next=true;break;}
            }
        }
        const uint32_t next_word=__ballot_sync(0xffffffffu,next);
        if(!lane){target[word]=next_word;if(next_word)atomicAdd(count,Counter(__popc(next_word)));}
    }
}
__global__ void collect(Chart chart,unsigned color,uint64_t begin,uint64_t word_count,
    const uint32_t* plane,uint64_t* out,Counter* count,uint32_t capacity){
    uint64_t word=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;word<word_count;word+=stride){
        uint32_t bits=plane[word];
        while(bits){
            unsigned lane=__ffs(bits)-1;bits&=bits-1;
            const uint64_t index=(begin+word)*warp+lane;
            if(index>=chart.class_size)continue;
            const Counter slot=atomicAdd(count,Counter(1));
            if(slot<capacity){uint32_t z[max_digits];decode(chart,color,index,z);out[slot]=raw_ordinal(chart,z);}
        }
    }
}
template<bool Distributed>
__global__ void push_plane(Chart chart,unsigned color,uint64_t begin,uint64_t words,
    const uint32_t* current,const uint32_t* rows,unsigned labels,mgbfs::graded_plane_push::View target){
    uint64_t w=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;w<words;w+=stride){
        uint32_t bits=current[w];
        while(bits){
            unsigned lane=__ffs(bits)-1;bits&=bits-1;
            const uint64_t id=(begin+w)*warp+lane;if(id>=chart.class_size)continue;
            uint32_t z[max_digits];decode(chart,color,id,z);
            for(unsigned j=0;j<labels;++j)
                mgbfs::graded_plane_push::discover<Distributed>(
                    target,predecessor_rank(chart,z,rows+size_t(j)*chart.n*(chart.n+1)));
        }
    }
}
struct Rank {
    int device=-1;
    uint64_t begin=0,words=0;
    uint32_t* arena=nullptr;
    uint32_t* plane(unsigned grade)const{return arena+uint64_t(grade)*words;}
    uint32_t* rows=nullptr;
    Counter* count=nullptr;
    uint64_t* sample=nullptr;
    unsigned blocks=0,threads=0,collect_blocks=0,collect_threads=0;
    uint32_t* push_previous=nullptr;
    uint32_t* push_forward=nullptr;
    mgbfs::graded_plane_push::Meta* push_meta=nullptr;
    int push_blocks=0,push_threads=0;
    mgbfs::graded_compact_snapshot::Launches compact_launch;
    std::vector<int> enabled;
    mgbfs::low_bit_deadline::Meter meter,sample_meter;
    ~Rank(){
        if(device<0||!words)return;
        cudaSetDevice(device);cudaDeviceSynchronize();
        if(arena)cudaFree(arena);
        if(rows)cudaFree(rows);
        if(count)cudaFree(count);
        if(sample)cudaFree(sample);
        if(push_previous)cudaFree(push_previous);if(push_forward)cudaFree(push_forward);if(push_meta)cudaFree(push_meta);
        for(auto other:enabled)cudaDeviceDisablePeerAccess(other);
    }
};
struct Quiesce {
    std::array<Rank,max_ranks>& ranks;
    ~Quiesce(){for(auto& r:ranks)if(r.device>=0&&r.words){cudaSetDevice(r.device);cudaDeviceSynchronize();}}
};
struct Restore {int device=-1;~Restore(){if(device>=0)cudaSetDevice(device);}};
uint64_t ns(Clock::time_point start){return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();}
}
extern "C" uint32_t mgbfs_graded_affine_pull_v1(void){return 1;}
static int traverse_graded(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,
    const uint64_t* requested_core=nullptr,const uint64_t* requested_snapshot=nullptr,const uint64_t* headroom=nullptr,
    uint64_t* actual_core=nullptr,uint64_t* actual_snapshot=nullptr,uint32_t* push_flags=nullptr,uint64_t* push_stats=nullptr,
    const uint64_t* requested_aux=nullptr,uint64_t* actual_aux=nullptr,uint64_t* owner_rows=nullptr,uint64_t* cost_rows=nullptr){
    mgbfs::low_bit_deadline::Budget budget(budget_ns);if(scan_stop)*scan_stop=0;
    if(push_flags)*push_flags=0;if(push_stats)std::fill_n(push_stats,8,uint64_t{0});

    if(error&&error_capacity)error[0]=0;
    try{
        if(!result||!devices||!owner_ends||!layers||!layer_capacity||!allocated||
           !device_count||device_count>max_ranks||(cap&&(!penultimate_ids||!terminal_ids)))
            throw std::invalid_argument("invalid graded pull buffers");
        if(actual_core)std::fill_n(actual_core,device_count,uint64_t{0});
        if(actual_snapshot)std::fill_n(actual_snapshot,device_count,uint64_t{0});
        if(actual_aux)std::fill_n(actual_aux,device_count,uint64_t{0});
        if(owner_rows)std::fill_n(owner_rows,size_t(device_count)*4,uint64_t{0});
        if(cost_rows)std::fill_n(cost_rows,mgbfs::graded_layer_cost::WIDTH,uint64_t{0});
        *result={};result->terminal_count=result->penultimate_count=UINT32_MAX;
        Chart chart{};std::vector<uint32_t> rows;
        if(!initialize(chart,q,period,n,divisors,coefficients)||!verify_returns(chart,moves,move_count,witnesses,rows))
            throw std::invalid_argument("invalid graded affine character or positive return witness");
        const uint64_t domain=chart.domain,words=(chart.class_size+warp-1)/warp;
        Restore restore;CHECK(cudaGetDevice(&restore.device));
        int available=0;CHECK(cudaGetDeviceCount(&available));
        std::array<Rank,max_ranks> ranks{};
        Quiesce quiesce{ranks};
        uint64_t begin=0;
        for(unsigned i=0;i<device_count;++i){
            if(devices[i]>=unsigned(available)||std::find(devices,devices+i,devices[i])!=devices+i||
               owner_ends[i]<begin||owner_ends[i]>words)
                throw std::invalid_argument("invalid graded pull device or interval");
            auto& r=ranks[i];r.device=int(devices[i]);r.begin=begin;r.words=owner_ends[i]-begin;
            begin=owner_ends[i];allocated[i]=0;
        }
        if(begin!=words)throw std::invalid_argument("graded pull intervals do not cover domain");
        // Establish the actual peer access before any graph-sized allocation.
        for(unsigned i=0;i<device_count;++i){
            auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
            for(unsigned j=0;j<device_count;++j){
                if(j==i||!ranks[j].words)continue;
                int access=0;CHECK(cudaDeviceCanAccessPeer(&access,r.device,ranks[j].device));
                if(!access)throw std::invalid_argument("graded pull requires direct peer access");
                auto status=cudaDeviceEnablePeerAccess(ranks[j].device,0);
                if(status==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();
                else{CHECK(status);r.enabled.push_back(ranks[j].device);}
            }
        }
        for(unsigned i=0;i<device_count;++i){
            auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
            cudaDeviceProp prop{};CHECK(cudaGetDeviceProperties(&prop,r.device));
            if(prop.warpSize!=warp||!prop.unifiedAddressing)throw std::invalid_argument("graded pull warp geometry unavailable");
            int blocks=0,threads=0;
            CHECK(cudaOccupancyMaxPotentialBlockSize(&blocks,&threads,step,0,0));
            if(blocks<=0||threads<warp||threads%warp)throw std::runtime_error("graded pull no full-warp launch");
            r.blocks=blocks;r.threads=threads;
            CHECK(cudaOccupancyMaxPotentialBlockSize(&blocks,&threads,collect,0,0));
            if(blocks<=0||threads<=0)throw std::runtime_error("graded pull no sample launch");
            r.collect_blocks=blocks;r.collect_threads=threads;
            if(r.words>SIZE_MAX/(sizeof(uint32_t)*uint64_t(period)))throw std::overflow_error("graded affine arena size");
            const size_t bytes=size_t(r.words)*sizeof(uint32_t)*period;
            CHECK(cudaMalloc(&r.arena,bytes));CHECK(cudaMemset(r.arena,0,bytes));
            if(!rows.empty()){
                CHECK(cudaMalloc(&r.rows,rows.size()*sizeof(uint32_t)));
                CHECK(cudaMemcpy(r.rows,rows.data(),rows.size()*sizeof(uint32_t),cudaMemcpyHostToDevice));
            }
            CHECK(cudaMalloc(&r.count,sizeof(Counter)));
            if(cap)CHECK(cudaMalloc(&r.sample,size_t(cap)*sizeof(uint64_t)));
            allocated[i]=bytes+rows.size()*sizeof(uint32_t)+sizeof(Counter)+uint64_t(cap)*sizeof(uint64_t);
            result->frontier_peak_bytes+=bytes;
            if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
            if(r.begin==0){uint32_t root=1;CHECK(cudaMemcpy(r.plane(0),&root,sizeof(root),cudaMemcpyHostToDevice));if(owner_rows)owner_rows[4*i+3]=1;}
        }
        for(unsigned i=0;i<device_count;++i)if(ranks[i].words){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());}
        unsigned active=0;for(unsigned i=0;i<device_count;++i)active+=ranks[i].words!=0;
        const uint64_t meta_bytes=active>1?uint64_t(device_count)*sizeof(mgbfs::graded_plane_push::Meta):0;
        const uint64_t forward_bytes=uint64_t(rows.size())*sizeof(uint32_t);
        bool core_ready=requested_core&&requested_snapshot&&headroom&&actual_core&&actual_snapshot&&push_flags&&push_stats
                        &&!budget.finite()&&!rows.empty();
        auto optional=[&](cudaError_t status){
            if(status==cudaErrorMemoryAllocation){cudaGetLastError();return false;}
            CHECK(status);return true;
        };
        if(core_ready){
            // A direct-readable plane is enough for pull, but every
            // ordered active pair must additionally support native system
            // atomics for this concurrent push.
            for(unsigned i=0;i<device_count&&core_ready;++i){
                auto& r=ranks[i];if(!r.words)continue;
                for(unsigned j=0;j<device_count;++j)if(i!=j&&ranks[j].words){
                    int atomic=0;auto status=cudaDeviceGetP2PAttribute(&atomic,cudaDevP2PAttrNativeAtomicSupported,
                        r.device,ranks[j].device);
                    if(status!=cudaSuccess||!atomic){cudaGetLastError();core_ready=false;break;}
                }
            }
            for(unsigned i=0;i<device_count&&core_ready;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                size_t free=0,total=0;CHECK(cudaMemGetInfo(&free,&total));
                const uint64_t usable=free>headroom[i]?free-headroom[i]:0;
                if(requested_core[i]!=meta_bytes+forward_bytes||requested_core[i]>usable){core_ready=false;break;}
                if(meta_bytes)core_ready=optional(cudaMalloc(&r.push_meta,meta_bytes));
                if(core_ready&&forward_bytes){
                    core_ready=optional(cudaMalloc(&r.push_forward,forward_bytes));
                    if(core_ready)CHECK(cudaMemcpy(r.push_forward,moves,forward_bytes,cudaMemcpyHostToDevice));
                }
                if(core_ready){
                    auto status=active>1?cudaOccupancyMaxPotentialBlockSize(&r.push_blocks,&r.push_threads,push_plane<true>,0,0):
                        cudaOccupancyMaxPotentialBlockSize(&r.push_blocks,&r.push_threads,push_plane<false>,0,0);
                    core_ready=status==cudaSuccess&&r.push_blocks>0&&r.push_threads>0;
                    if(status!=cudaSuccess)cudaGetLastError();
                }
            }
        }
        if(!core_ready){
            for(auto& r:ranks)if(r.words&&(r.push_meta||r.push_forward)){
                CHECK(cudaSetDevice(r.device));
                if(r.push_meta){CHECK(cudaFree(r.push_meta));r.push_meta=nullptr;}
                if(r.push_forward){CHECK(cudaFree(r.push_forward));r.push_forward=nullptr;}
            }
        }else{
            *push_flags=1;
            for(unsigned i=0;i<device_count;++i)if(ranks[i].words){
                actual_core[i]=meta_bytes+forward_bytes;allocated[i]+=actual_core[i];result->frontier_peak_bytes+=actual_core[i];
                if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
            }
        }
        bool snapshot_ready=core_ready&&!owner_rows;
        if(snapshot_ready){
            for(unsigned i=0;i<device_count&&snapshot_ready;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                const uint64_t bytes=r.words*sizeof(uint32_t);size_t free=0,total=0;CHECK(cudaMemGetInfo(&free,&total));
                const uint64_t usable=free>headroom[i]?free-headroom[i]:0;
                if(requested_snapshot[i]!=bytes||bytes>usable){snapshot_ready=false;break;}
                snapshot_ready=optional(cudaMalloc(&r.push_previous,bytes));
            }
        }
        if(!snapshot_ready){
            for(auto& r:ranks)if(r.words&&r.push_previous){CHECK(cudaSetDevice(r.device));CHECK(cudaFree(r.push_previous));r.push_previous=nullptr;}
        }else{
            *push_flags|=2;
            for(unsigned i=0;i<device_count;++i)if(ranks[i].words){
                actual_snapshot[i]=ranks[i].words*sizeof(uint32_t);allocated[i]+=actual_snapshot[i];
                result->frontier_peak_bytes+=actual_snapshot[i];
                if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
            }
        }
        if(core_ready&&owner_rows&&requested_aux&&actual_aux){
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words||!requested_aux[i])continue;CHECK(cudaSetDevice(r.device));
                size_t free=0,total=0;CHECK(cudaMemGetInfo(&free,&total));
                const uint64_t usable=free>headroom[i]?free-headroom[i]:0,full=r.words*sizeof(uint32_t);
                const uint64_t bytes=std::min({full,requested_aux[i],usable})/4*4;
                if(!bytes)continue;
                if(bytes<full){
                    // A nonempty EF snapshot needs one high word and
                    // at least two 64-bit boundaries. No smaller lease.
                    if(bytes<sizeof(uint32_t)+2*sizeof(uint64_t))continue;
                    cudaDeviceProp prop{};CHECK(cudaGetDeviceProperties(&prop,r.device));
                    if(!r.compact_launch.initialize(prop))continue;
                }
                if(!optional(cudaMalloc(&r.push_previous,bytes)))continue;
                actual_aux[i]=bytes;allocated[i]+=bytes;result->frontier_peak_bytes+=bytes;
                if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
            }
        }
        auto owner_value=[&](uint64_t layer,unsigned rank,unsigned field)->uint64_t&{
            return owner_rows[(layer*device_count+rank)*4+field];
        };
        auto add_stat=[](uint64_t& out,uint64_t v){out=v>UINT64_MAX-out?UINT64_MAX:out+v;};
        auto snapshot=[&](unsigned color,uint64_t* out,uint64_t expected)->bool{
            if(expected>cap)throw std::logic_error("graded pull snapshot capacity");
            if(result->layer_count==1&&expected==1){out[0]=0;return true;}
            uint64_t pos=0;
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
                auto collect_chunk=[&](uint64_t offset,uint64_t length){
                    collect<<<r.collect_blocks,r.collect_threads>>>(chart,color,r.begin+offset,length,r.plane(color)+offset,r.sample,r.count,cap);
                CHECK(cudaGetLastError());
                };
                if(budget.finite()){
                    uint64_t offset=0;
                    while(offset<r.words){
                        if(budget.stop(cancel,context))return false;
                        const uint64_t wave=uint64_t(r.collect_blocks)*r.collect_threads;
                        const auto length=r.sample_meter.next(r.words-offset,wave,budget.remaining());
                        if(!length)return false;
                        auto started=Clock::now();collect_chunk(offset,length);
                        CHECK(cudaDeviceSynchronize());r.sample_meter.observe(ns(started),length);
                        offset+=length;
                    }
                }else collect_chunk(0,r.words);
                Counter got=0;
                CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));
                if(got>expected-pos)throw std::runtime_error("graded pull sample count mismatch");
                if(got)CHECK(cudaMemcpy(out+pos,r.sample,got*sizeof(uint64_t),cudaMemcpyDeviceToHost));
                pos+=got;
            }
            if(pos!=expected)throw std::runtime_error("graded pull sample count mismatch");
            if(pos)std::sort(out,out+pos);
            return true;
        };
        unsigned color=0;uint64_t current=1;uint32_t last_mode=0;
        std::vector<uint64_t> previous_sample;
        uint32_t previous_count=UINT32_MAX;
        const auto start=Clock::now();
        while(true){
            if(!current||current>domain-result->states)throw std::runtime_error("graded pull count exceeds domain");
            if(commits)commits[result->layer_count]=ns(start);
            if(modes)modes[result->layer_count]=last_mode;
            layers[result->layer_count++]=current;result->states+=current;
            if(result->states==domain||rows.empty()){
                if(current<=cap&&snapshot(color,terminal_ids,current))result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            if(result->layer_count==layer_capacity){result->status=MGBFS_TOPSPIN_LAYER_CAPACITY;break;}
            if(budget.stop(cancel,context)){result->status=MGBFS_TOPSPIN_CANCELLED;if(scan_stop)*scan_stop=1;break;}
            namespace gc=mgbfs::graded_layer_cost;
            gc::Row cost(cost_rows?cost_rows+uint64_t(result->layer_count)*gc::WIDTH:nullptr);
            View source{};source.world=device_count;
            for(unsigned i=0;i<device_count;++i){source.words[i]=ranks[i].words?ranks[i].plane(color):nullptr;source.ends[i]=owner_ends[i];}
            // Capture before advancing only if needed for a possible terminal pair.
            // Keep the previous layer sample until nonemptiness is known.
            cost.restart();
            const bool sampled=current<=cap&&snapshot(color,terminal_ids,current);
            cost.phase(gc::SAMPLE);
            const unsigned target=(color+1)%period;
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
            }
            const uint64_t old_count=result->layer_count>=period?layers[result->layer_count-period]:0;
            if(old_count>chart.class_size)throw std::runtime_error("graded old target count exceeds class");
            const uint64_t neutral=chart.class_size-old_count,labels=move_count;
            // Per-owner modes: 1=pull, 2=zero old, 3=full bitmap,
            // 4=compressed two-pass, 5=compressed one-pass chunks.
            std::array<unsigned,max_ranks> owner_mode{};
            std::array<uint64_t,max_ranks> old_by_owner{},current_by_owner{},next_by_owner{},neutral_by_owner{};
            std::array<mgbfs::graded_compact_snapshot::Plan,max_ranks> compact{};
            uint64_t relevant=0,check_old=0,check_current=0;
            const uint64_t next_layer=result->layer_count;
            const bool globally_useful=core_ready&&labels&&neutral&&current<=(neutral-1)/labels;
            if(owner_rows){
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];if(!r.words)continue;
                    old_by_owner[i]=next_layer>=period?owner_value(next_layer-period,i,3):0;
                    current_by_owner[i]=owner_value(next_layer-1,i,3);
                    const uint64_t owned=std::min(chart.class_size,(r.begin+r.words)*warp)-r.begin*warp;
                    if(old_by_owner[i]>owned||current_by_owner[i]>owned)throw std::runtime_error("graded owner layer count");
                    check_old+=old_by_owner[i];check_current+=current_by_owner[i];neutral_by_owner[i]=owned-old_by_owner[i];
                    owner_mode[i]=1;
                    if(!globally_useful)continue;
                    if(!old_by_owner[i])owner_mode[i]=2;
                    else if(actual_aux[i]==r.words*sizeof(uint32_t))owner_mode[i]=3;
                    else if(actual_aux[i]&&compact[i].admit(owned,old_by_owner[i],r.words,actual_aux[i],r.compact_launch))
                        owner_mode[i]=4;
                    if(owner_mode[i]>1)relevant+=neutral_by_owner[i];
                }
                if(check_old!=old_count||check_current!=current)throw std::runtime_error("graded owner layer receipt mismatch");
            }else if(globally_useful&&(!old_count||snapshot_ready)){
                relevant=neutral;
                for(unsigned i=0;i<device_count;++i)if(ranks[i].words)owner_mode[i]=old_count?3:2;
            }else for(unsigned i=0;i<device_count;++i)if(ranks[i].words)owner_mode[i]=1;
            bool use_push=globally_useful&&relevant&&current<=(relevant-1)/labels;
            if(use_push&&cost_rows&&active==1){
                for(unsigned r=0;r<device_count;++r)if(ranks[r].words){
                    if(owner_mode[r]==2||owner_mode[r]==3)
                        use_push=!gc::prefer_pull(cost,cost_rows,next_layer,old_count,current,chart.class_size,labels,cap,owner_mode[r]);
                    break;
                }
            }
            if(use_push&&owner_rows){
                // All optional compressed preparation completes before any
                // destination plane is altered. Host scratch refusal changes
                // that owner to pull and rechecks the shared generation cost.
                for(unsigned i=0;i<device_count;++i)if(owner_mode[i]==4){
                    auto& r=ranks[i];CHECK(cudaSetDevice(r.device));
                    try{
                        compact[i].prepare(r.push_previous,actual_aux[i],r.plane(target),r.words,r.count,r.compact_launch);
                        if(compact[i].chunk.geometry.chunks)owner_mode[i]=5;
                        cost.mask(gc::PREP_MASK_LO,i);
                        const bool chunks=compact[i].chunk.geometry.chunks!=0;
                        if(chunks)cost.mask(gc::CHUNK_MASK_LO,i);
                        cost.inc(gc::PREPARE_WORDS,gc::mul(r.words,chunks?1:2));
                        cost.inc(gc::SNAPSHOT_BYTES,chunks?compact[i].chunk.geometry.bytes():compact[i].geometry.bytes());
                    }catch(const std::bad_alloc&){
                        // The count kernel may already be in flight. Its
                        // immutable-target read must finish before pull.
                        CHECK(cudaDeviceSynchronize());cost.inc(gc::PREP_FAILED,1);owner_mode[i]=1;relevant-=neutral_by_owner[i];
                    }
                }
                use_push=relevant&&current<=(relevant-1)/labels;
            }
            if(!use_push)for(unsigned i=0;i<device_count;++i)if(ranks[i].words)owner_mode[i]=1;
            bool use_pull=false;
            for(unsigned i=0;i<device_count;++i)use_pull|=owner_mode[i]==1;
            if(use_push){
                std::array<mgbfs::graded_plane_push::Meta,max_ranks> metadata{};
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];metadata[i].end=owner_ends[i];
                    if(owner_mode[i]<2)continue;
                    CHECK(cudaSetDevice(r.device));
                    if(owner_mode[i]==3){
                        CHECK(cudaMemcpy(r.push_previous,r.plane(target),r.words*sizeof(uint32_t),cudaMemcpyDeviceToDevice));
                        cost.inc(gc::COPY_WORDS,r.words);
                        CHECK(cudaMemset(r.plane(target),0,r.words*sizeof(uint32_t)));
                    }
                    // Compact owners retain their old bit blockers in
                    // place; only full bitmap owners test a separate copy.
                    metadata[i]={r.plane(target),owner_mode[i]==3?r.push_previous:nullptr,r.count,owner_ends[i]};
                }
                for(unsigned i=0;i<device_count;++i)if(ranks[i].words){
                    auto& r=ranks[i];CHECK(cudaSetDevice(r.device));
                    if(r.push_meta&&(!owner_rows||current_by_owner[i]))CHECK(cudaMemcpy(r.push_meta,metadata.data(),meta_bytes,cudaMemcpyHostToDevice));
                    CHECK(cudaDeviceSynchronize());
                }
                cost.phase(gc::PREPARE);
                for(unsigned i=0;i<device_count;++i)if(ranks[i].words&&(!owner_rows||current_by_owner[i])){
                    auto& r=ranks[i];CHECK(cudaSetDevice(r.device));
                    cost.inc(gc::SOURCE_WORDS,r.words);
                    mgbfs::graded_plane_push::View view{r.plane(target),owner_mode[i]==3?r.push_previous:nullptr,
                        r.count,r.begin,r.push_meta,device_count};
                    if(active>1)push_plane<true><<<r.push_blocks,r.push_threads>>>(chart,color,r.begin,r.words,r.plane(color),r.push_forward,move_count,view);
                    else push_plane<false><<<r.push_blocks,r.push_threads>>>(chart,color,r.begin,r.words,r.plane(color),r.push_forward,move_count,view);
                    CHECK(cudaGetLastError());
                }
                for(unsigned i=0;i<device_count;++i)if(ranks[i].words){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());}
                cost.phase(gc::PUSH);
                cost.inc(gc::PUSH_EDGES,gc::mul(current,labels));
                // Read exact discovered counts BEFORE old-set deletion
                // reuses the local counter for consistency errors.
                for(unsigned i=0;i<device_count;++i)if(owner_mode[i]>1){
                    auto& r=ranks[i];CHECK(cudaSetDevice(r.device));Counter got=0;
                    CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));next_by_owner[i]=got;
                    if(owner_mode[i]>=4){compact[i].clear(r.push_previous,r.plane(target),r.words,r.count,r.compact_launch);cost.inc(gc::CLEAR_OLD,old_by_owner[i]);}
                }
                cost.phase(gc::CLEAR);
            }else cost.phase(gc::PREPARE);
            if(use_pull){
            auto launch=[&](unsigned i,uint64_t offset,uint64_t length){
                auto& r=ranks[i];CHECK(cudaSetDevice(r.device));
                step<<<r.blocks,r.threads>>>(chart,target,r.begin+offset,length,r.rows,
                    move_count,source,r.plane(target)+offset,r.count);
                CHECK(cudaGetLastError());
            };
            auto sync=[&](unsigned i){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());};
            if(budget.finite()){
                const auto stopped=mgbfs::low_bit_deadline::bounded_scan(ranks,device_count,budget,cancel,context,false,launch,sync);
                if(stopped!=mgbfs::low_bit_deadline::NONE){
                    if(scan_stop)*scan_stop=stopped;
                    result->status=MGBFS_TOPSPIN_CANCELLED;
                    // The current plane and samples precede this private
                    // partial target update. Never commit partial counts.
                    if(sampled)result->terminal_count=uint32_t(current);
                    if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                    break;
                }
            }else{
                for(unsigned i=0;i<device_count;++i)if(owner_mode[i]==1)launch(i,0,ranks[i].words);
                for(unsigned i=0;i<device_count;++i)if(owner_mode[i]==1)sync(i);
            }
            }
            if(use_pull)cost.phase(gc::PULL);
            uint64_t following=0;uint32_t actual_mode=(use_pull?1u:0u)|(use_push?2u:0u);
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];
                if(owner_mode[i]==1){
                    CHECK(cudaSetDevice(r.device));Counter got=0;
                    CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));next_by_owner[i]=got;
                    cost.inc(gc::PULL_WORDS,r.words);
                    cost.inc(gc::PULL_NEUTRAL,neutral_by_owner[i]);
                }
                if(owner_mode[i]>=4)actual_mode|=4;
                if(owner_mode[i]==5)actual_mode|=8;
                following+=next_by_owner[i];
                if(owner_rows){
                    owner_value(next_layer,i,0)=owner_mode[i];
                    owner_value(next_layer,i,1)=old_by_owner[i];
                    owner_value(next_layer,i,2)=current_by_owner[i];
                    owner_value(next_layer,i,3)=next_by_owner[i];
                }
            }
            if(push_stats){
                if(!owner_rows){
                    if(use_push){
                        add_stat(push_stats[old_count?1:0],1);add_stat(push_stats[3],current*labels);
                        if(old_count)add_stat(push_stats[5],words);
                        add_stat(push_stats[6],words);
                    }else{add_stat(push_stats[2],1);add_stat(push_stats[4],neutral);}
                }
                if(!following)push_stats[7]=actual_mode;
            }
            cost.phase(gc::COUNT);
            if(cost.out){
                cost.v[gc::OLD]=old_count;cost.v[gc::CURRENT]=current;cost.v[gc::FOLLOWING]=following;
                cost.v[gc::MODE]=actual_mode;
                if(active==1&&use_push)for(unsigned r=0;r<device_count;++r)if(ranks[r].words){cost.v[gc::KIND]=owner_mode[r];break;}
                cost.finish();
            }
            if(!following){
                if(sampled)result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            previous_count=UINT32_MAX;previous_sample.clear();
            if(sampled){previous_sample.assign(terminal_ids,terminal_ids+current);previous_count=uint32_t(current);}
            last_mode=actual_mode;current=following;color=target;
        }
        result->wall_ns=ns(start);
        return 0;
    }catch(const std::exception& e){if(error&&error_capacity)std::snprintf(error,error_capacity,"%s",e.what());return 1;}
}

extern "C" int mgbfs_graded_affine_traverse_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank){
    return traverse_graded(q,period,n,divisors,coefficients,moves,move_count,witnesses,devices,device_count,owner_word_ends,layers,layer_capacity,penultimate_ids,terminal_ids,terminal_capacity,result,cancel,context,error,error_capacity,allocated_by_rank,nullptr,nullptr,UINT64_MAX,nullptr);
}
extern "C" uint32_t mgbfs_graded_affine_clock_v1(void){return 1;}
extern "C" int mgbfs_graded_affine_traverse_clock_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop){
    if(!commits||!modes||!scan_stop)return 1;
    return traverse_graded(q,period,n,divisors,coefficients,moves,move_count,witnesses,devices,device_count,owner_word_ends,layers,layer_capacity,penultimate_ids,terminal_ids,terminal_capacity,result,cancel,context,error,error_capacity,allocated_by_rank,commits,modes,budget_ns,scan_stop);
}

extern "C" uint32_t mgbfs_graded_affine_push_v1(void){return sizeof(mgbfs::graded_plane_push::Meta);}
extern "C" int mgbfs_graded_affine_traverse_push_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,
    const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats){
    if(!commits||!modes||!scan_stop||!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats)return 1;
    return traverse_graded(q,period,n,divisors,coefficients,moves,move_count,witnesses,devices,device_count,owner_word_ends,layers,layer_capacity,penultimate_ids,terminal_ids,terminal_capacity,result,cancel,context,error,error_capacity,allocated_by_rank,commits,modes,budget_ns,scan_stop,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats);
}

extern "C" uint32_t mgbfs_graded_affine_compact_push_v1(void){return sizeof(mgbfs::graded_plane_push::Meta);}
extern "C" int mgbfs_graded_affine_traverse_compact_push_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,
    const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows){
    if(!commits||!modes||!scan_stop||!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats||!requested_aux||!actual_aux||!owner_rows)return 1;
    return traverse_graded(q,period,n,divisors,coefficients,moves,move_count,witnesses,devices,device_count,owner_word_ends,layers,layer_capacity,penultimate_ids,terminal_ids,terminal_capacity,result,cancel,context,error,error_capacity,allocated_by_rank,commits,modes,budget_ns,scan_stop,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats,requested_aux,actual_aux,owner_rows);
}

extern "C" uint32_t mgbfs_graded_affine_compact_cost_v1(void){return mgbfs::graded_layer_cost::WIDTH;}
extern "C" int mgbfs_graded_affine_traverse_compact_cost_v1(
    uint32_t q,uint32_t period,uint32_t n,const uint32_t* divisors,const uint32_t* coefficients,
    const uint32_t* moves,uint32_t move_count,const uint32_t* witnesses,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,
    const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint64_t* cost_rows){
    if(!cost_rows)return 1;
    if(!commits||!modes||!scan_stop||!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats||!requested_aux||!actual_aux||!owner_rows)return 1;
    return traverse_graded(q,period,n,divisors,coefficients,moves,move_count,witnesses,devices,device_count,owner_word_ends,layers,layer_capacity,penultimate_ids,terminal_ids,terminal_capacity,result,cancel,context,error,error_capacity,allocated_by_rank,commits,modes,budget_ns,scan_stop,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats,requested_aux,actual_aux,owner_rows,cost_rows);
}

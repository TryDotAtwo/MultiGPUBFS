#define MGBFS_TOPSPIN_BUILD
#include "lifted_tuple_grade_pull.h"
#include "lifted_tuple_grade_index.hpp"
#include "lifted_tuple_grade_returns.hpp"
#include "rolling_grade_radix.hpp"
#include "low_bit_deadline.hpp"
#include "graded_plane_push.hpp"
#include "graded_compact_snapshot.hpp"
#include "graded_layer_cost.hpp"
#include "rolling_grade_advance.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <numeric>

namespace {
using namespace mgbfs::lifted_tuple_grade;
constexpr uint32_t warp=32, max_ranks=128;
using Clock=std::chrono::steady_clock;
using Counter=unsigned long long;
void check(cudaError_t status,const char* what){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(status));
}
#define CHECK(x) check(x,#x)

using namespace mgbfs::rolling_grade;
struct View {
    const uint32_t* words[max_ranks]{};
    uint64_t ends[max_ranks]{};
    uint32_t world=0;
    Radix radix{};
    unsigned slot=0;
    __device__ bool contains(uint64_t index)const {
        uint64_t word=index/radix.slots;
        uint32_t lo=0,hi=world;
        while(lo<hi){uint32_t m=(lo+hi)/2;if(word<ends[m])hi=m;else lo=m+1;}
        const uint64_t begin=lo?ends[lo-1]:0;
        return radix.digit(words[lo][word-begin],index%radix.slots)==slot;
    }
};
// A word has exactly one writing warp; the source plane is immutable.
__global__ void step(Chart chart,unsigned target_grade,unsigned target_slot,
                     uint64_t begin,uint64_t word_count,View source,uint32_t* target,Counter* count){
    const unsigned lane=threadIdx.x%warp;
    uint64_t word=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x/warp;
    for(;word<word_count;word+=stride){
        unsigned digit=0;bool next=false;
        if(lane<source.radix.slots){
            const uint64_t index=(begin+word)*source.radix.slots+lane;
            if(index<chart.class_size){
                digit=source.radix.digit(target[word],lane);
                if(digit){
                    digit=replace_digit(digit,target_slot,false);
                }else{
                    uint32_t z[max_digits];unrank(chart,target_grade,index,z);
                    for(unsigned j=0;j<chart.labels;++j){
                        if(source.contains(predecessor_rank(chart,z,target_grade,j))){next=true;digit=replace_digit(0,target_slot,true);break;}
                    }
                }
            }
        }
        uint32_t value=digit?digit*source.radix.powers[lane]:0;
        const auto mask=__ballot_sync(0xffffffffu,next);
        for(unsigned delta=16;delta;delta>>=1)value+=__shfl_down_sync(0xffffffffu,value,delta);
        if(lane==0){target[word]=value;if(mask)atomicAdd(count,Counter(__popc(mask)));}
    }
}
__global__ void collect(Chart chart,unsigned grade,unsigned color,Radix radix,
                        uint64_t begin,uint64_t word_count,const uint32_t* plane,
                        uint64_t* out,Counter* count,uint32_t capacity){
    uint64_t word=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;word<word_count;word+=stride){
        uint32_t value=plane[word];
        for(unsigned lane=0;value&&lane<radix.slots;++lane,value/=radix.colors){
            const uint64_t index=(begin+word)*radix.slots+lane;
            if(index>=chart.class_size||value%radix.colors!=color)continue;
            const Counter slot=atomicAdd(count,Counter(1));
            if(slot<capacity){uint32_t z[max_digits];unrank(chart,grade,index,z);out[slot]=raw_ordinal(chart,z);}
        }
    }
}

template<bool Distributed>
__global__ void push_plane(Chart chart,unsigned color,uint64_t begin,uint64_t words,
    const uint32_t* current,mgbfs::graded_plane_push::View target){
    uint64_t w=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;w<words;w+=stride){
        uint32_t bits=current[w];
        while(bits){
            unsigned lane=__ffs(bits)-1;bits&=bits-1;
            const uint64_t id=(begin+w)*warp+lane;if(id>=chart.class_size)continue;
            uint32_t z[max_digits];unrank(chart,color,id,z);
            for(unsigned j=0;j<chart.labels;++j)
                mgbfs::graded_plane_push::discover<Distributed>(target,action_rank(chart,z,color,j,1));
        }
    }
}
template<bool Distributed>
__global__ void push_rolling(Chart chart,unsigned color,unsigned slot,uint64_t begin,uint64_t words,
    const uint32_t* current,mgbfs::rolling_grade_push::View target){
    const auto radix=target.radix;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(uint64_t w=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;w<words;w+=stride){
        uint32_t bits=age_mask(radix,current[w],slot,begin+w,chart.class_size);
        while(bits){
            unsigned lane=__ffs(bits)-1;bits&=bits-1;
            const uint64_t id=(begin+w)*radix.slots+lane;
            uint32_t z[max_digits];unrank(chart,color,id,z);
            for(unsigned j=0;j<chart.labels;++j)
                mgbfs::rolling_grade_push::discover<Distributed>(target,action_rank(chart,z,color,j,1));
        }
    }
}
struct Rank {
    int device=-1;
    uint64_t begin=0,words=0;
    uint32_t* arena=nullptr;
    uint32_t* plane(unsigned grade)const{return arena?arena+uint64_t(grade)*words:nullptr;}
    uint32_t* program=nullptr;
    uint64_t* suffix_data=nullptr;
    Chart chart{},forward_chart{};
    uint32_t* push_previous=nullptr,*push_forward=nullptr;
    mgbfs::graded_plane_push::Meta* push_meta=nullptr;
    int push_blocks=0,push_threads=0;
    mgbfs::graded_compact_snapshot::Launches compact_launch;
    mgbfs::rolling_grade_push::Launches age_launch;
    Counter* count=nullptr;
    uint64_t* sample=nullptr;
    unsigned blocks=0,threads=0,collect_blocks=0,collect_threads=0;
    std::vector<int> enabled;
    mgbfs::low_bit_deadline::Meter meter,sample_meter;
    ~Rank(){
        if(device<0||!words)return;
        cudaSetDevice(device);cudaDeviceSynchronize();
        if(arena)cudaFree(arena);
        if(program)cudaFree(program);
        if(suffix_data)cudaFree(suffix_data);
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
extern "C" uint32_t mgbfs_lifted_tuple_grade_pull_v1(void){return 1;}
static int traverse_lifted(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint32_t* forward_program=nullptr,uint64_t forward_words=0,uint32_t forward_states=0,uint32_t forward_edges=0,
    uint64_t pair_work=0,uint64_t pair_nodes=0,
    const uint64_t* requested_core=nullptr,const uint64_t* requested_snapshot=nullptr,const uint64_t* headroom=nullptr,
    uint64_t* actual_core=nullptr,uint64_t* actual_snapshot=nullptr,uint32_t* push_flags=nullptr,uint64_t* push_stats=nullptr,
    const uint64_t* requested_aux=nullptr,uint64_t* actual_aux=nullptr,uint64_t* owner_rows=nullptr,uint64_t* cost_rows=nullptr,bool word_stream=false,unsigned cost_version=0){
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
        const unsigned history=history_expected;
        const uint64_t expected_words=2*uint64_t(n)+1+phase_count+labels+3*uint64_t(states)+2*uint64_t(edges_count);
        if(!program||!suffix_data||!witnesses||period<2||!n||n>max_digits||
           expected_words!=program_words||(!word_stream&&witness_count!=2*uint64_t(labels))||suffix_count!=uint64_t(n+1)*period||
           program_words>SIZE_MAX/sizeof(uint32_t)||suffix_count>SIZE_MAX/sizeof(uint64_t))
            throw std::invalid_argument("invalid lifted program geometry");
        auto chart_at=[&](const uint32_t* base,const uint64_t* suffix){
            Chart c{};c.n=n;c.m=period;c.labels=labels;c.states=states;c.edges_count=edges_count;c.phase_count=phase_count;
            c.domain=domain_expected;c.class_size=domain_expected/period;c.suffix_count=suffix_count;
            c.radices=base;c.phase_offsets=c.radices+n;c.phases=c.phase_offsets+n+1;
            c.starts=c.phases+phase_count;c.offsets=c.starts+labels;c.levels=c.offsets+states;
            c.shifts=c.levels+states;c.edges=c.shifts+states;c.suffix=suffix;return c;
        };
        const auto chart=chart_at(program,suffix_data);
        struct ProofStop {const mgbfs::low_bit_deadline::Budget* budget;int (*cancel)(void*);void* context;};
        ProofStop stop{&budget,cancel,context};
        auto stop_fn=[](void* p){auto& s=*static_cast<ProofStop*>(p);return s.budget->stop(s.cancel,s.context);};
        if(!validate(chart,stop_fn,&stop))throw std::invalid_argument("invalid lifted digit machine");

        bool forward_valid=false;
        auto forward_at=[&](Chart c,const uint32_t* base){
            c.states=forward_states;c.edges_count=forward_edges;c.starts=base;
            c.offsets=c.starts+labels;c.levels=c.offsets+forward_states;
            c.shifts=c.levels+forward_states;c.edges=c.shifts+forward_states;return c;
        };
        const bool want_forward=forward_program&&history>=1&&!budget.finite()&&requested_core&&requested_snapshot&&headroom&&
            actual_core&&actual_snapshot&&push_flags&&push_stats&&requested_aux&&actual_aux&&owner_rows;
        if(want_forward&&(forward_words!=uint64_t(labels)+3*uint64_t(forward_states)+2*uint64_t(forward_edges)
                ||forward_words>SIZE_MAX/sizeof(uint32_t)||pair_work<proof_work||pair_nodes<proof_nodes))
            throw std::invalid_argument("invalid lifted forward program geometry");
        {
            ReturnVerifier verifier(chart,want_forward?pair_work:proof_work,want_forward?pair_nodes:proof_nodes,stop_fn,&stop);
            if(!(word_stream?verifier.verify_words(witnesses,witness_count,history):verifier.verify(witnesses,history)))throw std::invalid_argument("invalid lifted positive return witness");
            if(want_forward){
                auto fwd=forward_at(chart,forward_program);
                // Only a resource refusal may defer the optional arm.
                // A malformed or non-inverse program is a hard failure.
                try{
                    if(!validate(fwd,stop_fn,&stop,1)||!verifier.verify_pair(fwd))
                        throw std::invalid_argument("invalid lifted forward inverse pair");
                    forward_valid=true;
                }catch(const std::bad_alloc&){forward_valid=false;}
                catch(const std::runtime_error& e){
                    if(std::string(e.what())!="lifted return proof deferred")throw;
                }
            }
        }
        const uint64_t metadata=program_words*sizeof(uint32_t)+suffix_count*sizeof(uint64_t);
        if(metadata<program_words*sizeof(uint32_t))throw std::overflow_error("lifted metadata overflow");
        const auto radix=geometry(history+1);
        const uint64_t domain=chart.domain,words=(chart.class_size+radix.slots-1)/radix.slots;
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
            if(r.words>SIZE_MAX/(uint64_t(period)*sizeof(uint32_t)))throw std::overflow_error("graded pull arena size");
            const size_t bytes=size_t(r.words)*sizeof(uint32_t)*period;
            CHECK(cudaMalloc(&r.arena,bytes));CHECK(cudaMemset(r.arena,0,bytes));
            CHECK(cudaMalloc(&r.program,program_words*sizeof(uint32_t)));
            CHECK(cudaMemcpy(r.program,program,program_words*sizeof(uint32_t),cudaMemcpyHostToDevice));
            CHECK(cudaMalloc(&r.suffix_data,suffix_count*sizeof(uint64_t)));
            CHECK(cudaMemcpy(r.suffix_data,suffix_data,suffix_count*sizeof(uint64_t),cudaMemcpyHostToDevice));
            r.chart=chart_at(r.program,r.suffix_data);
            CHECK(cudaMalloc(&r.count,sizeof(Counter)));
            if(cap)CHECK(cudaMalloc(&r.sample,size_t(cap)*sizeof(uint64_t)));
            allocated[i]=bytes+metadata+sizeof(Counter)+uint64_t(cap)*sizeof(uint64_t);
            result->frontier_peak_bytes+=bytes;
            if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
            if(r.begin==0){uint32_t root=1;CHECK(cudaMemcpy(r.plane(0),&root,sizeof(root),cudaMemcpyHostToDevice));if(owner_rows)owner_rows[4*i+3]=1;}
        }
        for(unsigned i=0;i<device_count;++i)if(ranks[i].words){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());}
        unsigned active=0;for(unsigned i=0;i<device_count;++i)active+=ranks[i].words!=0;
        const uint64_t meta_bytes=active>1?uint64_t(device_count)*sizeof(mgbfs::graded_plane_push::Meta):0;
        const uint64_t forward_bytes=forward_words*sizeof(uint32_t);
        bool core_ready=forward_valid;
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
                    if(core_ready){CHECK(cudaMemcpy(r.push_forward,forward_program,forward_bytes,cudaMemcpyHostToDevice));r.forward_chart=forward_at(r.chart,r.push_forward);}
                }
                if(core_ready){
                    auto status=history==1?(active>1?cudaOccupancyMaxPotentialBlockSize(&r.push_blocks,&r.push_threads,push_plane<true>,0,0):
                        cudaOccupancyMaxPotentialBlockSize(&r.push_blocks,&r.push_threads,push_plane<false>,0,0)):
                        (active>1?cudaOccupancyMaxPotentialBlockSize(&r.push_blocks,&r.push_threads,push_rolling<true>,0,0):
                        cudaOccupancyMaxPotentialBlockSize(&r.push_blocks,&r.push_threads,push_rolling<false>,0,0));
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
                    if(!(history==1?r.compact_launch.initialize(prop):r.age_launch.initialize(prop)))continue;
                }
                if(!optional(cudaMalloc(&r.push_previous,bytes)))continue;
                actual_aux[i]=bytes;allocated[i]+=bytes;result->frontier_peak_bytes+=bytes;
                if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
            }
        }
        auto owner_value=[&](uint64_t layer,unsigned rank,unsigned field)->uint64_t&{
            return owner_rows[(layer*device_count+rank)*4+field];
        };
        auto snapshot=[&](unsigned color,unsigned slot,uint64_t* out,uint64_t expected)->bool{
            if(expected>cap)throw std::logic_error("graded pull snapshot capacity");
            if(result->layer_count==1&&expected==1){out[0]=0;return true;}
            uint64_t pos=0;
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
                auto collect_chunk=[&](uint64_t offset,uint64_t length){
                    collect<<<r.collect_blocks,r.collect_threads>>>(r.chart,color,slot,radix,r.begin+offset,length,r.plane(color)+offset,r.sample,r.count,cap);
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
        unsigned color=0,slot=1;uint64_t current=1;uint32_t last_mode=0;
        std::vector<uint64_t> previous_sample;
        uint32_t previous_count=UINT32_MAX;
        const auto start=Clock::now();
        while(true){
            if(!current||current>domain-result->states)throw std::runtime_error("graded pull count exceeds domain");
            if(commits)commits[result->layer_count]=ns(start);
            if(modes)modes[result->layer_count]=last_mode;
            layers[result->layer_count++]=current;result->states+=current;
            if(result->states==domain){
                if(current<=cap&&snapshot(color,slot,terminal_ids,current))result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            if(result->layer_count==layer_capacity){result->status=MGBFS_TOPSPIN_LAYER_CAPACITY;break;}
            if(budget.stop(cancel,context)){result->status=MGBFS_TOPSPIN_CANCELLED;if(scan_stop)*scan_stop=1;break;}
            namespace gc=mgbfs::graded_layer_cost;
            gc::Row cost(cost_rows?cost_rows+uint64_t(result->layer_count)*gc::WIDTH:nullptr);
            View source{};source.world=device_count;source.radix=radix;source.slot=slot;
            const unsigned target_slot=1+(result->layer_count/period)%history;
            const unsigned target_color=(color+1)%period;
            for(unsigned i=0;i<device_count;++i){source.words[i]=ranks[i].plane(color);source.ends[i]=owner_ends[i];}
            // Capture before advancing only if needed for a possible terminal pair.
            // Keep the previous layer sample until nonemptiness is known.
            cost.restart();
            const bool sampled=current<=cap&&snapshot(color,slot,terminal_ids,current);
            cost.phase(gc::SAMPLE);
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
            }
            uint64_t following=0;uint32_t actual_mode=0;
            if(history>1&&owner_rows&&!budget.finite()){
                auto launch_push=[&](unsigned i,bool distributed,unsigned grade,unsigned source_slot,mgbfs::rolling_grade_push::View view){
                    auto& r=ranks[i];
                    if(distributed)push_rolling<true><<<r.push_blocks,r.push_threads>>>(r.forward_chart,grade,source_slot,r.begin,r.words,r.plane(grade),view);
                    else push_rolling<false><<<r.push_blocks,r.push_threads>>>(r.forward_chart,grade,source_slot,r.begin,r.words,r.plane(grade),view);
                    CHECK(cudaGetLastError());
                };
                auto launch_pull=[&](unsigned i,uint64_t offset,uint64_t length){
                    auto& r=ranks[i];CHECK(cudaSetDevice(r.device));
                    step<<<r.blocks,r.threads>>>(r.chart,target_color,target_slot,r.begin+offset,length,source,r.plane(target_color)+offset,r.count);
                    CHECK(cudaGetLastError());
                };
                auto out=mgbfs::rolling_grade_advance::advance(ranks,device_count,owner_ends,chart.class_size,radix,
                    period,history,color,slot,target_color,target_slot,result->layer_count,current,chart.labels,
                    layers,owner_rows,actual_aux,core_ready,cost,cost_version?cost_rows:nullptr,cap,launch_push,launch_pull,cost_version>=3);
                following=out.next;actual_mode=out.mode;
                if(!following)push_stats[7]=actual_mode;
            }else{
            const uint64_t next_layer=result->layer_count;
            const uint64_t ages=std::min<uint64_t>(history,next_layer/period);
            uint64_t old_count=0;
            for(uint64_t j=1;j<=ages;++j)old_count+=layers[next_layer-j*period];
            if(old_count>chart.class_size)throw std::runtime_error("graded old target count exceeds class");
            const uint64_t neutral=chart.class_size-old_count,num_labels=chart.labels;
            // Per-owner modes: 1=pull, 2=zero old, 3=full bitmap,
            // 4=compressed two-pass, 5=compressed one-pass chunks.
            std::array<unsigned,max_ranks> owner_mode{};
            std::array<uint64_t,max_ranks> old_by_owner{},reused_by_owner{},current_by_owner{},next_by_owner{},neutral_by_owner{};
            std::array<mgbfs::graded_compact_snapshot::Plan,max_ranks> compact{};
            uint64_t relevant=0,check_old=0,check_current=0;
            const bool globally_useful=history==1&&core_ready&&num_labels&&neutral&&current<=(neutral-1)/num_labels;
            if(owner_rows){
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];if(!r.words)continue;
                    for(uint64_t j=1;j<=ages;++j)old_by_owner[i]+=owner_value(next_layer-j*period,i,3);
                    reused_by_owner[i]=ages==history?owner_value(next_layer-uint64_t(history)*period,i,3):0;
                    current_by_owner[i]=owner_value(next_layer-1,i,3);
                    const uint64_t owned=std::min(chart.class_size,(r.begin+r.words)*radix.slots)-r.begin*radix.slots;
                    if(old_by_owner[i]>owned||current_by_owner[i]>owned)throw std::runtime_error("graded owner layer count");
                    check_old+=old_by_owner[i];check_current+=current_by_owner[i];neutral_by_owner[i]=owned-old_by_owner[i];
                    owner_mode[i]=1;
                    if(!globally_useful)continue;
                    if(!reused_by_owner[i])owner_mode[i]=2;
                    else if(actual_aux[i]==r.words*sizeof(uint32_t))owner_mode[i]=3;
                    else if(actual_aux[i]&&compact[i].admit(owned,reused_by_owner[i],r.words,actual_aux[i],r.compact_launch))
                        owner_mode[i]=4;
                    if(owner_mode[i]>1)relevant+=neutral_by_owner[i];
                }
                if(check_old!=old_count||check_current!=current)throw std::runtime_error("graded owner layer receipt mismatch");
            }else for(unsigned i=0;i<device_count;++i)if(ranks[i].words)owner_mode[i]=1;
            bool use_push=globally_useful&&relevant&&current<=(relevant-1)/num_labels;
            if(use_push&&cost_rows&&active==1&&history==1){
                for(unsigned r=0;r<device_count;++r)if(ranks[r].words){
                    if(owner_mode[r]==2||owner_mode[r]==3)
                        use_push=!gc::prefer_pull(cost,cost_rows,next_layer,old_count,current,chart.class_size,num_labels,cap,owner_mode[r]);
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
                        compact[i].prepare(r.push_previous,actual_aux[i],r.plane(target_color),r.words,r.count,r.compact_launch);
                        const auto& chunk=compact[i].chunk;
                        const auto& geometry=compact[i].geometry;
                        if(chunk.geometry.chunks)owner_mode[i]=5;
                        cost.mask(gc::PREP_MASK_LO,i);
                        const bool chunks=chunk.geometry.chunks!=0;
                        if(chunks)cost.mask(gc::CHUNK_MASK_LO,i);
                        cost.inc(gc::PREPARE_WORDS,gc::mul(r.words,chunks?1:2));
                        cost.inc(gc::SNAPSHOT_BYTES,chunks?chunk.geometry.bytes():geometry.bytes());
                    }catch(const std::bad_alloc&){
                        // The count kernel may already be in flight. Its
                        // immutable-target read must finish before pull.
                        CHECK(cudaDeviceSynchronize());cost.inc(gc::PREP_FAILED,1);owner_mode[i]=1;relevant-=neutral_by_owner[i];
                    }
                }
                use_push=relevant&&current<=(relevant-1)/num_labels;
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
                        CHECK(cudaMemcpy(r.push_previous,r.plane(target_color),r.words*sizeof(uint32_t),cudaMemcpyDeviceToDevice));
                        cost.inc(gc::COPY_WORDS,r.words);
                        if(history==1)CHECK(cudaMemset(r.plane(target_color),0,r.words*sizeof(uint32_t)));
                    }
                    // Compact owners retain their old bit blockers in
                    // place; only full bitmap owners test a separate copy.
                    metadata[i]={r.plane(target_color),owner_mode[i]==3?r.push_previous:nullptr,r.count,owner_ends[i]};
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
                    mgbfs::graded_plane_push::View view{r.plane(target_color),owner_mode[i]==3?r.push_previous:nullptr,
                        r.count,r.begin,r.push_meta,device_count};
                    if(active>1)push_plane<true><<<r.push_blocks,r.push_threads>>>(r.forward_chart,color,r.begin,r.words,r.plane(color),view);
                    else push_plane<false><<<r.push_blocks,r.push_threads>>>(r.forward_chart,color,r.begin,r.words,r.plane(color),view);
                    CHECK(cudaGetLastError());
                }
                for(unsigned i=0;i<device_count;++i)if(ranks[i].words){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());}
                cost.phase(gc::PUSH);
                cost.inc(gc::PUSH_EDGES,gc::mul(current,num_labels));
                // Read exact discovered counts BEFORE old-set deletion
                // reuses the local counter for consistency errors.
                for(unsigned i=0;i<device_count;++i)if(owner_mode[i]>1){
                    auto& r=ranks[i];CHECK(cudaSetDevice(r.device));Counter got=0;
                    CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));next_by_owner[i]=got;
                    if(owner_mode[i]>=4){
                        compact[i].clear(r.push_previous,r.plane(target_color),r.words,r.count,r.compact_launch);
                        cost.inc(gc::CLEAR_OLD,reused_by_owner[i]);
                    }
                }
                cost.phase(gc::CLEAR);
            }else cost.phase(gc::PREPARE);
            if(use_pull){
            auto launch=[&](unsigned i,uint64_t offset,uint64_t length){
                auto& r=ranks[i];CHECK(cudaSetDevice(r.device));
                step<<<r.blocks,r.threads>>>(r.chart,target_color,target_slot,r.begin+offset,length,source,r.plane(target_color)+offset,r.count);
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
            following=0;actual_mode=(use_pull?1u:0u)|(use_push?2u:0u);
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
            if(push_stats&&!following)push_stats[7]=actual_mode;
            cost.phase(gc::COUNT);
            if(cost.out){
                cost.v[gc::OLD]=old_count;cost.v[gc::CURRENT]=current;cost.v[gc::FOLLOWING]=following;
                cost.v[gc::MODE]=actual_mode;
                if(active==1&&use_push)for(unsigned r=0;r<device_count;++r)if(ranks[r].words){cost.v[gc::KIND]=owner_mode[r];break;}
                cost.finish();
            }
            }
            if(!following){
                if(sampled)result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            previous_count=UINT32_MAX;previous_sample.clear();
            if(sampled){previous_sample.assign(terminal_ids,terminal_ids+current);previous_count=uint32_t(current);}
            last_mode=actual_mode;current=following;color=target_color;slot=target_slot;
        }
        result->wall_ns=ns(start);
        return 0;
    }catch(const std::bad_alloc&){if(error&&error_capacity)std::snprintf(error,error_capacity,"out of memory in lifted proof");return 1;}catch(const std::exception& e){if(error&&error_capacity)std::snprintf(error,error_capacity,"%s",e.what());return 1;}
}

extern "C" int mgbfs_lifted_tuple_grade_traverse_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected){
    return traverse_lifted(period,n,labels,states,edges_count,phase_count,domain_expected,program,program_words,suffix_data,suffix_count,witnesses,witness_count,proof_work,proof_nodes,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected);
}
extern "C" uint32_t mgbfs_lifted_tuple_grade_compact_push_v1(void){return sizeof(mgbfs::graded_plane_push::Meta);}
extern "C" int mgbfs_lifted_tuple_grade_traverse_compact_push_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes){
    if(!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats||!requested_aux||!actual_aux||!owner_rows||!history_expected)return 1;
    return traverse_lifted(period,n,labels,states,edges_count,phase_count,domain_expected,program,program_words,suffix_data,suffix_count,witnesses,witness_count,proof_work,proof_nodes,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,forward_program,forward_words,forward_states,forward_edges,pair_work,pair_nodes,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats,requested_aux,actual_aux,owner_rows);
}

extern "C" uint32_t mgbfs_lifted_tuple_grade_compact_cost_v1(void){return mgbfs::graded_layer_cost::WIDTH;}
extern "C" int mgbfs_lifted_tuple_grade_traverse_compact_cost_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows){
    if(!cost_rows)return 1;
    if(!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats||!requested_aux||!actual_aux||!owner_rows||!history_expected)return 1;
    return traverse_lifted(period,n,labels,states,edges_count,phase_count,domain_expected,program,program_words,suffix_data,suffix_count,witnesses,witness_count,proof_work,proof_nodes,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,forward_program,forward_words,forward_states,forward_edges,pair_work,pair_nodes,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats,requested_aux,actual_aux,owner_rows,cost_rows);
}

extern "C" uint32_t mgbfs_lifted_tuple_grade_rolling_push_v1(void){return sizeof(mgbfs::graded_plane_push::Meta);}

extern "C" uint32_t mgbfs_lifted_tuple_grade_word_v1(void){return 1;}
extern "C" int mgbfs_lifted_tuple_grade_traverse_word_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected){
    return traverse_lifted(period,n,labels,states,edges_count,phase_count,domain_expected,program,program_words,suffix_data,suffix_count,witnesses,witness_count,proof_work,proof_nodes,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,nullptr,0,0,0,0,0,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,true);
}

extern "C" uint32_t mgbfs_lifted_tuple_grade_word_cost_v1(void){return mgbfs::graded_layer_cost::WIDTH;}
extern "C" int mgbfs_lifted_tuple_grade_traverse_word_cost_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows){
    if(!cost_rows)return 1;
    if(!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats||!requested_aux||!actual_aux||!owner_rows||!history_expected)return 1;
    return traverse_lifted(period,n,labels,states,edges_count,phase_count,domain_expected,program,program_words,suffix_data,suffix_count,witnesses,witness_count,proof_work,proof_nodes,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,forward_program,forward_words,forward_states,forward_edges,pair_work,pair_nodes,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats,requested_aux,actual_aux,owner_rows,cost_rows,true);
}


extern "C" uint32_t mgbfs_lifted_tuple_grade_word_push_v1(void){return sizeof(mgbfs::graded_plane_push::Meta);}
extern "C" int mgbfs_lifted_tuple_grade_traverse_word_push_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes){
    if(!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats||!requested_aux||!actual_aux||!owner_rows||!history_expected)return 1;
    return traverse_lifted(period,n,labels,states,edges_count,phase_count,domain_expected,program,program_words,suffix_data,suffix_count,witnesses,witness_count,proof_work,proof_nodes,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,forward_program,forward_words,forward_states,forward_edges,pair_work,pair_nodes,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats,requested_aux,actual_aux,owner_rows,nullptr,true);
}


extern "C" uint32_t mgbfs_lifted_tuple_grade_compact_cost_v2(void){return mgbfs::graded_layer_cost::WIDTH;}
extern "C" int mgbfs_lifted_tuple_grade_traverse_compact_cost_v2(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows){
    if(!cost_rows)return 1;
    if(!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats||!requested_aux||!actual_aux||!owner_rows||!history_expected)return 1;
    return traverse_lifted(period,n,labels,states,edges_count,phase_count,domain_expected,program,program_words,suffix_data,suffix_count,witnesses,witness_count,proof_work,proof_nodes,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,forward_program,forward_words,forward_states,forward_edges,pair_work,pair_nodes,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats,requested_aux,actual_aux,owner_rows,cost_rows,false,2);
}

extern "C" uint32_t mgbfs_lifted_tuple_grade_word_cost_v2(void){return mgbfs::graded_layer_cost::WIDTH;}
extern "C" int mgbfs_lifted_tuple_grade_traverse_word_cost_v2(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows){
    if(!cost_rows)return 1;
    if(!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats||!requested_aux||!actual_aux||!owner_rows||!history_expected)return 1;
    return traverse_lifted(period,n,labels,states,edges_count,phase_count,domain_expected,program,program_words,suffix_data,suffix_count,witnesses,witness_count,proof_work,proof_nodes,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,forward_program,forward_words,forward_states,forward_edges,pair_work,pair_nodes,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats,requested_aux,actual_aux,owner_rows,cost_rows,true,2);
}

extern "C" uint32_t mgbfs_lifted_tuple_grade_compact_cost_v3(void){return mgbfs::graded_layer_cost::WIDTH;}
extern "C" int mgbfs_lifted_tuple_grade_traverse_compact_cost_v3(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows){
    if(!cost_rows)return 1;
    if(!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats||!requested_aux||!actual_aux||!owner_rows||!history_expected)return 1;
    return traverse_lifted(period,n,labels,states,edges_count,phase_count,domain_expected,program,program_words,suffix_data,suffix_count,witnesses,witness_count,proof_work,proof_nodes,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,forward_program,forward_words,forward_states,forward_edges,pair_work,pair_nodes,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats,requested_aux,actual_aux,owner_rows,cost_rows,false,3);
}


extern "C" uint32_t mgbfs_lifted_tuple_grade_word_cost_v3(void){return mgbfs::graded_layer_cost::WIDTH;}
extern "C" int mgbfs_lifted_tuple_grade_traverse_word_cost_v3(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,const uint64_t* requested_core,const uint64_t* requested_snapshot,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_snapshot,uint32_t* push_flags,uint64_t* push_stats,
    const uint64_t* requested_aux,uint64_t* actual_aux,uint64_t* owner_rows,uint32_t history_expected,
    const uint32_t* forward_program,uint64_t forward_words,uint32_t forward_states,uint32_t forward_edges,
    uint64_t pair_work,uint64_t pair_nodes,uint64_t* cost_rows){
    if(!cost_rows)return 1;
    if(!requested_core||!requested_snapshot||!headroom||!actual_core||!actual_snapshot||!push_flags||!push_stats||!requested_aux||!actual_aux||!owner_rows||!history_expected)return 1;
    return traverse_lifted(period,n,labels,states,edges_count,phase_count,domain_expected,program,program_words,suffix_data,suffix_count,witnesses,witness_count,proof_work,proof_nodes,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,forward_program,forward_words,forward_states,forward_edges,pair_work,pair_nodes,requested_core,requested_snapshot,headroom,actual_core,actual_snapshot,push_flags,push_stats,requested_aux,actual_aux,owner_rows,cost_rows,true,3);
}

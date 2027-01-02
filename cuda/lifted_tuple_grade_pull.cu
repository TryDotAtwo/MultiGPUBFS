#define MGBFS_TOPSPIN_BUILD
#include "lifted_tuple_grade_pull.h"
#include "lifted_tuple_grade_index.hpp"
#include "lifted_tuple_grade_returns.hpp"
#include "rolling_grade_radix.hpp"
#include "low_bit_deadline.hpp"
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
struct Rank {
    int device=-1;
    uint64_t begin=0,words=0;
    uint32_t* arena=nullptr;
    uint32_t* plane(unsigned grade)const{return arena?arena+uint64_t(grade)*words:nullptr;}
    uint32_t* program=nullptr;
    uint64_t* suffix_data=nullptr;
    Chart chart{};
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
extern "C" int mgbfs_lifted_tuple_grade_traverse_v1(
    uint32_t period,uint32_t n,uint32_t labels,uint32_t states,uint32_t edges_count,uint32_t phase_count,uint64_t domain_expected,
    const uint32_t* program,uint64_t program_words,const uint64_t* suffix_data,uint64_t suffix_count,
    const uint64_t* witnesses,uint64_t witness_count,uint64_t proof_work,uint64_t proof_nodes,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected){
    mgbfs::low_bit_deadline::Budget budget(budget_ns);if(scan_stop)*scan_stop=0;

    if(error&&error_capacity)error[0]=0;
    try{
        if(!result||!devices||!owner_ends||!layers||!layer_capacity||!allocated||
           !device_count||device_count>max_ranks||(cap&&(!penultimate_ids||!terminal_ids)))
            throw std::invalid_argument("invalid graded pull buffers");
        *result={};result->terminal_count=result->penultimate_count=UINT32_MAX;
        const unsigned history=history_expected;
        const uint64_t expected_words=2*uint64_t(n)+1+phase_count+labels+3*uint64_t(states)+2*uint64_t(edges_count);
        if(!program||!suffix_data||!witnesses||period<2||!n||n>max_digits||
           expected_words!=program_words||witness_count!=2*uint64_t(labels)||suffix_count!=uint64_t(n+1)*period||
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
        {
            ReturnVerifier verifier(chart,proof_work,proof_nodes,stop_fn,&stop);
            if(!verifier.verify(witnesses,history))throw std::invalid_argument("invalid lifted positive return witness");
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
            if(r.begin==0){uint32_t root=1;CHECK(cudaMemcpy(r.plane(0),&root,sizeof(root),cudaMemcpyHostToDevice));}
        }
        for(unsigned i=0;i<device_count;++i)if(ranks[i].words){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());}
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
            View source{};source.world=device_count;source.radix=radix;source.slot=slot;
            const unsigned target_slot=1+(result->layer_count/period)%history;
            const unsigned target_color=(color+1)%period;
            for(unsigned i=0;i<device_count;++i){source.words[i]=ranks[i].plane(color);source.ends[i]=owner_ends[i];}
            // Capture before advancing only if needed for a possible terminal pair.
            // Keep the previous layer sample until nonemptiness is known.
            const bool sampled=current<=cap&&snapshot(color,slot,terminal_ids,current);
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
            }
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
                for(unsigned i=0;i<device_count;++i)if(ranks[i].words)launch(i,0,ranks[i].words);
                for(unsigned i=0;i<device_count;++i)if(ranks[i].words)sync(i);
            }

            uint64_t following=0;
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));Counter got=0;
                CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));following+=got;
            }
            if(!following){
                if(sampled)result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            previous_count=UINT32_MAX;previous_sample.clear();
            if(sampled){previous_sample.assign(terminal_ids,terminal_ids+current);previous_count=uint32_t(current);}
            last_mode=1;current=following;color=target_color;slot=target_slot;
        }
        result->wall_ns=ns(start);
        return 0;
    }catch(const std::bad_alloc&){if(error&&error_capacity)std::snprintf(error,error_capacity,"out of memory in lifted proof");return 1;}catch(const std::exception& e){if(error&&error_capacity)std::snprintf(error,error_capacity,"%s",e.what());return 1;}
}

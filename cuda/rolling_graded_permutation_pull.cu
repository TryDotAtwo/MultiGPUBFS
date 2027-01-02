#define MGBFS_TOPSPIN_BUILD
#include "rolling_graded_permutation_pull.h"
#include "graded_permutation_index.hpp"
#include "rolling_grade_radix.hpp"
#include "low_bit_deadline.hpp"
#include "rolling_grade_advance.hpp"
#include "rolling_permutation_returns.hpp"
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
using namespace mgbfs::graded_permutation;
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
__global__ void step(uint32_t n,unsigned target_grade,unsigned target_slot,uint64_t half,
                     uint64_t begin,uint64_t word_count,const uint8_t* rows,
                     unsigned labels,View source,uint32_t* target,Counter* count){
    const unsigned lane=threadIdx.x%warp;
    uint64_t word=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x/warp;
    for(;word<word_count;word+=stride){
        unsigned digit=0;bool next=false;
        if(lane<source.radix.slots){
            const uint64_t index=(begin+word)*source.radix.slots+lane;
            if(index<half){
                digit=source.radix.digit(target[word],lane);
                if(digit){
                    digit=replace_digit(digit,target_slot,false);
                }else{
                    uint8_t values[max_degree];decode(n,index,target_grade,values);
                    for(unsigned j=0;j<labels;++j){
                        if(source.contains(encode(n,values,rows+j*n))){next=true;digit=replace_digit(0,target_slot,true);break;}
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
__global__ void collect(uint32_t n,unsigned grade,unsigned color,uint64_t half,Radix radix,
                        uint64_t begin,uint64_t word_count,const uint32_t* plane,
                        uint64_t* out,Counter* count,uint32_t capacity){
    uint64_t word=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;word<word_count;word+=stride){
        uint32_t value=plane[word];
        for(unsigned lane=0;value&&lane<radix.slots;++lane,value/=radix.colors){
            const uint64_t index=(begin+word)*radix.slots+lane;
            if(index>=half||value%radix.colors!=color)continue;
            const Counter slot=atomicAdd(count,Counter(1));
            if(slot<capacity){uint8_t values[max_degree];decode(n,index,grade,values);out[slot]=physical_rank(n,values);}
        }
    }
}
template<bool Distributed>
__global__ void push_rolling(unsigned n,unsigned grade,unsigned slot,uint64_t C,uint64_t begin,uint64_t words,
    const uint32_t* current,const uint8_t* rows,unsigned labels,mgbfs::rolling_grade_push::View target){
    const auto radix=target.radix;const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(uint64_t w=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;w<words;w+=stride){
        uint32_t bits=age_mask(radix,current[w],slot,begin+w,C);
        while(bits){
            unsigned lane=__ffs(bits)-1;bits&=bits-1;
            uint8_t z[max_degree];decode(n,(begin+w)*radix.slots+lane,grade,z);
            for(unsigned j=0;j<labels;++j)
                mgbfs::rolling_grade_push::discover<Distributed>(target,encode(n,z,rows+j*n));
        }
    }
}
struct Rank {
    int device=-1;
    uint64_t begin=0,words=0;
    uint32_t* planes[2]{};
    uint32_t* plane(unsigned grade)const{return planes[grade];}
    uint8_t* rows=nullptr,*push_forward=nullptr;
    uint32_t* push_previous=nullptr;
    mgbfs::graded_plane_push::Meta* push_meta=nullptr;
    mgbfs::rolling_grade_push::Launches age_launch;
    int push_blocks=0,push_threads=0;
    Counter* count=nullptr;
    uint64_t* sample=nullptr;
    unsigned blocks=0,threads=0,collect_blocks=0,collect_threads=0;
    std::vector<int> enabled;
    mgbfs::low_bit_deadline::Meter meter,sample_meter;
    ~Rank(){
        if(device<0||!words)return;
        cudaSetDevice(device);cudaDeviceSynchronize();
        for(auto p:planes)if(p)cudaFree(p);
        if(rows)cudaFree(rows);
        if(push_forward)cudaFree(push_forward);if(push_previous)cudaFree(push_previous);if(push_meta)cudaFree(push_meta);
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
std::vector<uint8_t> verify_rows(unsigned n,const uint32_t* rows,unsigned count,unsigned& history,
    const uint64_t* words=nullptr,uint64_t word_count=0,unsigned expected=0,
    bool (*stop)(void*)=nullptr,void* context=nullptr){
    if(n<2||n>max_degree||!rows||!count)throw std::invalid_argument("invalid graded permutation dimensions");
    std::vector<std::vector<uint8_t>> labels;
    for(unsigned j=0;j<count;++j){
        const uint32_t* row=rows+size_t(j)*n;
        uint32_t seen=0;unsigned sign=0;bool identity=true;
        std::vector<uint8_t> move(n);
        for(unsigned i=0;i<n;++i){
            if(row[i]>=n||(seen&(1u<<row[i])))throw std::invalid_argument("not a permutation");
            sign^=popcount(seen&~((1u<<(row[i]+1))-1))&1u;
            seen|=1u<<row[i];identity&=row[i]==i;move[i]=uint8_t(row[i]);
        }
        if(identity)continue;
        if(!sign)throw std::invalid_argument("nonidentity label does not flip parity");
        if(std::find(labels.begin(),labels.end(),move)==labels.end())labels.push_back(std::move(move));
    }

    std::vector<uint8_t> result;
    unsigned radius=0;
    for(const auto& row:labels){
        std::vector<uint8_t> inverse(n);uint32_t seen=0;unsigned order=1;
        for(unsigned i=0;i<n;++i)inverse[row[i]]=uint8_t(i);
        for(unsigned i=0;i<n;++i){
            if(seen&(1u<<i))continue;
            unsigned k=i,length=0;
            do{seen|=1u<<k;k=row[k];++length;}while(k!=i);
            order=std::lcm(order,length);
        }
        const unsigned bound=std::find(labels.begin(),labels.end(),inverse)!=labels.end()?1:order-1;
        radius=std::max(radius,bound);result.insert(result.end(),inverse.begin(),inverse.end());
    }
    if(words){
        if(!mgbfs::rolling_permutation_returns::verify(labels,n,words,word_count,expected,stop,context)){
            if(stop&&stop(context))throw std::runtime_error("rolling permutation return proof deferred");
            throw std::invalid_argument("invalid rolling permutation positive return witness");
        }
        history=expected;
    }else history=(radius+1)/2;
    if(history<=1)throw std::invalid_argument("rolling history not required");
    return result;
}
uint64_t ns(Clock::time_point start){return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();}
}
extern "C" uint32_t mgbfs_rolling_graded_permutation_pull_v1(void){return 1;}
static int traverse_rolling(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs,
    const uint64_t* positive_words=nullptr,uint64_t word_count=0,unsigned cost_version=0){
    mgbfs::low_bit_deadline::Budget budget(budget_ns);if(scan_stop)*scan_stop=0;

    if(error&&error_capacity)error[0]=0;
    if(flags)*flags=0;if(stats)std::fill_n(stats,8,uint64_t{0});
    try{
        if(!result||!devices||!owner_ends||!layers||!layer_capacity||!allocated||
           !device_count||device_count>max_ranks||(cap&&(!penultimate_ids||!terminal_ids)))
            throw std::invalid_argument("invalid graded pull buffers");
        if(owner_rows){
            if(!requested_core||!requested_aux||!headroom||!actual_core||!actual_aux||!flags||!stats||!costs||budget.finite())
                throw std::invalid_argument("invalid rolling sparse resources");
            std::fill_n(actual_core,device_count,uint64_t{0});std::fill_n(actual_aux,device_count,uint64_t{0});
            std::fill_n(owner_rows,size_t(device_count)*4,uint64_t{0});
            std::fill_n(costs,mgbfs::graded_layer_cost::WIDTH,uint64_t{0});
        }
        *result={};result->terminal_count=result->penultimate_count=UINT32_MAX;
        struct ProofStop{const mgbfs::low_bit_deadline::Budget* budget;int (*cancel)(void*);void* context;};
        ProofStop proof_stop{&budget,cancel,context};
        auto stop_fn=[](void* p){auto& s=*static_cast<ProofStop*>(p);return s.budget->stop(s.cancel,s.context);};
        unsigned history=0;const auto rows=verify_rows(n,moves,move_count,history,positive_words,word_count,history_expected,stop_fn,&proof_stop);
        const unsigned period=2;
        if(history!=history_expected)throw std::invalid_argument("rolling history receipt mismatch");
        const auto radix=geometry(history+1);
        const uint64_t domain=factorial(n),half=domain/2,words=(half+radix.slots-1)/radix.slots;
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
            if(r.words>SIZE_MAX/sizeof(uint32_t))throw std::overflow_error("graded pull arena size");
            const size_t bytes=size_t(r.words)*sizeof(uint32_t);
            for(auto& p:r.planes){CHECK(cudaMalloc(&p,bytes));CHECK(cudaMemset(p,0,bytes));}
            if(!rows.empty()){
                CHECK(cudaMalloc(&r.rows,rows.size()));
                CHECK(cudaMemcpy(r.rows,rows.data(),rows.size(),cudaMemcpyHostToDevice));
            }
            CHECK(cudaMalloc(&r.count,sizeof(Counter)));
            if(cap)CHECK(cudaMalloc(&r.sample,size_t(cap)*sizeof(uint64_t)));
            allocated[i]=2*bytes+rows.size()+sizeof(Counter)+uint64_t(cap)*sizeof(uint64_t);
            result->frontier_peak_bytes+=2*bytes;
            if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
            if(r.begin==0){if(owner_rows)owner_rows[i*4+3]=1;uint32_t root=1;CHECK(cudaMemcpy(r.planes[0],&root,sizeof(root),cudaMemcpyHostToDevice));}
        }
        for(unsigned i=0;i<device_count;++i)if(ranks[i].words){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());}
        bool core_ready=false;
        const unsigned labels=unsigned(rows.size()/n);
        if(owner_rows){
            std::vector<uint8_t> forward(rows.size());
            for(unsigned j=0;j<labels;++j)for(unsigned i=0;i<n;++i)forward[j*n+rows[j*n+i]]=uint8_t(i);
            core_ready=mgbfs::rolling_grade_advance::initialize(ranks,device_count,forward.data(),forward.size(),
                push_rolling<false>,push_rolling<true>,requested_core,requested_aux,headroom,actual_core,actual_aux,allocated,result);
            *flags=core_ready?1:0;
        }
        auto snapshot=[&](unsigned color,unsigned slot,uint64_t* out,uint64_t expected)->bool{
            if(expected>cap)throw std::logic_error("graded pull snapshot capacity");
            if(result->layer_count==1&&expected==1){out[0]=0;return true;}
            uint64_t pos=0;
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
                auto collect_chunk=[&](uint64_t offset,uint64_t length){
                    collect<<<r.collect_blocks,r.collect_threads>>>(n,color,slot,half,radix,r.begin+offset,length,r.planes[color]+offset,r.sample,r.count,cap);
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
            if(result->states==domain||rows.empty()){
                if(current<=cap&&snapshot(color,slot,terminal_ids,current))result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            if(result->layer_count==layer_capacity){result->status=MGBFS_TOPSPIN_LAYER_CAPACITY;break;}
            if(budget.stop(cancel,context)){result->status=MGBFS_TOPSPIN_CANCELLED;if(scan_stop)*scan_stop=1;break;}
            View source{};source.world=device_count;source.radix=radix;source.slot=slot;
            const unsigned target_slot=1+(result->layer_count/period)%history;
            const unsigned target_color=1-color;
            for(unsigned i=0;i<device_count;++i){source.words[i]=ranks[i].planes[color];source.ends[i]=owner_ends[i];}
            // Capture before advancing only if needed for a possible terminal pair.
            // Keep the previous layer sample until nonemptiness is known.
            namespace gc=mgbfs::graded_layer_cost;
            gc::Row cost(owner_rows?costs+uint64_t(result->layer_count)*gc::WIDTH:nullptr);
            cost.restart();
            const bool sampled=current<=cap&&snapshot(color,slot,terminal_ids,current);
            cost.phase(gc::SAMPLE);
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
            }
            auto launch=[&](unsigned i,uint64_t offset,uint64_t length){
                auto& r=ranks[i];CHECK(cudaSetDevice(r.device));
                step<<<r.blocks,r.threads>>>(n,1-color,target_slot,half,r.begin+offset,length,r.rows,
                    unsigned(rows.size()/n),source,r.planes[1-color]+offset,r.count);
                CHECK(cudaGetLastError());
            };
            uint64_t following=0;uint32_t expansion_mode=1;
            if(owner_rows){
                auto push=[&](unsigned i,bool distributed,unsigned grade,unsigned source_slot,mgbfs::rolling_grade_push::View view){
                    auto& r=ranks[i];
                    if(distributed)push_rolling<true><<<r.push_blocks,r.push_threads>>>(n,grade,source_slot,half,r.begin,r.words,r.plane(grade),r.push_forward,labels,view);
                    else push_rolling<false><<<r.push_blocks,r.push_threads>>>(n,grade,source_slot,half,r.begin,r.words,r.plane(grade),r.push_forward,labels,view);
                    CHECK(cudaGetLastError());
                };
                auto out=mgbfs::rolling_grade_advance::advance(ranks,device_count,owner_ends,half,radix,
                    period,history,color,slot,target_color,target_slot,result->layer_count,current,labels,
                    layers,owner_rows,actual_aux,core_ready,cost,cost_version?costs:nullptr,cap,push,launch,cost_version>=3);
                following=out.next;expansion_mode=out.mode;
                if(!following)stats[7]=expansion_mode;
            }else{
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

            following=0;
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));Counter got=0;
                CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));following+=got;
            }
            }
            if(!following){
                if(sampled)result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            previous_count=UINT32_MAX;previous_sample.clear();
            if(sampled){previous_sample.assign(terminal_ids,terminal_ids+current);previous_count=uint32_t(current);}
            last_mode=expansion_mode;current=following;color=1-color;slot=target_slot;
        }
        result->wall_ns=ns(start);
        return 0;
    }catch(const std::exception& e){if(error&&error_capacity)std::snprintf(error,error_capacity,"%s",e.what());return 1;}
}

extern "C" int mgbfs_rolling_graded_permutation_traverse_v1(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected){
    return traverse_rolling(n,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr);
}
extern "C" uint32_t mgbfs_rolling_graded_permutation_rolling_push_v1(void){return sizeof(mgbfs::graded_plane_push::Meta);}
extern "C" int mgbfs_rolling_graded_permutation_traverse_rolling_push_v1(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs){
    if(!owner_rows)return 1;
    return traverse_rolling(n,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,requested_core,requested_aux,headroom,actual_core,actual_aux,flags,stats,owner_rows,costs);
}

extern "C" uint32_t mgbfs_rolling_graded_permutation_word_v1(void){return 1;}
extern "C" int mgbfs_rolling_graded_permutation_traverse_word_v1(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint64_t* positive_words,uint64_t word_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected){
    if(!positive_words)return 1;
    return traverse_rolling(n,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,positive_words,word_count);
}

extern "C" uint32_t mgbfs_rolling_graded_permutation_word_push_v1(void){return sizeof(mgbfs::graded_plane_push::Meta);}
extern "C" int mgbfs_rolling_graded_permutation_traverse_word_push_v1(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint64_t* positive_words,uint64_t word_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs){
    if(!owner_rows||!positive_words)return 1;
    return traverse_rolling(n,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,requested_core,requested_aux,headroom,actual_core,actual_aux,flags,stats,owner_rows,costs,positive_words,word_count);
}

extern "C" uint32_t mgbfs_rolling_graded_permutation_rolling_push_v2(void){return sizeof(mgbfs::graded_plane_push::Meta);}
extern "C" int mgbfs_rolling_graded_permutation_traverse_rolling_push_v2(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs){
    if(!owner_rows)return 1;
    return traverse_rolling(n,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,requested_core,requested_aux,headroom,actual_core,actual_aux,flags,stats,owner_rows,costs,nullptr,0,2);
}

extern "C" uint32_t mgbfs_rolling_graded_permutation_word_push_v2(void){return sizeof(mgbfs::graded_plane_push::Meta);}
extern "C" int mgbfs_rolling_graded_permutation_traverse_word_push_v2(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint64_t* positive_words,uint64_t word_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs){
    if(!owner_rows||!positive_words)return 1;
    return traverse_rolling(n,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,requested_core,requested_aux,headroom,actual_core,actual_aux,flags,stats,owner_rows,costs,positive_words,word_count,2);
}

extern "C" uint32_t mgbfs_rolling_graded_permutation_rolling_push_v3(void){return sizeof(mgbfs::graded_plane_push::Meta);}
extern "C" int mgbfs_rolling_graded_permutation_traverse_rolling_push_v3(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs){
    if(!owner_rows)return 1;
    return traverse_rolling(n,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,requested_core,requested_aux,headroom,actual_core,actual_aux,flags,stats,owner_rows,costs,nullptr,0,3);
}


extern "C" uint32_t mgbfs_rolling_graded_permutation_word_push_v3(void){return sizeof(mgbfs::graded_plane_push::Meta);}
extern "C" int mgbfs_rolling_graded_permutation_traverse_word_push_v3(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint64_t* positive_words,uint64_t word_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint32_t history_expected,
    const uint64_t* requested_core,const uint64_t* requested_aux,const uint64_t* headroom,
    uint64_t* actual_core,uint64_t* actual_aux,uint32_t* flags,uint64_t* stats,uint64_t* owner_rows,uint64_t* costs){
    if(!owner_rows||!positive_words)return 1;
    return traverse_rolling(n,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,penultimate_ids,terminal_ids,cap,result,cancel,context,error,error_capacity,allocated,commits,modes,budget_ns,scan_stop,history_expected,requested_core,requested_aux,headroom,actual_core,actual_aux,flags,stats,owner_rows,costs,positive_words,word_count,3);
}

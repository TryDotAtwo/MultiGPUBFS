#define MGBFS_TOPSPIN_BUILD
#include "graded_permutation_pull.h"
#include "graded_permutation_index.hpp"
#include "low_bit_deadline.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace mgbfs::graded_permutation;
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
// Exactly one full warp owns a word. All source reads are from the
// other immutable parity plane, even for remote peers.
__global__ void step(uint32_t n,unsigned target_color,uint64_t half,
                     uint64_t begin,uint64_t word_count,const uint8_t* rows,
                     unsigned labels, View source,uint32_t* target,Counter* count){
    const unsigned lane=threadIdx.x%warp;
    uint64_t word=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x/warp;
    for(;word<word_count;word+=stride){
        const uint64_t index=(begin+word)*warp+lane;
        const uint32_t previous=target[word];
        bool next=false;
        if(index<half&&!(previous&(1u<<lane))){
            uint8_t values[max_degree];
            decode(n,index,target_color,values);
            for(unsigned j=0;j<labels;++j){
                if(source.contains(encode(n,values,rows+j*n))){next=true;break;}
            }
        }
        const uint32_t next_word=__ballot_sync(0xffffffffu,next);
        if(lane==0){
            target[word]=next_word;
            if(next_word)atomicAdd(count,Counter(__popc(next_word)));
        }
    }
}
__global__ void collect(uint32_t n,unsigned color,uint64_t begin,uint64_t word_count,
                        const uint32_t* plane,uint64_t* out,Counter* count,uint32_t capacity){
    uint64_t word=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;word<word_count;word+=stride){
        uint32_t bits=plane[word];
        while(bits){
            unsigned lane=__ffs(bits)-1;bits&=bits-1;
            const Counter slot=atomicAdd(count,Counter(1));
            if(slot<capacity){
                uint8_t values[max_degree];
                decode(n,(begin+word)*warp+lane,color,values);
                out[slot]=physical_rank(n,values);
            }
        }
    }
}
struct Rank {
    int device=-1;
    uint64_t begin=0,words=0;
    uint32_t* planes[2]{};
    uint8_t* rows=nullptr;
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
std::vector<uint8_t> verify_rows(unsigned n,const uint32_t* rows,unsigned count){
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
    for(const auto& row:labels){
        std::vector<uint8_t> inverse(n);
        for(unsigned i=0;i<n;++i)inverse[row[i]]=uint8_t(i);
        if(std::find(labels.begin(),labels.end(),inverse)==labels.end())throw std::invalid_argument("inverse label missing");
    }
    std::vector<uint8_t> result;
    for(const auto& row:labels)result.insert(result.end(),row.begin(),row.end());
    return result;
}
uint64_t ns(Clock::time_point start){return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();}
}
extern "C" uint32_t mgbfs_graded_permutation_pull_v1(void){return 1;}
static int traverse_graded(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop){
    mgbfs::low_bit_deadline::Budget budget(budget_ns);if(scan_stop)*scan_stop=0;
    if(error&&error_capacity)error[0]=0;
    try{
        if(!result||!devices||!owner_ends||!layers||!layer_capacity||!allocated||
           !device_count||device_count>max_ranks||(cap&&(!penultimate_ids||!terminal_ids)))
            throw std::invalid_argument("invalid graded pull buffers");
        *result={};result->terminal_count=result->penultimate_count=UINT32_MAX;
        const auto rows=verify_rows(n,moves,move_count);
        const uint64_t domain=factorial(n),half=domain/2,words=(half+warp-1)/warp;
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
            if(r.begin==0){uint32_t root=1;CHECK(cudaMemcpy(r.planes[0],&root,sizeof(root),cudaMemcpyHostToDevice));}
        }
        for(unsigned i=0;i<device_count;++i)if(ranks[i].words){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());}
        auto snapshot=[&](unsigned color,uint64_t* out,uint64_t expected)->bool{
            if(expected>cap)throw std::logic_error("graded pull snapshot capacity");
            if(result->layer_count==1&&expected==1){out[0]=0;return true;}
            uint64_t pos=0;
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
                auto collect_chunk=[&](uint64_t offset,uint64_t length){
                    collect<<<r.collect_blocks,r.collect_threads>>>(n,color,r.begin+offset,length,r.planes[color]+offset,r.sample,r.count,cap);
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
        unsigned color=0;uint64_t current=1;
        std::vector<uint64_t> previous_sample;
        uint32_t previous_count=UINT32_MAX;
        const auto start=Clock::now();
        while(true){
            if(!current||current>domain-result->states)throw std::runtime_error("graded pull count exceeds domain");
            if(commits)commits[result->layer_count]=ns(start);
            if(modes)modes[result->layer_count]=result->layer_count?1:0;
            layers[result->layer_count++]=current;result->states+=current;
            if(result->states==domain||rows.empty()){
                if(current<=cap&&snapshot(color,terminal_ids,current))result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            if(result->layer_count==layer_capacity){result->status=MGBFS_TOPSPIN_LAYER_CAPACITY;break;}
            if(budget.stop(cancel,context)){result->status=MGBFS_TOPSPIN_CANCELLED;if(scan_stop)*scan_stop=1;break;}
            View source{};source.world=device_count;
            for(unsigned i=0;i<device_count;++i){source.words[i]=ranks[i].planes[color];source.ends[i]=owner_ends[i];}
            // Capture before advancing only if needed for a possible terminal pair.
            // Keep the previous layer sample until nonemptiness is known.
            const bool sampled=current<=cap&&snapshot(color,terminal_ids,current);
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
            }
            auto launch=[&](unsigned i,uint64_t offset,uint64_t length){
                auto& r=ranks[i];CHECK(cudaSetDevice(r.device));
                step<<<r.blocks,r.threads>>>(n,1-color,half,r.begin+offset,length,r.rows,
                    unsigned(rows.size()/n),source,r.planes[1-color]+offset,r.count);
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
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                Counter got=0;CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));following+=got;
            }
            if(!following){
                if(sampled)result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            previous_count=UINT32_MAX;previous_sample.clear();
            if(sampled){previous_sample.assign(terminal_ids,terminal_ids+current);previous_count=uint32_t(current);}
            current=following;color=1-color;
        }
        result->wall_ns=ns(start);
        return 0;
    }catch(const std::exception& e){if(error&&error_capacity)std::snprintf(error,error_capacity,"%s",e.what());return 1;}
}

extern "C" int mgbfs_graded_permutation_traverse_v1(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank){
    return traverse_graded(n,moves,move_count,devices,device_count,owner_word_ends,layers,layer_capacity,penultimate_ids,terminal_ids,terminal_capacity,result,cancel,context,error,error_capacity,allocated_by_rank,nullptr,nullptr,UINT64_MAX,nullptr);
}
extern "C" uint32_t mgbfs_graded_permutation_clock_v1(void){return 1;}
extern "C" int mgbfs_graded_permutation_traverse_clock_v1(
    uint32_t n,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_word_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t terminal_capacity,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated_by_rank,uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop){
    if(!commits||!modes||!scan_stop)return 1;
    return traverse_graded(n,moves,move_count,devices,device_count,owner_word_ends,layers,layer_capacity,penultimate_ids,terminal_ids,terminal_capacity,result,cancel,context,error,error_capacity,allocated_by_rank,commits,modes,budget_ns,scan_stop);
}

#define MGBFS_TOPSPIN_BUILD
#include "ternary_permutation_pull.h"
#include "ternary_permutation_index.hpp"
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace mgbfs::ternary_permutation;
constexpr uint32_t warp=32, max_ranks=128;
using Clock=std::chrono::steady_clock;
using Counter=unsigned long long;
void check(cudaError_t status,const char* what){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(status));
}
#define CHECK(x) check(x,#x)
__device__ __constant__ uint32_t powers[20]={1,3,9,27,81,243,729,2187,6561,19683,
    59049,177147,531441,1594323,4782969,14348907,43046721,129140163,387420489,1162261467};
struct View {
    uint32_t* words[max_ranks]{};
    uint64_t ends[max_ranks]{};
    uint32_t world=0;
    template<cuda::thread_scope Scope>
    __device__ bool contains(uint64_t index,unsigned current)const {
        uint64_t word=index/trits_per_word;
        uint32_t lo=0,hi=world;
        while(lo<hi){uint32_t m=(lo+hi)/2;if(word<ends[m])hi=m;else lo=m+1;}
        const uint64_t begin=lo?ends[lo-1]:0;
        // The *current* predicate is invariant throughout this launch.
        // Whole-word relaxed atomics prevent a concurrent read/write race.
        cuda::atomic_ref<uint32_t,Scope> a(words[lo][word-begin]);
        return (a.load(cuda::memory_order_relaxed)/powers[index%trits_per_word])%3==current;
    }
};
template<cuda::thread_scope Scope>
__global__ void step(Chart chart,unsigned current,uint64_t begin,uint64_t words,
                     const uint8_t* rows,unsigned labels,View view,uint32_t* arena,Counter* count){
    const unsigned lane=threadIdx.x%warp,previous=3-current;
    uint64_t word=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x/warp;
    for(;word<words;word+=stride){
        uint32_t old=0;
        if(lane==0){
            cuda::atomic_ref<uint32_t,Scope> a(arena[word]);
            old=a.load(cuda::memory_order_relaxed);
        }
        old=__shfl_sync(0xffffffffu,old,0);
        const uint64_t index=(begin+word)*trits_per_word+lane;
        uint32_t contribution=0;
        bool next=false;
        if(lane<trits_per_word&&index<chart.domain){
            const uint32_t p=powers[lane],value=old/p%3;
            if(value==current)contribution=p*current;
            else if(value==0){
                uint8_t values[max_degree];decode(chart,index,values);
                for(unsigned j=0;j<labels;++j){
                    const uint64_t neighbor=encode(chart,values,rows+j*chart.n);
                    if(view.contains<Scope>(neighbor,current)){next=true;break;}
                }
                if(next)contribution=p*previous;
            }
            // Old previous becomes neutral; old current is unchanged;
            // newly discovered states acquire the old previous colour.
        }
        const uint32_t next_mask=__ballot_sync(0xffffffffu,next);
        for(unsigned offset=warp/2;offset;offset/=2)
            contribution+=__shfl_down_sync(0xffffffffu,contribution,offset);
        if(lane==0){
            cuda::atomic_ref<uint32_t,Scope> a(arena[word]);
            a.store(contribution,cuda::memory_order_relaxed);
            if(next_mask)atomicAdd(count,Counter(__popc(next_mask)));
        }
    }
}
__global__ void collect(unsigned color,uint64_t domain,uint64_t begin,uint64_t word_count,
                        const uint32_t* arena,uint64_t* out,Counter* count,uint32_t capacity){
    uint64_t word=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;word<word_count;word+=stride){
        uint32_t code=arena[word];
        for(unsigned lane=0;lane<trits_per_word;++lane){
            uint64_t index=(begin+word)*trits_per_word+lane;
            if(index>=domain)break;
            if(code%3==color){
                const Counter slot=atomicAdd(count,Counter(1));
                if(slot<capacity)out[slot]=index;
            }
            code/=3;
        }
    }
}
struct Rank {
    int device=-1;
    uint64_t begin=0,words=0;
    uint32_t* arena=nullptr;
    uint8_t* rows=nullptr;
    Counter* count=nullptr;
    uint64_t* sample=nullptr;
    unsigned blocks=0,threads=0,collect_blocks=0,collect_threads=0;
    std::vector<int> enabled;
    ~Rank(){
        if(device<0||!words)return;
        cudaSetDevice(device);cudaDeviceSynchronize();
        if(arena)cudaFree(arena);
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
    if(n<2||n>max_degree||!rows||!count)throw std::invalid_argument("invalid ternary permutation dimensions");
    std::vector<std::vector<uint8_t>> labels;
    for(unsigned j=0;j<count;++j){
        const uint32_t* row=rows+size_t(j)*n;
        uint32_t seen=0;bool identity=true;
        std::vector<uint8_t> move(n);
        for(unsigned i=0;i<n;++i){
            if(row[i]>=n||(seen&(1u<<row[i])))throw std::invalid_argument("not a permutation");
            
            seen|=1u<<row[i];identity&=row[i]==i;move[i]=uint8_t(row[i]);
        }
        if(identity)continue;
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
extern "C" uint32_t mgbfs_ternary_permutation_pull_v1(void){return 1;}
extern "C" int mgbfs_ternary_permutation_peers_v1(
    const uint32_t* devices,uint32_t world,uint32_t* matrix){
    if(!devices||!matrix||!world||world>max_ranks)return 1;
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess)return 1;
    for(unsigned i=0;i<world;++i){
        if(devices[i]>=unsigned(count)||std::find(devices,devices+i,devices[i])!=devices+i)return 1;
        for(unsigned j=0;j<world;++j){
            if(devices[j]>=unsigned(count))return 1;
            if(i==j){matrix[i*world+j]=1;continue;}
            int access=0,atomic=0;
            if(cudaDeviceCanAccessPeer(&access,devices[i],devices[j])!=cudaSuccess||
               cudaDeviceGetP2PAttribute(&atomic,cudaDevP2PAttrNativeAtomicSupported,devices[i],devices[j])!=cudaSuccess)
                return 1;
            matrix[i*world+j]=access&&atomic?1:0;
        }
    }
    return 0;
}
extern "C" int mgbfs_ternary_permutation_traverse_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated){
    if(error&&error_capacity)error[0]=0;
    try{
        if(!result||!devices||!owner_ends||!layers||!layer_capacity||!allocated||
           !device_count||device_count>max_ranks||(cap&&(!penultimate_ids||!terminal_ids)))
            throw std::invalid_argument("invalid ternary pull buffers");
        *result={};result->terminal_count=result->penultimate_count=UINT32_MAX;
        const auto rows=verify_rows(n,moves,move_count);
        if(!tokens)throw std::invalid_argument("ternary pull requires root tokens");
        Chart chart{};chart.n=n;
        uint8_t root[max_degree]{};
        for(unsigned i=0;i<n;++i){
            if(tokens[i]>=n)throw std::invalid_argument("ternary pull token outside chart");
            root[i]=uint8_t(tokens[i]);++chart.counts[tokens[i]];
            chart.labels=std::max(chart.labels,tokens[i]+1);
        }
        chart.domain=mgbfs::graded_permutation::factorial(n);
        for(unsigned i=0;i<chart.labels;++i){
            if(!chart.counts[i])throw std::invalid_argument("ternary pull token gap");
            chart.domain/=mgbfs::graded_permutation::factorial(chart.counts[i]);
        }
        const uint64_t domain=chart.domain,words=(domain+trits_per_word-1)/trits_per_word;
        const uint64_t root_id=encode(chart,root,nullptr),root_word=root_id/trits_per_word;
        const uint32_t root_code=power3(unsigned(root_id%trits_per_word));
        Restore restore;CHECK(cudaGetDevice(&restore.device));
        int available=0;CHECK(cudaGetDeviceCount(&available));
        std::array<Rank,max_ranks> ranks{};
        Quiesce quiesce{ranks};
        uint64_t begin=0;
        for(unsigned i=0;i<device_count;++i){
            if(devices[i]>=unsigned(available)||std::find(devices,devices+i,devices[i])!=devices+i||
               owner_ends[i]<begin||owner_ends[i]>words)
                throw std::invalid_argument("invalid ternary pull device or interval");
            auto& r=ranks[i];r.device=int(devices[i]);r.begin=begin;r.words=owner_ends[i]-begin;
            begin=owner_ends[i];allocated[i]=0;
        }
        if(begin!=words)throw std::invalid_argument("ternary pull intervals do not cover domain");
        unsigned active=0;
        for(unsigned i=0;i<device_count;++i)active+=ranks[i].words!=0;
        // System-scope atomics also need native inter-device atomic support.
        // Ordinary remote reads alone cannot justify concurrent word updates.
        for(unsigned i=0;i<device_count;++i){
            auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
            for(unsigned j=0;j<device_count;++j){
                if(j==i||!ranks[j].words)continue;
                int access=0;CHECK(cudaDeviceCanAccessPeer(&access,r.device,ranks[j].device));
                if(!access)throw std::invalid_argument("ternary pull requires direct peer access");
                int atomic=0;CHECK(cudaDeviceGetP2PAttribute(&atomic,cudaDevP2PAttrNativeAtomicSupported,r.device,ranks[j].device));
                if(!atomic)throw std::invalid_argument("ternary pull requires native peer atomics");
                auto status=cudaDeviceEnablePeerAccess(ranks[j].device,0);
                if(status==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();
                else{CHECK(status);r.enabled.push_back(ranks[j].device);}
            }
        }
        for(unsigned i=0;i<device_count;++i){
            auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
            cudaDeviceProp prop{};CHECK(cudaGetDeviceProperties(&prop,r.device));
            if(prop.warpSize!=warp||!prop.unifiedAddressing)throw std::invalid_argument("ternary pull warp geometry unavailable");
            int blocks=0,threads=0;
            if(active>1)CHECK(cudaOccupancyMaxPotentialBlockSize(&blocks,&threads,step<cuda::thread_scope_system>,0,0));
            else CHECK(cudaOccupancyMaxPotentialBlockSize(&blocks,&threads,step<cuda::thread_scope_device>,0,0));
            if(blocks<=0||threads<warp||threads%warp)throw std::runtime_error("ternary pull no full-warp launch");
            r.blocks=blocks;r.threads=threads;
            CHECK(cudaOccupancyMaxPotentialBlockSize(&blocks,&threads,collect,0,0));
            if(blocks<=0||threads<=0)throw std::runtime_error("ternary pull no sample launch");
            r.collect_blocks=blocks;r.collect_threads=threads;
            if(r.words>SIZE_MAX/sizeof(uint32_t))throw std::overflow_error("ternary pull arena size");
            const size_t bytes=size_t(r.words)*sizeof(uint32_t);
            CHECK(cudaMalloc(&r.arena,bytes));CHECK(cudaMemset(r.arena,0,bytes));
            if(!rows.empty()){
                CHECK(cudaMalloc(&r.rows,rows.size()));
                CHECK(cudaMemcpy(r.rows,rows.data(),rows.size(),cudaMemcpyHostToDevice));
            }
            CHECK(cudaMalloc(&r.count,sizeof(Counter)));
            if(cap)CHECK(cudaMalloc(&r.sample,size_t(cap)*sizeof(uint64_t)));
            allocated[i]=bytes+rows.size()+sizeof(Counter)+uint64_t(cap)*sizeof(uint64_t);
            result->frontier_peak_bytes+=bytes;
            if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
            if(root_word>=r.begin&&root_word<r.begin+r.words)
                CHECK(cudaMemcpy(r.arena+root_word-r.begin,&root_code,sizeof(root_code),cudaMemcpyHostToDevice));
        }
        for(unsigned i=0;i<device_count;++i)if(ranks[i].words){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());}
        auto snapshot=[&](unsigned color,uint64_t* out,uint64_t expected){
            if(expected>cap)throw std::logic_error("ternary pull snapshot capacity");
            uint64_t pos=0;
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
                collect<<<r.collect_blocks,r.collect_threads>>>(color,domain,r.begin,r.words,r.arena,r.sample,r.count,cap);
                CHECK(cudaGetLastError());Counter got=0;
                CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));
                if(got>expected-pos)throw std::runtime_error("ternary pull sample count mismatch");
                if(got)CHECK(cudaMemcpy(out+pos,r.sample,got*sizeof(uint64_t),cudaMemcpyDeviceToHost));
                pos+=got;
            }
            if(pos!=expected)throw std::runtime_error("ternary pull sample count mismatch");
            if(pos)std::sort(out,out+pos);
        };
        unsigned color=1;uint64_t current=1;
        std::vector<uint64_t> previous_sample;
        uint32_t previous_count=UINT32_MAX;
        const auto start=Clock::now();
        while(true){
            if(!current||current>domain-result->states)throw std::runtime_error("ternary pull count exceeds domain");
            layers[result->layer_count++]=current;result->states+=current;
            if(result->states==domain||rows.empty()){
                if(current<=cap){snapshot(color,terminal_ids,current);result->terminal_count=uint32_t(current);}
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            if(result->layer_count==layer_capacity){result->status=MGBFS_TOPSPIN_LAYER_CAPACITY;break;}
            if(cancel&&cancel(context)){result->status=MGBFS_TOPSPIN_CANCELLED;break;}
            View source{};source.world=device_count;
            for(unsigned i=0;i<device_count;++i){source.words[i]=ranks[i].arena;source.ends[i]=owner_ends[i];}
            // Preserve the current sample until nonemptiness is known.
            if(current<=cap)snapshot(color,terminal_ids,current);
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
                if(active>1)step<cuda::thread_scope_system><<<r.blocks,r.threads>>>(chart,color,r.begin,r.words,r.rows,
                    unsigned(rows.size()/n),source,r.arena,r.count);
                else step<cuda::thread_scope_device><<<r.blocks,r.threads>>>(chart,color,r.begin,r.words,r.rows,
                    unsigned(rows.size()/n),source,r.arena,r.count);
                CHECK(cudaGetLastError());
            }
            uint64_t following=0;
            // Complete all peer reads before switching the meaning of the two colours.
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaDeviceSynchronize());Counter got=0;
                CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));following+=got;
            }
            if(!following){
                if(current<=cap)result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            previous_count=UINT32_MAX;previous_sample.clear();
            if(current<=cap){previous_sample.assign(terminal_ids,terminal_ids+current);previous_count=uint32_t(current);}
            current=following;color=3-color;
        }
        result->wall_ns=ns(start);
        return 0;
    }catch(const std::exception& e){if(error&&error_capacity)std::snprintf(error,error_capacity,"%s",e.what());return 1;}
}

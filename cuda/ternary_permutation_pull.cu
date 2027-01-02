#define MGBFS_TOPSPIN_BUILD
#include "ternary_permutation_pull.h"
#include "ternary_permutation_index.hpp"
#include "ternary_dihedral_index.hpp"
#include "ternary_previous_snapshot.hpp"
#include "low_bit_deadline.hpp"
#include "ternary_layer_cost.hpp"
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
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
struct Codec:Chart {
    mgbfs::ternary_dihedral::Chart dihedral{};
    bool use_dihedral=false;
};
template<bool Dihedral> struct StateTransition;
template<> struct StateTransition<false> {
    uint8_t lexical[max_degree]{};
    __device__ StateTransition(const Codec& codec,uint64_t id){decode(codec,id,lexical);}
    __device__ uint64_t next(const Codec& codec,const uint8_t* rows,unsigned,unsigned j){
        return encode(codec,lexical,rows+j*codec.n);
    }
};
template<> struct StateTransition<true> {
    mgbfs::ternary_dihedral::Transition orbit;
    __device__ StateTransition(const Codec& codec,uint64_t id):orbit(codec.dihedral,id){}
    __device__ uint64_t next(const Codec& codec,const uint8_t* rows,unsigned labels,unsigned j){
        const auto* info=reinterpret_cast<const mgbfs::ternary_dihedral::Move*>(rows+labels*codec.n);
        return orbit.neighbor(codec.dihedral,rows+j*codec.n,info[j]);
    }
};
struct View {
    uint32_t* words[max_ranks]{};
    uint64_t ends[max_ranks]{};
    uint32_t world=0,local_rank=0;
    template<cuda::thread_scope Scope,bool RemoteImmutable=false>
    __device__ bool contains(uint64_t index,unsigned current)const {
        uint64_t word=index/trits_per_word;
        uint32_t lo=0,hi=world;
        while(lo<hi){uint32_t m=(lo+hi)/2;if(word<ends[m])hi=m;else lo=m+1;}
        const uint64_t begin=lo?ends[lo-1]:0;
        // The *current* predicate is invariant throughout this launch.
        // Whole-word relaxed atomics prevent a concurrent read/write race.
        if constexpr(RemoteImmutable){
            // Only this owner is writing in this launch; all other
            // ranks, including already updated owners, are immutable.
            if(lo!=local_rank)return (words[lo][word-begin]/powers[index%trits_per_word])%3==current;
        }
        cuda::atomic_ref<uint32_t,Scope> a(words[lo][word-begin]);
        return (a.load(cuda::memory_order_relaxed)/powers[index%trits_per_word])%3==current;
    }
};
template<cuda::thread_scope Scope,bool RemoteImmutable=false,bool Dihedral=false>
__global__ void step(Codec chart,unsigned current,uint64_t begin,uint64_t words,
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
                StateTransition<Dihedral> state(chart,index);
                for(unsigned j=0;j<labels;++j){
                    const uint64_t neighbor=state.next(chart,rows,labels,j);
                    if(view.contains<Scope,RemoteImmutable>(neighbor,current)){next=true;break;}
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
// While old previous digits remain present, CAS neutral->previous is
// an exact first discovery. The old previous list is a separate witness;
// clear it only after all generation completes. List overflow never loses
// a vertex: membership and count have already been committed in the arena.
template<class Id,bool Dihedral=false>
__global__ void sparse_push(Codec chart,unsigned previous,uint32_t* arena,
    const uint8_t* rows,unsigned labels,Id* ring,uint64_t capacity,uint64_t head,
    uint64_t prev_count,uint64_t cur_count,Counter* next_count){
    uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    const uint64_t used=prev_count+cur_count,free=capacity-used;
    for(;i<cur_count;i+=stride){
        const uint64_t id=ring[(head+prev_count+i)%capacity];
        StateTransition<Dihedral> state(chart,id);
        for(unsigned j=0;j<labels;++j){
            const uint64_t target=state.next(chart,rows,labels,j);
            const uint32_t p=powers[target%trits_per_word];
            cuda::atomic_ref<uint32_t,cuda::thread_scope_device> a(arena[target/trits_per_word]);
            uint32_t old=a.load(cuda::memory_order_relaxed);
            while((old/p)%3==0){
                const uint32_t desired=old+previous*p;
                if(a.compare_exchange_weak(old,desired,cuda::memory_order_relaxed,cuda::memory_order_relaxed)){
                    const Counter slot=atomicAdd(next_count,Counter(1));
                    if(slot<free)ring[(head+used+slot)%capacity]=Id(target);
                    break;
                }
            }
        }
    }
}
// All ranks store the lists for vertices they actually own; an atomic
// first discovery appends to the target owner's disjoint next span.
struct SparseMeta {
    uint32_t* arena;
    void* ring;
    Counter* next_count;
    uint64_t end,capacity,head,used;
};
static_assert(sizeof(SparseMeta)==56);
// A disabled destination has used==UINT64_MAX. The source still emits each
// actual label once; pull owns all writes for disabled destinations.
template<class Id>
__device__ void sparse_discover_owned(uint64_t target,unsigned previous,
    const SparseMeta* owners,unsigned world){
    const uint64_t word=target/trits_per_word;
    unsigned lo=0,hi=world;
    while(lo<hi){unsigned m=(lo+hi)/2;if(word<owners[m].end)hi=m;else lo=m+1;}
    const auto& dst=owners[lo];
    if(dst.used==UINT64_MAX)return;
    const uint64_t begin=lo?owners[lo-1].end:0;
    const uint32_t p=powers[target%trits_per_word];
    cuda::atomic_ref<uint32_t,cuda::thread_scope_system> a(dst.arena[word-begin]);
    uint32_t old=a.load(cuda::memory_order_relaxed);
    while((old/p)%3==0){
        if(a.compare_exchange_weak(old,old+previous*p,cuda::memory_order_relaxed,cuda::memory_order_relaxed)){
            cuda::atomic_ref<Counter,cuda::thread_scope_system> c(*dst.next_count);
            const Counter slot=c.fetch_add(1,cuda::memory_order_relaxed);
            if(slot<dst.capacity-dst.used){
                auto* list=static_cast<Id*>(dst.ring);
                cuda::atomic_ref<Id,cuda::thread_scope_system> entry(list[(dst.head+dst.used+slot)%dst.capacity]);
                entry.store(Id(target),cuda::memory_order_relaxed);
            }
            break;
        }
    }
}
template<class Id,bool Dihedral=false>
__global__ void sparse_push_owned(Codec chart,unsigned previous,const uint8_t* rows,unsigned labels,
    Id* ring,uint64_t capacity,uint64_t head,uint64_t prev_count,uint64_t cur_count,
    const SparseMeta* owners,unsigned world){
    uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;i<cur_count;i+=stride){
        cuda::atomic_ref<Id,cuda::thread_scope_system> source_entry(ring[(head+prev_count+i)%capacity]);
        const uint64_t source=source_entry.load(cuda::memory_order_relaxed);
        StateTransition<Dihedral> state(chart,source);
        for(unsigned j=0;j<labels;++j)
            sparse_discover_owned<Id>(state.next(chart,rows,labels,j),previous,owners,world);
    }
}
// No ring is required for an invalid source owner. Its current predicate
// is invariant even if other owners concurrently discover in its words.
template<class Id,bool Dihedral=false>
__global__ void sparse_push_scan_owned(Codec chart,unsigned current,const uint8_t* rows,unsigned labels,
    uint32_t* arena,uint64_t begin,uint64_t words,const SparseMeta* owners,unsigned world){
    uint64_t word=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;word<words;word+=stride){
        cuda::atomic_ref<uint32_t,cuda::thread_scope_system> a(arena[word]);
        uint32_t code=a.load(cuda::memory_order_relaxed);
        for(unsigned lane=0;lane<trits_per_word;++lane){
            const uint64_t id=(begin+word)*trits_per_word+lane;
            if(id>=chart.domain)break;
            const unsigned trit=code%3;code/=3;
            if(trit!=current)continue;
            StateTransition<Dihedral> state(chart,id);
            for(unsigned j=0;j<labels;++j)
                sparse_discover_owned<Id>(state.next(chart,rows,labels,j),3-current,owners,world);
        }
    }
}
template<class Id>
__global__ void sparse_clear(unsigned previous,uint32_t* arena,const Id* ring,
    uint64_t capacity,uint64_t head,uint64_t prev_count,uint64_t begin,Counter* errors){
    uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;i<prev_count;i+=stride){
        uint64_t id=ring[(head+i)%capacity];const uint32_t p=powers[id%trits_per_word];
        cuda::atomic_ref<uint32_t,cuda::thread_scope_device> a(arena[id/trits_per_word-begin]);
        uint32_t old=a.load(cuda::memory_order_relaxed);
        while(true){
            if((old/p)%3!=previous){atomicAdd(errors,Counter(1));break;}
            if(a.compare_exchange_weak(old,old-previous*p,cuda::memory_order_relaxed,cuda::memory_order_relaxed))break;
        }
    }
}
template<class Id>
__global__ void sparse_rebuild(unsigned current,uint64_t domain,const uint32_t* arena,
    uint64_t begin,uint64_t words,Id* ring,uint64_t prev_count,uint64_t cur_count,Counter* counts){
    uint64_t word=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;word<words;word+=stride){
        uint32_t code=arena[word];
        for(unsigned lane=0;lane<trits_per_word;++lane){
            const uint64_t id=(begin+word)*trits_per_word+lane;
            if(id>=domain)break;
            const unsigned trit=code%3;code/=3;
            if(!trit)continue;
            const unsigned list=trit==current?1:0;
            const Counter slot=atomicAdd(counts+list,Counter(1));
            if(slot<(list?cur_count:prev_count))ring[(list?prev_count:0)+slot]=Id(id);
        }
    }
}
// Previous-only compressed snapshot. A warp owns a contiguous interval
// of arena words; its prefix ordinal is derived from exact local counts.
using SnapshotGeometry=mgbfs::ternary_snapshot::Geometry;
__device__ uint32_t old_mask(uint32_t code,unsigned previous,uint64_t word,uint64_t domain){
    uint32_t mask=0;
    for(unsigned lane=0;lane<trits_per_word&&word*trits_per_word+lane<domain;++lane){
        if(code%3==previous)mask|=1u<<lane;
        code/=3;
    }
    return mask;
}
__device__ uint32_t warp_inclusive(uint32_t v){
    unsigned lane=threadIdx.x%warp;
    for(unsigned offset=1;offset<warp;offset*=2){
        auto other=__shfl_up_sync(0xffffffffu,v,offset);
        if(lane>=offset)v+=other;
    }
    return v;
}
__global__ void snapshot_count(SnapshotGeometry g,unsigned previous,const uint32_t* arena,
    uint64_t words,uint64_t* offsets){
    using namespace mgbfs::ternary_snapshot;
    const uint64_t tile=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const unsigned lane=threadIdx.x%warp;
    if(tile>=g.tiles)return;
    const uint64_t begin=partition(words,g.tiles,tile),end=partition(words,g.tiles,tile+1);
    uint64_t count=0;
    for(uint64_t w=begin+lane;w<end;w+=warp)
        count+=__popc(old_mask(arena[w],previous,w,g.domain));
    for(unsigned offset=warp/2;offset;offset/=2)
        count+=__shfl_down_sync(0xffffffffu,count,offset);
    if(!lane)offsets[tile+1]=count;
}
__device__ void snapshot_write_low(uint32_t* low,uint64_t ordinal,unsigned bits,uint64_t value){
    uint64_t position=ordinal*bits;unsigned remain=bits;
    while(remain){
        const unsigned offset=position%32,take=min(remain,32-offset);
        const uint32_t part=uint32_t(value&((uint64_t{1}<<take)-1));
        if(part)atomicOr(low+position/32,part<<offset);
        remain-=take;position+=take;value>>=take;
    }
}
__device__ uint64_t snapshot_read_low(const uint32_t* low,uint64_t ordinal,unsigned bits){
    uint64_t position=ordinal*bits,value=0;unsigned remain=bits,shift=0;
    while(remain){
        const unsigned offset=position%32,take=min(remain,32-offset);
        const uint64_t part=(low[position/32]>>offset)&((uint64_t{1}<<take)-1);
        value|=part<<shift;remain-=take;position+=take;shift+=take;
    }
    return value;
}
__global__ void snapshot_encode(SnapshotGeometry g,unsigned previous,const uint32_t* arena,
    uint64_t words,const uint64_t* offsets,uint32_t* low,uint32_t* high,Counter* errors){
    using namespace mgbfs::ternary_snapshot;
    const uint64_t tile=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const unsigned lane=threadIdx.x%warp;
    if(tile>=g.tiles)return;
    const uint64_t begin=partition(words,g.tiles,tile),end=partition(words,g.tiles,tile+1);
    uint64_t running=offsets[tile];
    for(uint64_t base=begin;base<end;base+=warp){
        const uint64_t word=base+lane;
        uint32_t mask=word<end?old_mask(arena[word],previous,word,g.domain):0;
        const unsigned count=__popc(mask),inclusive=warp_inclusive(count);
        uint64_t ordinal=running+inclusive-count;
        while(mask){
            const unsigned bit=__ffs(mask)-1;mask&=mask-1;
            const uint64_t id=word*trits_per_word+bit;
            if(ordinal>=g.count){atomicAdd(errors,Counter(1));break;}
            snapshot_write_low(low,ordinal,g.low_bits,id);
            const uint64_t pos=high_boundary(id,ordinal,g.low_bits);
            atomicOr(high+pos/32,1u<<(pos%32));++ordinal;
        }
        running+=__shfl_sync(0xffffffffu,inclusive,warp-1);
    }
    if(lane==0&&running!=offsets[tile+1])atomicAdd(errors,Counter(1));
}
__global__ void snapshot_clear(SnapshotGeometry g,unsigned previous,uint32_t* arena,
    uint64_t words,const uint64_t* offsets,const uint32_t* low,const uint32_t* high,Counter* errors){
    using namespace mgbfs::ternary_snapshot;
    const uint64_t tile=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const unsigned lane=threadIdx.x%warp;
    if(tile>=g.tiles)return;
    const uint64_t start=local_boundary(partition(words,g.tiles,tile),g.domain,trits_per_word),
        end=local_boundary(partition(words,g.tiles,tile+1),g.domain,trits_per_word);
    const uint64_t a=high_boundary(start,offsets[tile],g.low_bits),
        b=high_boundary(end,offsets[tile+1],g.low_bits);
    uint64_t running=offsets[tile];
    if(a<b)for(uint64_t base=a/32;base<ceil_words(b);base+=warp){
        const uint64_t word=base+lane;
        uint32_t mask=word<ceil_words(b)?high[word]:0;
        if(word==a/32)mask&=UINT32_MAX<<(a%32);
        if(b%32&&word==b/32)mask&=(1u<<(b%32))-1;
        const unsigned count=__popc(mask),inclusive=warp_inclusive(count);
        uint64_t ordinal=running+inclusive-count;
        while(mask){
            const unsigned bit=__ffs(mask)-1;mask&=mask-1;
            const uint64_t pos=word*32+bit;
            if(ordinal>=offsets[tile+1]||pos<ordinal){atomicAdd(errors,Counter(1));++ordinal;continue;}
            const uint64_t id=restore(pos,ordinal,snapshot_read_low(low,ordinal,g.low_bits),g.low_bits);
            ++ordinal;
            if(id<start||id>=end){atomicAdd(errors,Counter(1));continue;}
            const uint32_t p=powers[id%trits_per_word];
            cuda::atomic_ref<uint32_t,cuda::thread_scope_device> digit(arena[id/trits_per_word]);
            uint32_t old=digit.load(cuda::memory_order_relaxed);
            while(true){
                if((old/p)%3!=previous){atomicAdd(errors,Counter(1));break;}
                if(digit.compare_exchange_weak(old,old-previous*p,cuda::memory_order_relaxed,cuda::memory_order_relaxed))break;
            }
        }
        running+=__shfl_sync(0xffffffffu,inclusive,warp-1);
    }
    if(lane==0&&running!=offsets[tile+1])atomicAdd(errors,Counter(1));
}
// Independent chunk streams remove the global count/prefix read.  Each
// warp retains exactly one chunk of old-color masks in shared memory.
using ChunkGeometry=mgbfs::ternary_snapshot::ChunkGeometry;
using SnapshotChunk=mgbfs::ternary_snapshot::Chunk;
__global__ void snapshot_chunk_encode(ChunkGeometry g,unsigned previous,const uint32_t* arena,
    uint64_t words,Counter* header,SnapshotChunk* descriptors,uint32_t* payload,Counter* errors){
    using namespace mgbfs::ternary_snapshot;
    extern __shared__ uint32_t masks[];
    const unsigned lane=threadIdx.x%warp,local_warp=threadIdx.x/warp;
    uint32_t* my_masks=masks+uint64_t(local_warp)*g.chunk_words;
    uint64_t chunk=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x/warp;
    for(;chunk<g.chunks;chunk+=stride){
        const uint64_t begin=chunk*g.chunk_words,end=min(words,begin+g.chunk_words);
        const uint64_t start=local_boundary(begin,g.domain,trits_per_word),
            stop=local_boundary(end,g.domain,trits_per_word);
        uint64_t local_count=0;
        for(uint64_t w=begin+lane;w<end;w+=warp){
            auto mask=old_mask(arena[w],previous,w,g.domain);
            my_masks[w-begin]=mask;local_count+=__popc(mask);
        }
        for(unsigned offset=warp/2;offset;offset/=2)
            local_count+=__shfl_down_sync(0xffffffffu,local_count,offset);
        const uint64_t count=__shfl_sync(0xffffffffu,local_count,0);
        uint64_t at=0;
        const uint64_t length=chunk_payload_words(stop-start,count,g.low_bits);
        if(!lane){
            if(count)atomicAdd(header+1,Counter(count));
            at=length?atomicAdd(header,Counter(length)):0;
            descriptors[chunk]={at,count};
            if(at>g.payload_words||length>g.payload_words-at)atomicAdd(errors,Counter(1));
        }
        at=__shfl_sync(0xffffffffu,at,0);
        if(!count||at>g.payload_words||length>g.payload_words-at){__syncwarp();continue;}
        auto* low=payload+at;auto* high=low+ceil_words(count*g.low_bits);
        for(uint64_t w=lane;w<length;w+=warp)low[w]=0;
        __syncwarp();
        uint64_t running=0;
        for(uint64_t base=begin;base<end;base+=warp){
            const uint64_t word=base+lane;
            uint32_t mask=word<end?my_masks[word-begin]:0;
            const unsigned k=__popc(mask),inclusive=warp_inclusive(k);
            uint64_t ordinal=running+inclusive-k;
            while(mask){
                const unsigned bit=__ffs(mask)-1;mask&=mask-1;
                const uint64_t id=(word-begin)*trits_per_word+bit;
                if(ordinal>=count){atomicAdd(errors,Counter(1));break;}
                snapshot_write_low(low,ordinal,g.low_bits,id);
                const uint64_t pos=high_boundary(id,ordinal,g.low_bits);
                atomicOr(high+pos/32,1u<<(pos%32));++ordinal;
            }
            running+=__shfl_sync(0xffffffffu,inclusive,warp-1);
        }
        if(!lane&&running!=count)atomicAdd(errors,Counter(1));
        __syncwarp();
    }
}
__global__ void snapshot_chunk_clear(ChunkGeometry g,unsigned previous,uint32_t* arena,
    uint64_t words,const SnapshotChunk* descriptors,const uint32_t* payload,Counter* errors){
    using namespace mgbfs::ternary_snapshot;
    uint64_t chunk=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const unsigned lane=threadIdx.x%warp;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x/warp;
    for(;chunk<g.chunks;chunk+=stride){
        const auto descriptor=descriptors[chunk];const uint64_t count=descriptor.count;
        if(!count)continue;
        const uint64_t begin=chunk*g.chunk_words,end=min(words,begin+g.chunk_words);
        const uint64_t start=local_boundary(begin,g.domain,trits_per_word),
            stop=local_boundary(end,g.domain,trits_per_word);
        const auto length=chunk_payload_words(stop-start,count,g.low_bits);
        if(descriptor.offset>g.payload_words||length>g.payload_words-descriptor.offset){
            if(!lane)atomicAdd(errors,Counter(1));continue;
        }
        const auto* low=payload+descriptor.offset;const auto* high=low+ceil_words(count*g.low_bits);
        const uint64_t highs=((stop-start)>>g.low_bits)+count;
        uint64_t running=0;
        for(uint64_t base=0;base<ceil_words(highs);base+=warp){
            const uint64_t word=base+lane;
            uint32_t mask=word<ceil_words(highs)?high[word]:0;
            if(highs%32&&word==highs/32)mask&=(1u<<(highs%32))-1;
            const unsigned k=__popc(mask),inclusive=warp_inclusive(k);
            uint64_t ordinal=running+inclusive-k;
            while(mask){
                const unsigned bit=__ffs(mask)-1;mask&=mask-1;
                const uint64_t pos=word*32+bit;
                if(ordinal>=count||pos<ordinal){atomicAdd(errors,Counter(1));++ordinal;continue;}
                const uint64_t id=start+restore(pos,ordinal,snapshot_read_low(low,ordinal,g.low_bits),g.low_bits);
                ++ordinal;
                if(id<start||id>=stop){atomicAdd(errors,Counter(1));continue;}
                const uint32_t p=powers[id%trits_per_word];
                cuda::atomic_ref<uint32_t,cuda::thread_scope_device> digit(arena[id/trits_per_word]);
                uint32_t old=digit.load(cuda::memory_order_relaxed);
                while(true){
                    if((old/p)%3!=previous){atomicAdd(errors,Counter(1));break;}
                    if(digit.compare_exchange_weak(old,old-previous*p,cuda::memory_order_relaxed,cuda::memory_order_relaxed))break;
                }
            }
            running+=__shfl_sync(0xffffffffu,inclusive,warp-1);
        }
        if(!lane&&running!=count)atomicAdd(errors,Counter(1));
    }
}
// Single-owner scan with no metadata and no next list; the previous-only
// snapshot is immutable and must not share a next-list append.
template<bool Dihedral=false>
__global__ void snapshot_push_local(Codec chart,unsigned current,const uint8_t* rows,unsigned labels,
    uint32_t* arena,uint64_t begin,uint64_t words,Counter* count){
    uint64_t word=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(;word<words;word+=stride){
        cuda::atomic_ref<uint32_t,cuda::thread_scope_device> source(arena[word]);
        uint32_t mask=old_mask(source.load(cuda::memory_order_relaxed),current,begin+word,chart.domain);
        while(mask){
            const unsigned lane=__ffs(mask)-1;mask&=mask-1;
            StateTransition<Dihedral> state(chart,(begin+word)*trits_per_word+lane);
            for(unsigned j=0;j<labels;++j){
                const uint64_t target=state.next(chart,rows,labels,j);
                const uint32_t p=powers[target%trits_per_word];
                cuda::atomic_ref<uint32_t,cuda::thread_scope_device> dst(arena[target/trits_per_word-begin]);
                uint32_t old=dst.load(cuda::memory_order_relaxed);
                while((old/p)%3==0){
                    if(dst.compare_exchange_weak(old,old+(3-current)*p,cuda::memory_order_relaxed,cuda::memory_order_relaxed)){
                        atomicAdd(count,Counter(1));break;
                    }
                }
            }
        }
    }
}
struct Sparse {
    void* ring=nullptr;
    Counter* counts=nullptr;
    SparseMeta* metadata=nullptr;
    uint64_t capacity=0,head=0;
    bool wide=false,valid=false;
    int push_blocks=0,push_threads=0,clear_blocks=0,clear_threads=0,rebuild_blocks=0,rebuild_threads=0;
    ~Sparse(){if(ring)cudaFree(ring);if(counts)cudaFree(counts);if(metadata)cudaFree(metadata);}
    uint64_t bytes(unsigned world)const{return capacity*(wide?8:4)+(capacity?2*sizeof(Counter):0)+
        (metadata?uint64_t(world)*sizeof(SparseMeta):0);}
};
void accumulate(uint64_t& present,uint64_t value){
    present=value>UINT64_MAX-present?UINT64_MAX:present+value;
}
struct ChunkLaunch {
    ChunkGeometry geometry{};
    int blocks=0,threads=0;
    size_t shared=0;
};
bool choose_chunk_launch(const SnapshotGeometry& g,uint64_t words,uint64_t budget,
    int max_threads,size_t shared_per_block,int sms,ChunkLaunch& result){
    using namespace mgbfs::ternary_snapshot;
    const auto least=min_chunk_words(g,words,budget);
    if(!least||least>shared_per_block/sizeof(uint32_t)||sms<=0)return false;
    unsigned best_warps=0;int chosen_blocks=0,chosen_threads=0;
    uint64_t largest=0;
    for(int warps=1;warps<=max_threads/int(warp);++warps){
        const uint64_t max_words=std::min<uint64_t>(words,shared_per_block/(sizeof(uint32_t)*warps));
        if(least>max_words)continue;
        int active=0;
        auto status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,snapshot_chunk_encode,
            warps*warp,size_t(least)*warps*sizeof(uint32_t));
        if(status!=cudaSuccess){cudaGetLastError();continue;}
        if(active<=0||unsigned(active*warps)<best_warps)continue;
        // Maximize resident warps, then reduce chunk reservations while
        // maintaining that actual occupancy. No assumed transfer rate.
        uint64_t lo=least,hi=max_words;
        while(lo<hi){
            uint64_t mid=lo+(hi-lo+1)/2;int got=0;
            status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&got,snapshot_chunk_encode,
                warps*warp,size_t(mid)*warps*sizeof(uint32_t));
            if(status==cudaSuccess&&got>=active)lo=mid;
            else{if(status!=cudaSuccess)cudaGetLastError();hi=mid-1;}
        }
        if(unsigned(active*warps)>best_warps||lo>largest){
            best_warps=active*warps;chosen_blocks=active;chosen_threads=warps*warp;largest=lo;
        }
    }
    ChunkGeometry geometry{};
    if(!best_warps||!chunk_geometry(g,words,largest,budget,geometry)||chosen_blocks>INT_MAX/sms)return false;
    result.geometry=geometry;result.blocks=chosen_blocks*sms;result.threads=chosen_threads;
    result.shared=size_t(largest)*(chosen_threads/warp)*sizeof(uint32_t);
    return true;
}
struct Rank {
    int device=-1;
    uint64_t begin=0,words=0,prev_count=0,cur_count=0,following=0;
    uint32_t* arena=nullptr;
    uint8_t* rows=nullptr;
    Counter* count=nullptr;
    uint64_t* sample=nullptr;
    unsigned blocks=0,threads=0,collect_blocks=0,collect_threads=0;
    int scan_blocks=0,scan_threads=0;
    int snapshot_count_blocks=0,snapshot_count_threads=0,snapshot_encode_blocks=0,snapshot_encode_threads=0,
        snapshot_clear_blocks=0,snapshot_clear_threads=0;
    uint64_t snapshot_tiles=0;
    int snapshot_chunk_clear_blocks=0,snapshot_chunk_clear_threads=0,max_threads=0,sms=0;
    size_t shared_per_block=0;
    std::vector<int> enabled;
    mgbfs::low_bit_deadline::Meter meter,sample_meter;
    Sparse sparse;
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
extern "C" uint32_t mgbfs_ternary_permutation_peer_modes_v1(void){return 1;}
extern "C" int mgbfs_ternary_permutation_probe_peer_modes_v1(
    const uint32_t* devices,uint32_t world,uint32_t* matrix){
    if(!devices||!matrix||!world||world>max_ranks)return 1;
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess)return 1;
    for(unsigned i=0;i<world;++i){
        if(devices[i]>=unsigned(count)||std::find(devices,devices+i,devices[i])!=devices+i)return 1;
        for(unsigned j=0;j<world;++j){
            if(devices[j]>=unsigned(count))return 1;
            if(i==j){matrix[i*world+j]=3;continue;}
            int access=0,atomic=0;
            if(cudaDeviceCanAccessPeer(&access,devices[i],devices[j])!=cudaSuccess)return 1;
            if(access&&cudaDeviceGetP2PAttribute(&atomic,cudaDevP2PAttrNativeAtomicSupported,
                devices[i],devices[j])!=cudaSuccess){cudaGetLastError();atomic=0;}
            matrix[i*world+j]=access?(atomic?3:1):0;
        }
    }
    return 0;
}
static int traverse_ternary(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,const uint32_t* devices,
    uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* penultimate_ids,uint64_t* terminal_ids,
    uint32_t cap,MgbfsTopspinResultV1* result,int (*cancel)(void*),
    void* context,char* error,size_t error_capacity,uint64_t* allocated,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,uint64_t* statistics,
    bool allow_serial,uint32_t* actual_mode,bool use_dihedral,uint32_t* actual_local,bool allow_mixed=false,bool allow_snapshot=false,bool allow_chunk=false,
    uint64_t* commits=nullptr,uint32_t* modes=nullptr,uint64_t budget_ns=UINT64_MAX,uint32_t* scan_stop=nullptr,
    uint64_t* costs=nullptr){
    mgbfs::low_bit_deadline::Budget budget(budget_ns);
    if(scan_stop)*scan_stop=0;
    if(error&&error_capacity)error[0]=0;
    try{
        if(!result||!devices||!owner_ends||!layers||!layer_capacity||!allocated||
           !device_count||device_count>max_ranks||(cap&&(!penultimate_ids||!terminal_ids)))
            throw std::invalid_argument("invalid ternary pull buffers");
        *result={};result->terminal_count=result->penultimate_count=UINT32_MAX;
        if(actual_entries)std::fill_n(actual_entries,device_count,uint64_t{0});
        if(statistics)std::fill_n(statistics,allow_chunk?9:allow_snapshot?8:allow_mixed?7:6,uint64_t{0});
        if(actual_mode)*actual_mode=0;
        if(actual_local)*actual_local=0;
        auto rows=verify_rows(n,moves,move_count);
        if(!tokens)throw std::invalid_argument("ternary pull requires root tokens");
        Codec chart{};chart.n=n;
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
        std::vector<mgbfs::ternary_dihedral::Move> info;
        if(use_dihedral){
            auto& d=chart.dihedral;d.n=n;d.labels=chart.labels;
            if(n>mgbfs::ternary_dihedral::degree_limit)throw std::invalid_argument("ternary dihedral degree");
            std::copy_n(chart.counts,chart.labels,d.counts);
            if(!mgbfs::ternary_dihedral::initialize(d)||d.domain!=chart.domain)
                throw std::invalid_argument("ternary dihedral free-anchor chart");
            // Internal unlabelled traversal may test cheaper local actions
            // first. No original nonidentity action is removed or synthesized.
            std::vector<uint8_t> ordered;
            for(unsigned pass=0;pass<2;++pass){
                for(unsigned j=0;j<rows.size()/n;++j){
                    auto m=mgbfs::ternary_dihedral::classify(n,rows.data()+j*n);
                    if(bool(m.kind)!=(pass==0))continue;
                    ordered.insert(ordered.end(),rows.begin()+j*n,rows.begin()+(j+1)*n);
                    info.push_back(m);
                }
            }
            if(info.empty()||!info.front().kind)throw std::invalid_argument("ternary dihedral local actions missing");
            if(actual_local)*actual_local=unsigned(std::count_if(info.begin(),info.end(),[](auto m){return m.kind!=0;}));
            rows.swap(ordered);chart.use_dihedral=true;
        }
        const uint64_t domain=chart.domain,words=(domain+trits_per_word-1)/trits_per_word;
        const uint64_t root_id=chart.use_dihedral?mgbfs::ternary_dihedral::encode(chart.dihedral,root):encode(chart,root,nullptr);
        const uint64_t root_word=root_id/trits_per_word;
        const size_t row_bytes=rows.size()+info.size()*sizeof(mgbfs::ternary_dihedral::Move);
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
        // Without native peer atomics, a serialized owner sweep avoids
        // every concurrent remote read/write conflict, not just the CAS.
        bool all_atomic=true;
        for(unsigned i=0;i<device_count;++i){
            auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
            for(unsigned j=0;j<device_count;++j){
                if(j==i||!ranks[j].words)continue;
                int access=0;CHECK(cudaDeviceCanAccessPeer(&access,r.device,ranks[j].device));
                if(!access)throw std::invalid_argument("ternary pull requires direct peer access");
                int atomic=0;auto atomic_status=cudaDeviceGetP2PAttribute(&atomic,cudaDevP2PAttrNativeAtomicSupported,r.device,ranks[j].device);
                if(atomic_status!=cudaSuccess){
                    if(!allow_serial)CHECK(atomic_status);
                    cudaGetLastError();atomic=0;
                }
                if(!atomic&&!allow_serial)throw std::invalid_argument("ternary pull requires native peer atomics");
                all_atomic&=atomic!=0;
                auto status=cudaDeviceEnablePeerAccess(ranks[j].device,0);
                if(status==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();
                else{CHECK(status);r.enabled.push_back(ranks[j].device);}
            }
        }
        const bool serial=active>1&&!all_atomic;
        if(actual_mode)*actual_mode=active==1?1:serial?3:2;
        for(unsigned i=0;i<device_count;++i){
            auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
            cudaDeviceProp prop{};CHECK(cudaGetDeviceProperties(&prop,r.device));
            r.max_threads=prop.maxThreadsPerBlock;r.sms=prop.multiProcessorCount;
            r.shared_per_block=prop.sharedMemPerBlock;
            if(prop.warpSize!=warp||!prop.unifiedAddressing)throw std::invalid_argument("ternary pull warp geometry unavailable");
            int blocks=0,threads=0;
            if(chart.use_dihedral){
                if(serial)CHECK(cudaOccupancyMaxPotentialBlockSize(&blocks,&threads,(step<cuda::thread_scope_device,true,true>),0,0));
                else if(active>1)CHECK(cudaOccupancyMaxPotentialBlockSize(&blocks,&threads,(step<cuda::thread_scope_system,false,true>),0,0));
                else CHECK(cudaOccupancyMaxPotentialBlockSize(&blocks,&threads,(step<cuda::thread_scope_device,false,true>),0,0));
            }else if(serial)CHECK(cudaOccupancyMaxPotentialBlockSize(&blocks,&threads,(step<cuda::thread_scope_device,true>),0,0));
            else if(active>1)CHECK(cudaOccupancyMaxPotentialBlockSize(&blocks,&threads,step<cuda::thread_scope_system>,0,0));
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
                CHECK(cudaMalloc(&r.rows,row_bytes));
                CHECK(cudaMemcpy(r.rows,rows.data(),rows.size(),cudaMemcpyHostToDevice));
                if(!info.empty())CHECK(cudaMemcpy(r.rows+rows.size(),info.data(),info.size()*sizeof(info[0]),cudaMemcpyHostToDevice));
            }
            CHECK(cudaMalloc(&r.count,sizeof(Counter)));
            if(cap)CHECK(cudaMalloc(&r.sample,size_t(cap)*sizeof(uint64_t)));
            allocated[i]=bytes+row_bytes+sizeof(Counter)+uint64_t(cap)*sizeof(uint64_t);
            result->frontier_peak_bytes+=bytes;
            if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
            if(root_word>=r.begin&&root_word<r.begin+r.words){
                CHECK(cudaMemcpy(r.arena+root_word-r.begin,&root_code,sizeof(root_code),cudaMemcpyHostToDevice));
                r.cur_count=1;
            }
        }
        for(unsigned i=0;i<device_count;++i)if(ranks[i].words){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());}
        bool any_sparse=false,lists_valid=true;
        const bool wide=domain>uint64_t(UINT32_MAX)+1;
        const uint64_t id_bytes=wide?8:4;
        const uint64_t metadata_bytes=active>1?uint64_t(device_count)*sizeof(SparseMeta):0;
        // Finite cooperative scans intentionally avoid unbounded sparse
        // generation/snapshot stages until their own chunk clocks exist.
        if(requested_entries&&scratch_headroom&&!serial&&!budget.finite()){
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words||!requested_entries[i])continue;
                auto& sp=r.sparse;CHECK(cudaSetDevice(r.device));sp.wide=wide;
                const uint64_t owned=std::min(domain,(r.begin+r.words)*trits_per_word)-r.begin*trits_per_word;
                const uint64_t entry_limit=std::min(owned,requested_entries[i]);
                size_t free=0,total=0;CHECK(cudaMemGetInfo(&free,&total));
                const uint64_t usable=free>scratch_headroom[i]?free-scratch_headroom[i]:0;
                const uint64_t fixed=2*sizeof(Counter)+metadata_bytes;
                sp.capacity=std::min(entry_limit,usable>=fixed?(usable-fixed)/id_bytes:0);
                if(!sp.capacity)continue;
                auto optional=[&](cudaError_t status){
                    if(status==cudaErrorMemoryAllocation){cudaGetLastError();return false;}
                    CHECK(status);return true;
                };
                bool storage=optional(cudaMalloc(&sp.ring,size_t(sp.capacity)*id_bytes))&&
                    optional(cudaMalloc(&sp.counts,2*sizeof(Counter)))&&
                    (!metadata_bytes||optional(cudaMalloc(&sp.metadata,metadata_bytes)));
                bool shape=false;
                if(storage&&wide){
                    shape=(chart.use_dihedral?
                        (active>1?cudaOccupancyMaxPotentialBlockSize(&sp.push_blocks,&sp.push_threads,sparse_push_owned<uint64_t,true>,0,0):
                         cudaOccupancyMaxPotentialBlockSize(&sp.push_blocks,&sp.push_threads,sparse_push<uint64_t,true>,0,0)):
                        (active>1?cudaOccupancyMaxPotentialBlockSize(&sp.push_blocks,&sp.push_threads,sparse_push_owned<uint64_t>,0,0):
                         cudaOccupancyMaxPotentialBlockSize(&sp.push_blocks,&sp.push_threads,sparse_push<uint64_t>,0,0)))==cudaSuccess&&
                        cudaOccupancyMaxPotentialBlockSize(&sp.clear_blocks,&sp.clear_threads,sparse_clear<uint64_t>,0,0)==cudaSuccess&&
                        cudaOccupancyMaxPotentialBlockSize(&sp.rebuild_blocks,&sp.rebuild_threads,sparse_rebuild<uint64_t>,0,0)==cudaSuccess;
                }else if(storage){
                    shape=(chart.use_dihedral?
                        (active>1?cudaOccupancyMaxPotentialBlockSize(&sp.push_blocks,&sp.push_threads,sparse_push_owned<uint32_t,true>,0,0):
                         cudaOccupancyMaxPotentialBlockSize(&sp.push_blocks,&sp.push_threads,sparse_push<uint32_t,true>,0,0)):
                        (active>1?cudaOccupancyMaxPotentialBlockSize(&sp.push_blocks,&sp.push_threads,sparse_push_owned<uint32_t>,0,0):
                         cudaOccupancyMaxPotentialBlockSize(&sp.push_blocks,&sp.push_threads,sparse_push<uint32_t>,0,0)))==cudaSuccess&&
                        cudaOccupancyMaxPotentialBlockSize(&sp.clear_blocks,&sp.clear_threads,sparse_clear<uint32_t>,0,0)==cudaSuccess&&
                        cudaOccupancyMaxPotentialBlockSize(&sp.rebuild_blocks,&sp.rebuild_threads,sparse_rebuild<uint32_t>,0,0)==cudaSuccess;
                }
                shape=shape&&sp.push_blocks>0&&sp.push_threads>0&&sp.clear_blocks>0&&sp.clear_threads>0&&
                      sp.rebuild_blocks>0&&sp.rebuild_threads>0;
                if(!shape){
                    cudaGetLastError();
                    if(sp.ring)CHECK(cudaFree(sp.ring));if(sp.counts)CHECK(cudaFree(sp.counts));
                    if(sp.metadata)CHECK(cudaFree(sp.metadata));
                    sp.ring=nullptr;sp.counts=nullptr;sp.metadata=nullptr;sp.capacity=0;
                    continue;
                }
                if(r.cur_count){
                    if(wide)CHECK(cudaMemcpy(sp.ring,&root_id,sizeof(uint64_t),cudaMemcpyHostToDevice));
                    else{uint32_t id=uint32_t(root_id);CHECK(cudaMemcpy(sp.ring,&id,sizeof(id),cudaMemcpyHostToDevice));}
                }
                any_sparse=true;
                allocated[i]+=sp.bytes(device_count);
                result->frontier_peak_bytes+=sp.bytes(device_count);
                if(i<2)result->allocated_bytes[i]=result->sampled_used_bytes[i]=allocated[i];
                if(actual_entries)actual_entries[i]=sp.capacity;
            }
        }
        for(unsigned i=0;i<device_count;++i){
            auto& r=ranks[i];r.sparse.valid=r.cur_count<=r.sparse.capacity;
            lists_valid&=r.sparse.valid;
            if((active>1||allow_snapshot)&&any_sparse&&r.words){
                CHECK(cudaSetDevice(r.device));
                auto status=active==1?
                    (chart.use_dihedral?cudaOccupancyMaxPotentialBlockSize(&r.scan_blocks,&r.scan_threads,snapshot_push_local<true>,0,0):
                     cudaOccupancyMaxPotentialBlockSize(&r.scan_blocks,&r.scan_threads,snapshot_push_local<false>,0,0)):
                    wide?
                    (chart.use_dihedral?cudaOccupancyMaxPotentialBlockSize(&r.scan_blocks,&r.scan_threads,sparse_push_scan_owned<uint64_t,true>,0,0):
                     cudaOccupancyMaxPotentialBlockSize(&r.scan_blocks,&r.scan_threads,sparse_push_scan_owned<uint64_t>,0,0)):
                    (chart.use_dihedral?cudaOccupancyMaxPotentialBlockSize(&r.scan_blocks,&r.scan_threads,sparse_push_scan_owned<uint32_t,true>,0,0):
                     cudaOccupancyMaxPotentialBlockSize(&r.scan_blocks,&r.scan_threads,sparse_push_scan_owned<uint32_t>,0,0));
                if(status!=cudaSuccess){cudaGetLastError();r.scan_blocks=r.scan_threads=0;}
                if(allow_snapshot&&r.sparse.capacity){
                    bool ok=cudaOccupancyMaxPotentialBlockSize(&r.snapshot_count_blocks,&r.snapshot_count_threads,snapshot_count,0,0)==cudaSuccess&&
                        cudaOccupancyMaxPotentialBlockSize(&r.snapshot_encode_blocks,&r.snapshot_encode_threads,snapshot_encode,0,0)==cudaSuccess&&
                        cudaOccupancyMaxPotentialBlockSize(&r.snapshot_clear_blocks,&r.snapshot_clear_threads,snapshot_clear,0,0)==cudaSuccess;
                    if(ok&&r.snapshot_count_threads>=warp&&r.snapshot_count_threads%warp==0&&
                        r.snapshot_encode_threads>=warp&&r.snapshot_encode_threads%warp==0&&
                        r.snapshot_clear_threads>=warp&&r.snapshot_clear_threads%warp==0&&
                        r.snapshot_count_blocks>0&&r.snapshot_encode_blocks>0&&r.snapshot_clear_blocks>0)
                        r.snapshot_tiles=std::min({uint64_t(r.snapshot_count_blocks)*r.snapshot_count_threads/warp,
                            uint64_t(r.snapshot_encode_blocks)*r.snapshot_encode_threads/warp,
                            uint64_t(r.snapshot_clear_blocks)*r.snapshot_clear_threads/warp});
                    else cudaGetLastError();
                    if(allow_chunk){
                        auto chunk_status=cudaOccupancyMaxPotentialBlockSize(&r.snapshot_chunk_clear_blocks,
                            &r.snapshot_chunk_clear_threads,snapshot_chunk_clear,0,0);
                        if(chunk_status!=cudaSuccess||r.snapshot_chunk_clear_threads<int(warp)||
                            r.snapshot_chunk_clear_threads%warp||r.snapshot_chunk_clear_blocks<=0){
                            cudaGetLastError();r.snapshot_chunk_clear_blocks=r.snapshot_chunk_clear_threads=0;
                        }
                    }
                }
            }
        }
        lists_valid&=any_sparse;
        auto sync_all=[&](){
            for(unsigned i=0;i<device_count;++i)if(ranks[i].words){
                CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());
            }
        };
        uint64_t previous_size=0;
        auto snapshot=[&](unsigned color,uint64_t* out,uint64_t expected)->bool{
            if(expected>cap)throw std::logic_error("ternary pull snapshot capacity");
            if(result->layer_count==1&&expected==1){out[0]=root_id;return true;}
            if(lists_valid){
                uint64_t pos=0;
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];auto& sp=r.sparse;
                    if(!r.cur_count)continue;
                    CHECK(cudaSetDevice(r.device));
                    if(r.cur_count>expected-pos)throw std::runtime_error("ternary sparse sample mismatch");
                    const uint64_t offset=(sp.head+r.prev_count)%sp.capacity;
                    const uint64_t first=std::min(r.cur_count,sp.capacity-offset),second=r.cur_count-first;
                    if(wide){
                        auto* ring=static_cast<uint64_t*>(sp.ring);
                        if(first)CHECK(cudaMemcpy(out+pos,ring+offset,first*sizeof(uint64_t),cudaMemcpyDeviceToHost));
                        if(second)CHECK(cudaMemcpy(out+pos+first,ring,second*sizeof(uint64_t),cudaMemcpyDeviceToHost));
                    }else{
                        auto* ring=static_cast<uint32_t*>(sp.ring);std::vector<uint32_t> tmp(r.cur_count);
                        if(first)CHECK(cudaMemcpy(tmp.data(),ring+offset,first*sizeof(uint32_t),cudaMemcpyDeviceToHost));
                        if(second)CHECK(cudaMemcpy(tmp.data()+first,ring,second*sizeof(uint32_t),cudaMemcpyDeviceToHost));
                        std::copy(tmp.begin(),tmp.end(),out+pos);
                    }
                    pos+=r.cur_count;
                }
                if(pos!=expected)throw std::runtime_error("ternary sparse sample mismatch");
                if(expected)std::sort(out,out+expected);
                return true;
            }
            uint64_t pos=0;
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;CHECK(cudaSetDevice(r.device));
                CHECK(cudaMemset(r.count,0,sizeof(Counter)));
                auto collect_chunk=[&](uint64_t offset,uint64_t length){
                    collect<<<r.collect_blocks,r.collect_threads>>>(color,domain,r.begin+offset,length,r.arena+offset,r.sample,r.count,cap);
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
                if(got>expected-pos)throw std::runtime_error("ternary pull sample count mismatch");
                if(got)CHECK(cudaMemcpy(out+pos,r.sample,got*sizeof(uint64_t),cudaMemcpyDeviceToHost));
                pos+=got;
            }
            if(pos!=expected)throw std::runtime_error("ternary pull sample count mismatch");
            if(pos)std::sort(out,out+pos);
            return true;
        };
        unsigned color=1;uint64_t current=1;uint32_t last_mode=0;
        mgbfs::ternary_layer_cost::Row last_cost{};
        mgbfs::ternary_layer_cost::Evidence evidence;
        std::vector<uint64_t> previous_sample;
        uint32_t previous_count=UINT32_MAX;
        const auto start=Clock::now();
        while(true){
            if(!current||current>domain-result->states)throw std::runtime_error("ternary pull count exceeds domain");
            if(commits)commits[result->layer_count]=ns(start);
            if(modes)modes[result->layer_count]=last_mode;
            if(costs)std::memcpy(costs+uint64_t(result->layer_count)*mgbfs::ternary_layer_cost::fields,
                &last_cost,sizeof(last_cost));
            layers[result->layer_count++]=current;result->states+=current;
            if(result->states==domain||rows.empty()){
                if(current<=cap&&snapshot(color,terminal_ids,current))result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            if(result->layer_count==layer_capacity){result->status=MGBFS_TOPSPIN_LAYER_CAPACITY;break;}
            if(budget.stop(cancel,context)){result->status=MGBFS_TOPSPIN_CANCELLED;if(scan_stop)*scan_stop=1;break;}
            const auto expansion_start=Clock::now();
            mgbfs::ternary_layer_cost::Row work{};
            work.previous=previous_size;work.current=current;
            auto cost_add=mgbfs::ternary_layer_cost::add;
            const uint64_t neutral=domain-current-previous_size;
            const uint64_t labels=rows.size()/n;
            std::array<bool,max_ranks> push{},compressed{};
            std::array<SnapshotGeometry,max_ranks> snapshots{};
            std::array<ChunkLaunch,max_ranks> chunk_launch{};
            uint64_t push_neutral=0;
            unsigned eligible=0;
            bool scans_ok=true;
            const bool rank_useful=labels&&neutral&&current<=(neutral-1)/labels;
            // Only observations of the same single owner with a complete
            // ring and no sample/rebuild are comparable to this override.
            unsigned sole=0;
            bool simple_context=costs&&active==1&&any_sparse&&current>cap&&labels&&
                current<=UINT64_MAX/labels;
            if(simple_context){
                while(sole<device_count&&!ranks[sole].words)++sole;
                simple_context=sole<device_count&&ranks[sole].sparse.valid&&
                    ranks[sole].prev_count+ranks[sole].cur_count<=ranks[sole].sparse.capacity;
            }
            // Source generation is a shared cost; compare against the sum
            // of neutral destinations rather than charging it per owner.
            if(any_sparse&&labels&&neutral&&(rank_useful||(simple_context&&evidence.ready()))){
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];auto& sp=r.sparse;
                    if(!r.words)continue;
                    const uint64_t owned=std::min(domain,(r.begin+r.words)*trits_per_word)-r.begin*trits_per_word;
                    if(!sp.valid&&r.cur_count&&(!r.scan_blocks||!r.scan_threads)&&
                        (r.prev_count+r.cur_count>sp.capacity))scans_ok=false;
                    if(r.prev_count+r.cur_count>sp.capacity){
                        if(!allow_snapshot)continue;
                        auto& g=snapshots[i];
                        if(!r.prev_count)g={owned,0,0,0,0,0};
                        else if(!mgbfs::ternary_snapshot::choose(owned,r.prev_count,r.words,r.snapshot_tiles,
                                    sp.capacity*id_bytes,g))continue;
                        compressed[i]=true;
                    }
                    push[i]=true;++eligible;push_neutral+=owned-r.prev_count-r.cur_count;
                }
            }
            bool use_push=scans_ok&&(allow_mixed||eligible==active)&&push_neutral&&current<=(push_neutral-1)/labels;
            if(simple_context&&scans_ok&&push[sole]&&!compressed[sole]&&evidence.ready()){
                const auto& r=ranks[sole];
                work.decision=evidence.choose(current*labels,previous_size,neutral,domain-current,
                    r.prev_count+r.cur_count==r.sparse.capacity,work);
                if(work.decision==1)use_push=true;
                else if(work.decision==2)use_push=false;
            }
            if(!use_push){push.fill(false);compressed.fill(false);push_neutral=0;}
            if(costs)for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words)continue;
                if(push[i]){++work.push_owners;cost_add(work.clear_previous,r.prev_count);
                    mgbfs::ternary_layer_cost::set_owner(work.push_mask_lo,work.push_mask_hi,i);}
                else {++work.pull_owners;cost_add(work.pull_words,r.words);
                    mgbfs::ternary_layer_cost::set_owner(work.pull_mask_lo,work.pull_mask_hi,i);}
            }
            bool rebuilt=false,scanned_source=false;
            if(use_push){
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];auto& sp=r.sparse;
                    if(!push[i])continue;
                    if(compressed[i]){
                        sp.valid=false;
                        if(!r.prev_count)continue;
                        CHECK(cudaSetDevice(r.device));
                        auto g=snapshots[i];
                        if(allow_chunk&&r.snapshot_chunk_clear_blocks>0&&
                            choose_chunk_launch(g,r.words,sp.capacity*id_bytes,r.max_threads,
                                r.shared_per_block,r.sms,chunk_launch[i])){
                            auto& launch=chunk_launch[i];
                            auto* header=static_cast<Counter*>(sp.ring);
                            auto* descriptors=reinterpret_cast<SnapshotChunk*>(header+2);
                            auto* payload=reinterpret_cast<uint32_t*>(descriptors+launch.geometry.chunks);
                            CHECK(cudaMemset(header,0,2*sizeof(Counter)));CHECK(cudaMemset(sp.counts,0,sizeof(Counter)));
                            snapshot_chunk_encode<<<launch.blocks,launch.threads,launch.shared>>>(launch.geometry,3-color,
                                r.arena,r.words,header,descriptors,payload,sp.counts);
                            CHECK(cudaGetLastError());Counter got[2]{},errors=0;
                            CHECK(cudaMemcpy(got,header,sizeof(got),cudaMemcpyDeviceToHost));
                            CHECK(cudaMemcpy(&errors,sp.counts,sizeof(errors),cudaMemcpyDeviceToHost));
                            if(errors||got[1]!=g.count||got[0]>launch.geometry.payload_words)
                                throw std::runtime_error("ternary chunk snapshot encode mismatch");
                            if(costs){
                                cost_add(work.prepare_words,r.words);
                                cost_add(work.snapshot_payload_bytes,16+16*launch.geometry.chunks+4*got[0]);
                            }
                            continue;
                        }
                        auto* offsets=static_cast<uint64_t*>(sp.ring);
                        auto* low=reinterpret_cast<uint32_t*>(offsets+g.tiles+1);
                        auto* high=low+g.low_words;
                        snapshot_count<<<r.snapshot_count_blocks,r.snapshot_count_threads>>>(g,3-color,r.arena,r.words,offsets);
                        CHECK(cudaGetLastError());
                        std::vector<uint64_t> prefix(g.tiles+1,0);
                        CHECK(cudaMemcpy(prefix.data()+1,offsets+1,g.tiles*sizeof(uint64_t),cudaMemcpyDeviceToHost));
                        for(uint64_t t=1;t<=g.tiles;++t){
                            if(prefix[t]>g.count-prefix[t-1])throw std::runtime_error("ternary previous snapshot count mismatch");
                            prefix[t]+=prefix[t-1];
                        }
                        if(prefix.back()!=g.count)throw std::runtime_error("ternary previous snapshot count mismatch");
                        CHECK(cudaMemcpy(offsets,prefix.data(),prefix.size()*sizeof(uint64_t),cudaMemcpyHostToDevice));
                        CHECK(cudaMemset(low,0,size_t(g.low_words+g.high_words)*sizeof(uint32_t)));
                        CHECK(cudaMemset(sp.counts,0,sizeof(Counter)));
                        snapshot_encode<<<r.snapshot_encode_blocks,r.snapshot_encode_threads>>>(g,3-color,r.arena,r.words,offsets,low,high,sp.counts);
                        CHECK(cudaGetLastError());Counter errors=0;
                        CHECK(cudaMemcpy(&errors,sp.counts,sizeof(errors),cudaMemcpyDeviceToHost));
                        if(errors)throw std::runtime_error("ternary previous snapshot encode mismatch");
                        if(costs){cost_add(work.prepare_words,r.words);cost_add(work.prepare_words,r.words);
                            cost_add(work.snapshot_payload_bytes,g.bytes());}
                        continue;
                    }
                    if(sp.valid)continue;
                    if(r.prev_count||r.cur_count){
                        if(costs)cost_add(work.prepare_words,r.words);
                        CHECK(cudaSetDevice(r.device));CHECK(cudaMemset(sp.counts,0,2*sizeof(Counter)));
                        if(wide)sparse_rebuild<uint64_t><<<sp.rebuild_blocks,sp.rebuild_threads>>>(color,domain,r.arena,r.begin,r.words,
                            static_cast<uint64_t*>(sp.ring),r.prev_count,r.cur_count,sp.counts);
                        else sparse_rebuild<uint32_t><<<sp.rebuild_blocks,sp.rebuild_threads>>>(color,domain,r.arena,r.begin,r.words,
                            static_cast<uint32_t*>(sp.ring),r.prev_count,r.cur_count,sp.counts);
                        CHECK(cudaGetLastError());Counter got[2]{};
                        CHECK(cudaMemcpy(got,sp.counts,sizeof(got),cudaMemcpyDeviceToHost));
                        if(got[0]!=r.prev_count||got[1]!=r.cur_count)throw std::runtime_error("ternary sparse rebuild mismatch");
                    }
                    sp.head=0;sp.valid=true;rebuilt=true;
                }
            }
            if(rebuilt&&statistics)accumulate(statistics[2],1);
            lists_valid=any_sparse;
            for(unsigned i=0;i<device_count;++i)lists_valid&=ranks[i].sparse.valid;
            View source{};source.world=device_count;
            for(unsigned i=0;i<device_count;++i){source.words[i]=ranks[i].arena;source.ends[i]=owner_ends[i];}
            if(costs)work.prepare_ns=ns(expansion_start);
            const auto sample_started=Clock::now();
            // Preserve the current sample until nonemptiness is known.
            const bool sampled=current<=cap&&snapshot(color,terminal_ids,current);
            if(costs&&current<=cap)work.sample_ns=ns(sample_started);
            uint64_t following=0;
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];r.following=0;if(!r.words)continue;
                CHECK(cudaSetDevice(r.device));CHECK(cudaMemset(r.count,0,sizeof(Counter)));
            }
            if(use_push){
                const auto push_started=Clock::now();
                if(costs)work.push_edges=current*labels;
                std::array<SparseMeta,max_ranks> metadata{};
                SparseMeta* shared_metadata=nullptr;
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];auto& sp=r.sparse;
                    metadata[i]={r.arena,sp.ring,r.count,owner_ends[i],compressed[i]?0:sp.capacity,sp.head,
                        push[i]?(compressed[i]?0:r.prev_count+r.cur_count):UINT64_MAX};
                    if(sp.metadata&&!shared_metadata)shared_metadata=sp.metadata;
                }
                // Metadata is immutable during generation. A source without
                // scratch borrows an existing directly accessible copy.
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];auto& sp=r.sparse;
                    if(!sp.metadata)continue;CHECK(cudaSetDevice(r.device));
                    CHECK(cudaMemcpy(sp.metadata,metadata.data(),device_count*sizeof(SparseMeta),cudaMemcpyHostToDevice));
                }
                sync_all();
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];auto& sp=r.sparse;
                    if(!r.cur_count)continue;CHECK(cudaSetDevice(r.device));
                    scanned_source|=!sp.valid;
                    if(costs&&!sp.valid){cost_add(work.source_scan_words,r.words);
                        mgbfs::ternary_layer_cost::set_owner(work.scan_mask_lo,work.scan_mask_hi,i);}
                    const auto* meta=sp.metadata?sp.metadata:shared_metadata;
                    if(active>1&&!meta)throw std::logic_error("ternary sparse metadata missing");
#define MGBFS_PUSH(ID,DIH) do { \
    if(active==1&&compressed[i]) snapshot_push_local<DIH><<<r.scan_blocks,r.scan_threads>>>(chart,color,r.rows, \
        unsigned(labels),r.arena,r.begin,r.words,r.count); \
    else if(active==1) sparse_push<ID,DIH><<<sp.push_blocks,sp.push_threads>>>(chart,3-color,r.arena,r.rows, \
        unsigned(labels),static_cast<ID*>(sp.ring),sp.capacity,sp.head,r.prev_count,r.cur_count,r.count); \
    else if(sp.valid) sparse_push_owned<ID,DIH><<<sp.push_blocks,sp.push_threads>>>(chart,3-color,r.rows, \
        unsigned(labels),static_cast<ID*>(sp.ring),sp.capacity,sp.head,r.prev_count,r.cur_count,meta,device_count); \
    else sparse_push_scan_owned<ID,DIH><<<r.scan_blocks,r.scan_threads>>>(chart,color,r.rows, \
        unsigned(labels),r.arena,r.begin,r.words,meta,device_count); \
} while(false)
                    if(wide){if(chart.use_dihedral)MGBFS_PUSH(uint64_t,true);else MGBFS_PUSH(uint64_t,false);}
                    else {if(chart.use_dihedral)MGBFS_PUSH(uint32_t,true);else MGBFS_PUSH(uint32_t,false);}
#undef MGBFS_PUSH
                    CHECK(cudaGetLastError());
                }
                // All generation completes before any old previous is
                // cleared; pull destinations never receive these writes.
                sync_all();
                if(costs)work.push_ns=ns(push_started);
                const auto clear_started=Clock::now();
                bool overflow=false;
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];auto& sp=r.sparse;
                    if(!push[i])continue;CHECK(cudaSetDevice(r.device));
                    Counter got=0;CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));
                    r.following=got;following+=got;
                    if(compressed[i]){
                        if(r.prev_count){
                            CHECK(cudaMemset(sp.counts,0,sizeof(Counter)));
                            auto& chunk=chunk_launch[i];
                            if(chunk.geometry.chunks){
                                const auto* header=static_cast<const Counter*>(sp.ring);
                                const auto* descriptors=reinterpret_cast<const SnapshotChunk*>(header+2);
                                const auto* payload=reinterpret_cast<const uint32_t*>(descriptors+chunk.geometry.chunks);
                                snapshot_chunk_clear<<<r.snapshot_chunk_clear_blocks,r.snapshot_chunk_clear_threads>>>(
                                    chunk.geometry,3-color,r.arena,r.words,descriptors,payload,sp.counts);
                            }else{
                                auto g=snapshots[i];auto* offsets=static_cast<const uint64_t*>(sp.ring);
                                auto* low=reinterpret_cast<const uint32_t*>(offsets+g.tiles+1);auto* high=low+g.low_words;
                                snapshot_clear<<<r.snapshot_clear_blocks,r.snapshot_clear_threads>>>(g,3-color,r.arena,r.words,offsets,low,high,sp.counts);
                            }
                            CHECK(cudaGetLastError());Counter errors=0;
                            CHECK(cudaMemcpy(&errors,sp.counts,sizeof(errors),cudaMemcpyDeviceToHost));
                            if(errors)throw std::runtime_error("ternary previous snapshot clear mismatch");
                        }
                        sp.valid=!r.cur_count&&!got;
                        continue;
                    }
                    if(r.prev_count){
                        CHECK(cudaMemset(sp.counts,0,sizeof(Counter)));
                        if(wide)sparse_clear<uint64_t><<<sp.clear_blocks,sp.clear_threads>>>(3-color,r.arena,
                            static_cast<uint64_t*>(sp.ring),sp.capacity,sp.head,r.prev_count,r.begin,sp.counts);
                        else sparse_clear<uint32_t><<<sp.clear_blocks,sp.clear_threads>>>(3-color,r.arena,
                            static_cast<uint32_t*>(sp.ring),sp.capacity,sp.head,r.prev_count,r.begin,sp.counts);
                        CHECK(cudaGetLastError());Counter errors=0;
                        CHECK(cudaMemcpy(&errors,sp.counts,sizeof(errors),cudaMemcpyDeviceToHost));
                        if(errors)throw std::runtime_error("ternary sparse previous list mismatch");
                    }
                    if(sp.capacity)sp.head=(sp.head+r.prev_count)%sp.capacity;
                    sp.valid=got<=sp.capacity-r.cur_count-r.prev_count;
                    overflow|=!sp.valid;
                }
                if(costs)work.clear_ns=ns(clear_started);
                if(statistics){
                    accumulate(statistics[0],1);accumulate(statistics[4],current*labels);
                    if(overflow)accumulate(statistics[3],1);
                    if(allow_snapshot&&std::any_of(compressed.begin(),compressed.end(),[](bool x){return x;}))
                        accumulate(statistics[7],1);
                    if(allow_chunk&&std::any_of(chunk_launch.begin(),chunk_launch.end(),[](const auto& c){return c.geometry.chunks!=0;}))
                        accumulate(statistics[8],1);
                }
            }
            // Current colour is unchanged on every owner. Pull on the
            // complement can therefore occur even after push and clear.
            const auto pull_started=Clock::now();
            bool any_pull=false;
            auto pull_launch=[&](unsigned i,uint64_t offset,uint64_t length){
                auto& r=ranks[i];CHECK(cudaSetDevice(r.device));
                if(chart.use_dihedral){
                    if(serial){
                        source.local_rank=i;
                        step<cuda::thread_scope_device,true,true><<<r.blocks,r.threads>>>(chart,color,r.begin+offset,length,r.rows,
                            unsigned(labels),source,r.arena+offset,r.count);
                    }else if(active>1)step<cuda::thread_scope_system,false,true><<<r.blocks,r.threads>>>(chart,color,r.begin+offset,length,r.rows,
                        unsigned(labels),source,r.arena+offset,r.count);
                    else step<cuda::thread_scope_device,false,true><<<r.blocks,r.threads>>>(chart,color,r.begin+offset,length,r.rows,
                        unsigned(labels),source,r.arena+offset,r.count);
                }else{
                    if(serial){
                        source.local_rank=i;
                        step<cuda::thread_scope_device,true><<<r.blocks,r.threads>>>(chart,color,r.begin+offset,length,r.rows,
                            unsigned(labels),source,r.arena+offset,r.count);
                    }else if(active>1)step<cuda::thread_scope_system><<<r.blocks,r.threads>>>(chart,color,r.begin+offset,length,r.rows,
                        unsigned(labels),source,r.arena+offset,r.count);
                    else step<cuda::thread_scope_device><<<r.blocks,r.threads>>>(chart,color,r.begin+offset,length,r.rows,
                        unsigned(labels),source,r.arena+offset,r.count);
                }
                CHECK(cudaGetLastError());
            };
            auto pull_sync=[&](unsigned i){CHECK(cudaSetDevice(ranks[i].device));CHECK(cudaDeviceSynchronize());};
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];if(!r.words||push[i])continue;
                any_pull=true;r.sparse.valid=false;
            }
            if(any_pull&&budget.finite()){
                // No sparse push is admitted in this cooperative finite
                // mode, so every active word interval is a pull target.
                if(use_push)throw std::logic_error("bounded ternary push unexpectedly admitted");
                const auto stopped=mgbfs::low_bit_deadline::bounded_scan(ranks,device_count,budget,cancel,context,serial,pull_launch,pull_sync);
                if(stopped!=mgbfs::low_bit_deadline::NONE){
                    if(scan_stop)*scan_stop=stopped;
                    result->status=MGBFS_TOPSPIN_CANCELLED;
                    if(sampled)result->terminal_count=uint32_t(current);
                    if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                    break;
                }
            }else if(any_pull){
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];if(!r.words||push[i])continue;
                    pull_launch(i,0,r.words);
                    if(serial)pull_sync(i);
                }
            }
            if(any_pull){
                sync_all();
                for(unsigned i=0;i<device_count;++i){
                    auto& r=ranks[i];if(!r.words||push[i])continue;CHECK(cudaSetDevice(r.device));
                    Counter got=0;CHECK(cudaMemcpy(&got,r.count,sizeof(got),cudaMemcpyDeviceToHost));
                    r.following=got;following+=got;
                    if(!r.cur_count&&!got)r.sparse.valid=true;
                }
                if(costs){work.pull_ns=ns(pull_started);work.pull_neutral=neutral-push_neutral;}
                if(statistics){accumulate(statistics[1],1);accumulate(statistics[5],neutral-push_neutral);
                    if(allow_mixed&&use_push)accumulate(statistics[6],1);}
            }
            lists_valid=any_sparse;
            for(unsigned i=0;i<device_count;++i)lists_valid&=ranks[i].sparse.valid;
            if(!following){
                if(sampled)result->terminal_count=uint32_t(current);
                if(previous_count!=UINT32_MAX){std::copy(previous_sample.begin(),previous_sample.end(),penultimate_ids);result->penultimate_count=previous_count;}
                break;
            }
            previous_count=UINT32_MAX;previous_sample.clear();
            if(sampled){previous_sample.assign(terminal_ids,terminal_ids+current);previous_count=uint32_t(current);}
            for(unsigned i=0;i<device_count;++i){
                auto& r=ranks[i];r.prev_count=r.cur_count;r.cur_count=r.following;
            }
            last_mode=(any_pull?1u:0u)|(use_push?2u:0u)|(rebuilt?16u:0u)|(scanned_source?32u:0u);
            if(std::any_of(compressed.begin(),compressed.end(),[](bool x){return x;}))last_mode|=4u;
            if(std::any_of(chunk_launch.begin(),chunk_launch.end(),[](const auto& c){return c.geometry.chunks!=0;}))last_mode|=8u;
            if(costs){
                work.following=following;work.total_ns=ns(expansion_start);last_cost=work;
                if(simple_context&&(last_mode==1||last_mode==2)){
                    if(use_push)evidence.observe(true,work.push_edges,previous_size,work.total_ns);
                    else evidence.observe(false,neutral,domain-current,work.total_ns);
                }
            }
            previous_size=current;current=following;color=3-color;
        }
        result->wall_ns=ns(start);
        return 0;
    }catch(const std::exception& e){if(error&&error_capacity)std::snprintf(error,error_capacity,"%s",e.what());return 1;}
}

extern "C" int mgbfs_ternary_permutation_traverse_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* previous,uint64_t* terminal,uint32_t cap,MgbfsTopspinResultV1* result,
    int (*cancel)(void*),void* context,char* error,size_t error_capacity,uint64_t* allocated){
    return traverse_ternary(n,tokens,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,
        previous,terminal,cap,result,cancel,context,error,error_capacity,allocated,nullptr,nullptr,nullptr,nullptr,false,nullptr,false,nullptr);
}
extern "C" uint32_t mgbfs_ternary_permutation_hybrid_v1(void){return 1;}
extern "C" int mgbfs_ternary_permutation_traverse_hybrid_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* previous,uint64_t* terminal,uint32_t cap,MgbfsTopspinResultV1* result,
    int (*cancel)(void*),void* context,char* error,size_t error_capacity,uint64_t* allocated,
    uint64_t requested_entries,uint64_t scratch_headroom,uint64_t* actual_entries,uint64_t* statistics){
    if(!actual_entries||!statistics||!owner_ends||!device_count||device_count>max_ranks)return 1;
    std::array<uint64_t,max_ranks> entries{},headroom{},actual{};
    unsigned active=0,last=0;uint64_t begin=0;
    for(unsigned i=0;i<device_count;++i){if(owner_ends[i]>begin){++active;last=i;}begin=owner_ends[i];}
    if(active==1){entries[last]=requested_entries;headroom[last]=scratch_headroom;}
    int status=traverse_ternary(n,tokens,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,
        previous,terminal,cap,result,cancel,context,error,error_capacity,allocated,entries.data(),headroom.data(),actual.data(),statistics,false,nullptr,false,nullptr);
    *actual_entries=active==1?actual[last]:0;
    return status;
}
extern "C" uint32_t mgbfs_ternary_permutation_owned_hybrid_v1(void){return sizeof(SparseMeta);}
extern "C" int mgbfs_ternary_permutation_traverse_owned_hybrid_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* previous,uint64_t* terminal,uint32_t cap,MgbfsTopspinResultV1* result,
    int (*cancel)(void*),void* context,char* error,size_t error_capacity,uint64_t* allocated,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,uint64_t* statistics){
    if(!requested_entries||!scratch_headroom||!actual_entries||!statistics)return 1;
    return traverse_ternary(n,tokens,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,
        previous,terminal,cap,result,cancel,context,error,error_capacity,allocated,requested_entries,scratch_headroom,actual_entries,statistics,false,nullptr,false,nullptr);
}

extern "C" int mgbfs_ternary_permutation_traverse_peer_modes_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* previous,uint64_t* terminal,uint32_t cap,MgbfsTopspinResultV1* result,
    int (*cancel)(void*),void* context,char* error,size_t error_capacity,uint64_t* allocated,uint32_t* actual_mode){
    if(!actual_mode)return 1;
    return traverse_ternary(n,tokens,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,
        previous,terminal,cap,result,cancel,context,error,error_capacity,allocated,nullptr,nullptr,nullptr,nullptr,true,actual_mode,false,nullptr);
}

extern "C" uint32_t mgbfs_ternary_permutation_dihedral_v1(void){return sizeof(mgbfs::ternary_dihedral::Move);}
extern "C" int mgbfs_ternary_permutation_traverse_dihedral_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* previous,uint64_t* terminal,uint32_t cap,MgbfsTopspinResultV1* result,
    int (*cancel)(void*),void* context,char* error,size_t error_capacity,uint64_t* allocated,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,uint64_t* statistics,
    uint32_t* actual_mode,uint32_t* actual_local){
    if(!requested_entries||!scratch_headroom||!actual_entries||!statistics||!actual_mode||!actual_local)return 1;
    return traverse_ternary(n,tokens,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,
        previous,terminal,cap,result,cancel,context,error,error_capacity,allocated,requested_entries,scratch_headroom,
        actual_entries,statistics,true,actual_mode,true,actual_local);
}


// Mixed owner execution is a separate optional ABI: the seventh counter
// witnesses the exact overlap between push_layers and pull_layers.
extern "C" uint32_t mgbfs_ternary_permutation_mixed_v1(void){return 7;}
extern "C" int mgbfs_ternary_permutation_traverse_mixed_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* previous,uint64_t* terminal,uint32_t cap,MgbfsTopspinResultV1* result,
    int (*cancel)(void*),void* context,char* error,size_t error_capacity,uint64_t* allocated,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,uint64_t* statistics,
    uint32_t use_dihedral,uint32_t* actual_mode,uint32_t* actual_local){
    if(!requested_entries||!scratch_headroom||!actual_entries||!statistics||!actual_mode||!actual_local||use_dihedral>1)return 1;
    return traverse_ternary(n,tokens,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,
        previous,terminal,cap,result,cancel,context,error,error_capacity,allocated,requested_entries,scratch_headroom,
        actual_entries,statistics,true,actual_mode,use_dihedral!=0,actual_local,true);
}


extern "C" uint32_t mgbfs_ternary_permutation_snapshot_v1(void){return 8;}
extern "C" int mgbfs_ternary_permutation_traverse_snapshot_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* previous,uint64_t* terminal,uint32_t cap,MgbfsTopspinResultV1* result,
    int (*cancel)(void*),void* context,char* error,size_t error_capacity,uint64_t* allocated,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,uint64_t* statistics,
    uint32_t use_dihedral,uint32_t* actual_mode,uint32_t* actual_local){
    if(!requested_entries||!scratch_headroom||!actual_entries||!statistics||!actual_mode||!actual_local||use_dihedral>1)return 1;
    return traverse_ternary(n,tokens,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,
        previous,terminal,cap,result,cancel,context,error,error_capacity,allocated,requested_entries,scratch_headroom,
        actual_entries,statistics,true,actual_mode,use_dihedral!=0,actual_local,true,true);
}

extern "C" uint32_t mgbfs_ternary_permutation_chunk_snapshot_v1(void){return 9;}
extern "C" int mgbfs_ternary_permutation_traverse_chunk_snapshot_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* previous,uint64_t* terminal,uint32_t cap,MgbfsTopspinResultV1* result,
    int (*cancel)(void*),void* context,char* error,size_t error_capacity,uint64_t* allocated,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,uint64_t* statistics,
    uint32_t use_dihedral,uint32_t* actual_mode,uint32_t* actual_local){
    if(!requested_entries||!scratch_headroom||!actual_entries||!statistics||!actual_mode||!actual_local||use_dihedral>1)return 1;
    return traverse_ternary(n,tokens,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,
        previous,terminal,cap,result,cancel,context,error,error_capacity,allocated,requested_entries,scratch_headroom,
        actual_entries,statistics,true,actual_mode,use_dihedral!=0,actual_local,true,true,true);
}


extern "C" uint32_t mgbfs_ternary_permutation_clock_v1(void){return 1;}
extern "C" int mgbfs_ternary_permutation_traverse_clock_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* previous,uint64_t* terminal,uint32_t cap,MgbfsTopspinResultV1* result,
    int (*cancel)(void*),void* context,char* error,size_t error_capacity,uint64_t* allocated,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,uint64_t* statistics,
    uint32_t use_dihedral,uint32_t allow_serial,uint32_t* actual_mode,uint32_t* actual_local,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop){
    if(!requested_entries||!scratch_headroom||!actual_entries||!statistics||!actual_mode||!actual_local||
        use_dihedral>1||allow_serial>1||!commits||!modes||!scan_stop)return 1;
    return traverse_ternary(n,tokens,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,
        previous,terminal,cap,result,cancel,context,error,error_capacity,allocated,requested_entries,scratch_headroom,
        actual_entries,statistics,allow_serial!=0,actual_mode,use_dihedral!=0,actual_local,true,true,true,
        commits,modes,budget_ns,scan_stop);
}

extern "C" uint32_t mgbfs_ternary_permutation_cost_v1(void){return mgbfs::ternary_layer_cost::fields;}
extern "C" int mgbfs_ternary_permutation_traverse_cost_v1(
    uint32_t n,const uint32_t* tokens,const uint32_t* moves,uint32_t move_count,
    const uint32_t* devices,uint32_t device_count,const uint64_t* owner_ends,uint64_t* layers,
    uint32_t layer_capacity,uint64_t* previous,uint64_t* terminal,uint32_t cap,MgbfsTopspinResultV1* result,
    int (*cancel)(void*),void* context,char* error,size_t error_capacity,uint64_t* allocated,
    const uint64_t* requested_entries,const uint64_t* scratch_headroom,uint64_t* actual_entries,uint64_t* statistics,
    uint32_t use_dihedral,uint32_t allow_serial,uint32_t* actual_mode,uint32_t* actual_local,
    uint64_t* commits,uint32_t* modes,uint64_t budget_ns,uint32_t* scan_stop,uint64_t* costs){
    if(!requested_entries||!scratch_headroom||!actual_entries||!statistics||!actual_mode||!actual_local||
        use_dihedral>1||allow_serial>1||!commits||!modes||!scan_stop||!costs)return 1;
    return traverse_ternary(n,tokens,moves,move_count,devices,device_count,owner_ends,layers,layer_capacity,
        previous,terminal,cap,result,cancel,context,error,error_capacity,allocated,requested_entries,scratch_headroom,
        actual_entries,statistics,allow_serial!=0,actual_mode,use_dihedral!=0,actual_local,true,true,true,
        commits,modes,budget_ns,scan_stop,costs);
}

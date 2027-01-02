#pragma once
#include "ternary_previous_snapshot.hpp"
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdint>
#include <climits>
#include <algorithm>

// Generic Elias-Fano snapshot device machinery. The codec supplies
// membership mask extraction, the exact number of IDs per word, and
// checked removal only after generation. Storage geometry is independent
// of representation and graph family.
namespace mgbfs::previous_snapshot_device {
constexpr unsigned warp=32;
using Counter=unsigned long long;
using SnapshotGeometry=mgbfs::ternary_snapshot::Geometry;
using ChunkGeometry=mgbfs::ternary_snapshot::ChunkGeometry;
using SnapshotChunk=mgbfs::ternary_snapshot::Chunk;
__device__ inline uint32_t warp_inclusive(uint32_t v){
    unsigned lane=threadIdx.x%warp;
    for(unsigned offset=1;offset<warp;offset*=2){
        auto other=__shfl_up_sync(0xffffffffu,v,offset);
        if(lane>=offset)v+=other;
    }
    return v;
}
template<class Codec>
__global__ void snapshot_count(SnapshotGeometry g,unsigned previous,const uint32_t* arena,
    uint64_t words,uint64_t* offsets,Codec codec){
    using namespace mgbfs::ternary_snapshot;
    const uint64_t tile=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const unsigned lane=threadIdx.x%warp;
    if(tile>=g.tiles)return;
    const uint64_t begin=partition(words,g.tiles,tile),end=partition(words,g.tiles,tile+1);
    uint64_t count=0;
    for(uint64_t w=begin+lane;w<end;w+=warp)
        count+=__popc(codec.mask(arena[w],previous,w,g.domain));
    for(unsigned offset=warp/2;offset;offset/=2)
        count+=__shfl_down_sync(0xffffffffu,count,offset);
    if(!lane)offsets[tile+1]=count;
}
__device__ inline void snapshot_write_low(uint32_t* low,uint64_t ordinal,unsigned bits,uint64_t value){
    uint64_t position=ordinal*bits;unsigned remain=bits;
    while(remain){
        const unsigned offset=position%32,take=min(remain,32-offset);
        const uint32_t part=uint32_t(value&((uint64_t{1}<<take)-1));
        if(part)atomicOr(low+position/32,part<<offset);
        remain-=take;position+=take;value>>=take;
    }
}
__device__ inline uint64_t snapshot_read_low(const uint32_t* low,uint64_t ordinal,unsigned bits){
    uint64_t position=ordinal*bits,value=0;unsigned remain=bits,shift=0;
    while(remain){
        const unsigned offset=position%32,take=min(remain,32-offset);
        const uint64_t part=(low[position/32]>>offset)&((uint64_t{1}<<take)-1);
        value|=part<<shift;remain-=take;position+=take;shift+=take;
    }
    return value;
}
template<class Codec>
__global__ void snapshot_encode(SnapshotGeometry g,unsigned previous,const uint32_t* arena,
    uint64_t words,const uint64_t* offsets,uint32_t* low,uint32_t* high,Counter* errors,Codec codec){
    using namespace mgbfs::ternary_snapshot;
    const uint64_t tile=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const unsigned lane=threadIdx.x%warp;
    if(tile>=g.tiles)return;
    const uint64_t begin=partition(words,g.tiles,tile),end=partition(words,g.tiles,tile+1);
    uint64_t running=offsets[tile];
    for(uint64_t base=begin;base<end;base+=warp){
        const uint64_t word=base+lane;
        uint32_t mask=word<end?codec.mask(arena[word],previous,word,g.domain):0;
        const unsigned count=__popc(mask),inclusive=warp_inclusive(count);
        uint64_t ordinal=running+inclusive-count;
        while(mask){
            const unsigned bit=__ffs(mask)-1;mask&=mask-1;
            const uint64_t id=word*codec.width+bit;
            if(ordinal>=g.count){atomicAdd(errors,Counter(1));break;}
            snapshot_write_low(low,ordinal,g.low_bits,id);
            const uint64_t pos=high_boundary(id,ordinal,g.low_bits);
            atomicOr(high+pos/32,1u<<(pos%32));++ordinal;
        }
        running+=__shfl_sync(0xffffffffu,inclusive,warp-1);
    }
    if(lane==0&&running!=offsets[tile+1])atomicAdd(errors,Counter(1));
}
template<class Codec>
__global__ void snapshot_clear(SnapshotGeometry g,unsigned previous,uint32_t* arena,
    uint64_t words,const uint64_t* offsets,const uint32_t* low,const uint32_t* high,Counter* errors,Codec codec){
    using namespace mgbfs::ternary_snapshot;
    const uint64_t tile=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const unsigned lane=threadIdx.x%warp;
    if(tile>=g.tiles)return;
    const uint64_t start=local_boundary(partition(words,g.tiles,tile),g.domain,codec.width),
        end=local_boundary(partition(words,g.tiles,tile+1),g.domain,codec.width);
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
            codec.clear(arena,id,previous,errors);
        }
        running+=__shfl_sync(0xffffffffu,inclusive,warp-1);
    }
    if(lane==0&&running!=offsets[tile+1])atomicAdd(errors,Counter(1));
}
// Independent chunk streams remove the global count/prefix read.  Each
// warp retains exactly one chunk of old-color masks in shared memory.
template<class Codec>
__global__ void snapshot_chunk_encode(ChunkGeometry g,unsigned previous,const uint32_t* arena,
    uint64_t words,Counter* header,SnapshotChunk* descriptors,uint32_t* payload,Counter* errors,Codec codec){
    using namespace mgbfs::ternary_snapshot;
    extern __shared__ uint32_t masks[];
    const unsigned lane=threadIdx.x%warp,local_warp=threadIdx.x/warp;
    uint32_t* my_masks=masks+uint64_t(local_warp)*g.chunk_words;
    uint64_t chunk=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x/warp;
    for(;chunk<g.chunks;chunk+=stride){
        const uint64_t begin=chunk*g.chunk_words,end=min(words,begin+g.chunk_words);
        const uint64_t start=local_boundary(begin,g.domain,codec.width),
            stop=local_boundary(end,g.domain,codec.width);
        uint64_t local_count=0;
        for(uint64_t w=begin+lane;w<end;w+=warp){
            auto mask=codec.mask(arena[w],previous,w,g.domain);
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
                const uint64_t id=(word-begin)*codec.width+bit;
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
template<class Codec>
__global__ void snapshot_chunk_clear(ChunkGeometry g,unsigned previous,uint32_t* arena,
    uint64_t words,const SnapshotChunk* descriptors,const uint32_t* payload,Counter* errors,Codec codec){
    using namespace mgbfs::ternary_snapshot;
    uint64_t chunk=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp;
    const unsigned lane=threadIdx.x%warp;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x/warp;
    for(;chunk<g.chunks;chunk+=stride){
        const auto descriptor=descriptors[chunk];const uint64_t count=descriptor.count;
        if(!count)continue;
        const uint64_t begin=chunk*g.chunk_words,end=min(words,begin+g.chunk_words);
        const uint64_t start=local_boundary(begin,g.domain,codec.width),
            stop=local_boundary(end,g.domain,codec.width);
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
                codec.clear(arena,id,previous,errors);
            }
            running+=__shfl_sync(0xffffffffu,inclusive,warp-1);
        }
        if(!lane&&running!=count)atomicAdd(errors,Counter(1));
    }
}

// One-bit grade-plane membership. Unused tail bits are masked before
// encoding; old membership remains a blocker until checked removal.
struct BitmapCodec {
    static constexpr unsigned width=32;
    __device__ static uint32_t mask(uint32_t code,unsigned,uint64_t word,uint64_t domain){
        const uint64_t begin=word*width;
        if(begin>=domain)return 0;
        const uint64_t count=domain-begin;
        return count>=width?code:code&((uint32_t{1}<<count)-1);
    }
    __device__ static void clear(uint32_t* arena,uint64_t id,unsigned,Counter* errors){
        const uint32_t bit=uint32_t{1}<<(id%width);
        if(!(atomicAnd(arena+id/width,~bit)&bit))atomicAdd(errors,Counter(1));
    }
};
struct ChunkLaunch {
    ChunkGeometry geometry{};
    int blocks=0,threads=0;
    size_t shared=0;
};
template<class Codec>
inline bool choose_chunk_launch(const SnapshotGeometry& g,uint64_t words,uint64_t budget,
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
        auto status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,snapshot_chunk_encode<Codec>,
            warps*warp,size_t(least)*warps*sizeof(uint32_t));
        if(status!=cudaSuccess){cudaGetLastError();continue;}
        if(active<=0||unsigned(active*warps)<best_warps)continue;
        // Maximize resident warps, then reduce chunk reservations while
        // maintaining that actual occupancy. No assumed transfer rate.
        uint64_t lo=least,hi=max_words;
        while(lo<hi){
            uint64_t mid=lo+(hi-lo+1)/2;int got=0;
            status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&got,snapshot_chunk_encode<Codec>,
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

}

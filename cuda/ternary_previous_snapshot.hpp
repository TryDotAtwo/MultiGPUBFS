#pragma once
#include <cstdint>
#include <algorithm>
#include <limits>

#if defined(__CUDACC__)
#define MGBFS_EF_HD __host__ __device__
#else
#define MGBFS_EF_HD
#endif
namespace mgbfs::ternary_snapshot {

// All lengths below are local owner lengths and exact uint32 words.
// The high stream comprises (D >> L) + p bits; if D is a multiple
// of 2^L this simply includes a harmless trailing zero.
struct Geometry {
    uint64_t domain=0,count=0,low_words=0,high_words=0,tiles=0;
    unsigned low_bits=0;
    MGBFS_EF_HD uint64_t bytes() const {
        return count?4*(low_words+high_words)+8*(tiles+1):0;
    }
    MGBFS_EF_HD uint64_t low_mask() const {
        return (uint64_t{1}<<low_bits)-1;
    }
};
MGBFS_EF_HD inline uint64_t ceil_words(uint64_t bits){
    return bits/32+(bits%32!=0);
}
MGBFS_EF_HD inline uint64_t partition(uint64_t words,uint64_t tiles,uint64_t i){
    // Balanced disjoint word intervals, no multiplication overflow.
    return (words/tiles)*i+(i<words%tiles?i:words%tiles);
}
MGBFS_EF_HD inline uint64_t high_boundary(uint64_t id,uint64_t ordinal,unsigned low_bits){
    return (id>>low_bits)+ordinal;
}
MGBFS_EF_HD inline uint64_t local_boundary(uint64_t word,uint64_t domain,unsigned width){
    // In the final partial word the ID boundary is exactly domain.
    return word>domain/width?domain:word*width;
}
MGBFS_EF_HD inline uint64_t restore(uint64_t high_pos,uint64_t ordinal,uint64_t low,unsigned bits){
    return ((high_pos-ordinal)<<bits)|low;
}

// Search all representable bit widths; this is exact payload minimization,
// not a guessed compression factor. Actual tile launch/resource bounds
// constrain the number of offsets, separately from the data payload.
// Offsets precede low/high arrays to retain natural uint64 alignment.
inline bool choose(uint64_t domain,uint64_t count,uint64_t words,uint64_t tile_limit,
                   uint64_t budget,Geometry& out){
    if(!domain||count>domain||!words||!tile_limit)return false;
    if(!count){out={domain,0,0,0,0,0};return true;}
    bool found=false;
    for(unsigned bits=0;bits<64;++bits){
        if(bits&&count>UINT64_MAX/bits)continue;
        const uint64_t hi=domain>>bits;
        if(hi>UINT64_MAX-count)continue;
        const uint64_t lo_words=ceil_words(count*bits),hi_words=ceil_words(hi+count);
        if(lo_words>UINT64_MAX/4-hi_words)continue;
        const uint64_t payload=4*(lo_words+hi_words);
        if(payload>budget||budget-payload<16)continue;
        const uint64_t tiles=std::min({words,tile_limit,(budget-payload)/8-1});
        if(!tiles)continue;
        // More tiles expose parallelism; at equal capacity choose the
        // smallest actual payload, leaving headroom for offsets.
        if(!found||payload<4*(out.low_words+out.high_words)){
            out={domain,count,lo_words,hi_words,tiles,bits};found=true;
        }
    }
    return found;
}
struct Chunk {
    uint64_t offset=0,count=0;
};
static_assert(sizeof(Chunk)==16);
struct ChunkGeometry {
    uint64_t domain=0,count=0,chunk_words=0,chunks=0,payload_words=0;
    unsigned low_bits=0;
    MGBFS_EF_HD uint64_t bytes()const{return 16+sizeof(Chunk)*chunks+4*payload_words;}
};
MGBFS_EF_HD inline uint64_t ceil_div(uint64_t n,uint64_t d){return n/d+(n%d!=0);}
MGBFS_EF_HD inline uint64_t chunk_payload_words(uint64_t domain,uint64_t count,unsigned bits){
    return count?ceil_words(count*bits)+ceil_words((domain>>bits)+count):0;
}
inline uint64_t min_chunk_words(const Geometry& g,uint64_t words,uint64_t budget){
    const uint64_t base=4*(g.low_words+g.high_words);
    if(!g.count||!words||budget<base||budget-base<32)return 0;
    const uint64_t max_chunks=std::min(words,(budget-base-8)/24);
    return max_chunks?ceil_div(words,max_chunks):0;
}
inline bool chunk_geometry(const Geometry& g,uint64_t words,uint64_t chunk_words,uint64_t budget,ChunkGeometry& out){
    const uint64_t least=min_chunk_words(g,words,budget);
    if(!least||chunk_words<least||chunk_words>words)return false;
    const uint64_t chunks=ceil_div(words,chunk_words);
    out={g.domain,g.count,chunk_words,chunks,g.low_words+g.high_words+2*(chunks-1),g.low_bits};
    return out.bytes()<=budget;
}

}
#undef MGBFS_EF_HD

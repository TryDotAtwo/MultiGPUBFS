#pragma once
#include <cstdint>
#include "graded_permutation_index.hpp"
#ifdef __CUDACC__
#define TERNARY_HD __host__ __device__
#else
#define TERNARY_HD
#endif
namespace mgbfs::ternary_permutation {
constexpr unsigned max_degree=graded_permutation::max_degree;
constexpr unsigned trits_per_word=20; // 3^20 <= 2^32 < 3^21.
struct Chart {
    unsigned n=0,labels=0;
    uint8_t counts[max_degree]{};
    uint64_t domain=0;
};
TERNARY_HD inline uint32_t power3(unsigned exponent){
    uint32_t v=1;while(exponent--)v*=3;return v;
}
TERNARY_HD inline unsigned digit(uint32_t word,unsigned slot){
    return (word/power3(slot))%3u;
}
// M*c/m is integral for every label multiplicity or sum of multiplicities.
// The quotient/remainder split avoids overflowing M*c near 20!.
struct ProportionalBlocks {
    uint64_t quotient;
    unsigned remainder,m;
    TERNARY_HD ProportionalBlocks(uint64_t M,unsigned length):quotient(M/length),remainder(unsigned(M%length)),m(length){}
    TERNARY_HD uint64_t prefix(unsigned c)const{
        return quotient*c+(remainder*c)/m;
    }
};
TERNARY_HD inline uint64_t part(uint64_t M,unsigned c,unsigned m){
    return ProportionalBlocks(M,m).prefix(c);
}
TERNARY_HD inline void decode_distinct(const Chart& chart,uint64_t rank,uint8_t* values){
    uint32_t mask=(1u<<chart.n)-1;
    uint64_t scale=graded_permutation::factorial(chart.n-1);
    for(unsigned i=0;i<chart.n;++i){
        const unsigned m=chart.n-i;
        unsigned d=unsigned(rank/scale);rank%=scale;
        unsigned token=graded_permutation::nth(mask,d);
        values[i]=uint8_t(token);mask^=1u<<token;
        if(m>1)scale/=m-1;
    }
}
TERNARY_HD inline uint64_t encode_distinct(const Chart& chart,const uint8_t* values,const uint8_t* move){
    uint32_t mask=(1u<<chart.n)-1;uint64_t rank=0;
    for(unsigned i=0;i<chart.n;++i){
        uint32_t bit=1u<<values[move?move[i]:i];
        rank=rank*(chart.n-i)+graded_permutation::popcount(mask&(bit-1));
        mask^=bit;
    }
    return rank;
}
TERNARY_HD inline void decode_scan(const Chart& chart,uint64_t rank,uint8_t* values){
    uint8_t counts[max_degree];
    for(unsigned i=0;i<chart.labels;++i)counts[i]=chart.counts[i];
    uint64_t M=chart.domain;
    for(unsigned i=0;i<chart.n;++i){
        const unsigned remaining=chart.n-i;
        for(unsigned token=0;token<chart.labels;++token){
            uint64_t block=part(M,counts[token],remaining);
            if(rank>=block){rank-=block;continue;}
            values[i]=uint8_t(token);--counts[token];M=block;break;
        }
    }
}
TERNARY_HD inline uint64_t encode_scan(const Chart& chart,const uint8_t* values,const uint8_t* move){
    uint8_t counts[max_degree];for(unsigned i=0;i<chart.labels;++i)counts[i]=chart.counts[i];
    uint64_t M=chart.domain,rank=0;
    for(unsigned i=0;i<chart.n;++i){
        unsigned token=values[move?move[i]:i],lower=0;
        for(unsigned j=0;j<token;++j)lower+=counts[j];
        const ProportionalBlocks blocks(M,chart.n-i);
        rank+=blocks.prefix(lower);M=blocks.prefix(counts[token]);--counts[token];
    }
    return rank;
}
TERNARY_HD inline void decode(const Chart& chart,uint64_t rank,uint8_t* values){
    if(chart.labels==chart.n){decode_distinct(chart,rank,values);return;}
    decode_scan(chart,rank,values);
}
TERNARY_HD inline uint64_t encode(const Chart& chart,const uint8_t* values,const uint8_t* move){
    if(chart.labels==chart.n)return encode_distinct(chart,values,move);
    return encode_scan(chart,values,move);
}
}
#undef TERNARY_HD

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
TERNARY_HD inline uint64_t part(uint64_t M,unsigned c,unsigned m){
    return (M/m)*c+((M%m)*c)/m;
}
TERNARY_HD inline void decode(const Chart& chart,uint64_t rank,uint8_t* values){
    uint8_t counts[max_degree];
    for(unsigned i=0;i<chart.labels;++i)counts[i]=chart.counts[i];
    uint64_t M=chart.domain;
    for(unsigned i=0;i<chart.n;++i){
        const unsigned remaining=chart.n-i;
        for(unsigned token=0;token<chart.labels;++token){
            const uint64_t block=part(M,counts[token],remaining);
            if(rank>=block){rank-=block;continue;}
            values[i]=uint8_t(token);--counts[token];M=block;break;
        }
    }
}
TERNARY_HD inline uint64_t encode(const Chart& chart,const uint8_t* values,const uint8_t* move){
    uint8_t counts[max_degree];
    for(unsigned i=0;i<chart.labels;++i)counts[i]=chart.counts[i];
    uint64_t M=chart.domain,rank=0;
    for(unsigned i=0;i<chart.n;++i){
        unsigned token=values[move?move[i]:i],lower=0;
        for(unsigned j=0;j<token;++j)lower+=counts[j];
        const unsigned remaining=chart.n-i;
        rank+=part(M,lower,remaining);
        M=part(M,counts[token],remaining);--counts[token];
    }
    return rank;
}
}
#undef TERNARY_HD

#pragma once
// Research-only bit-plane alternative; not selected in the native runtime.
#include "ternary_permutation_index.hpp"
namespace mgbfs::ternary_permutation {
struct PlaneChart:Chart {
    uint32_t planes[5]{};
    unsigned plane_count=0;
};
inline void initialize_chart(PlaneChart& chart){
    for(auto& p:chart.planes)p=0;
    chart.plane_count=0;
    for(unsigned i=0;i<chart.labels;++i){
        unsigned count=chart.counts[i],b=0;
        while(count){
            if(count&1u)chart.planes[b]|=1u<<i;
            count>>=1;++b;
        }
        if(b>chart.plane_count)chart.plane_count=b;
    }
}
template<unsigned Bits>
struct CountPlanes {
    uint32_t p[Bits];
    explicit CountPlanes(const PlaneChart& chart){
        for(unsigned b=0;b<Bits;++b)p[b]=chart.planes[b];
    }
    unsigned below(unsigned token)const{
        uint32_t mask=(1u<<token)-1;unsigned out=0;
        for(unsigned b=0;b<Bits;++b)
            out+=graded_permutation::popcount(p[b]&mask)<<b;
        return out;
    }
    unsigned at(unsigned token)const{
        unsigned out=0;
        for(unsigned b=0;b<Bits;++b)out|=((p[b]>>token)&1u)<<b;
        return out;
    }
    void decrement(unsigned token){
        const uint32_t bit=1u<<token;
        for(unsigned b=0;b<Bits;++b){
            const bool borrow=(p[b]&bit)==0;
            p[b]^=bit;
            if(!borrow)break;
        }
    }
    unsigned only_token()const{
        uint32_t mask=0;for(unsigned b=0;b<Bits;++b)mask|=p[b];
        return graded_permutation::nth(mask,0);
    }
};
template<unsigned Bits>
inline void decode_multiset(const PlaneChart& chart,uint64_t rank,uint8_t* values){
    CountPlanes<Bits> counts(chart);
    uint64_t M=chart.domain;
    for(unsigned i=0;i<chart.n;++i){
        if(M==1){
            const uint8_t token=uint8_t(counts.only_token());
            for(;i<chart.n;++i)values[i]=token;
            return;
        }
        const ProportionalBlocks blocks(M,chart.n-i);
        // All cumulative multiplicity boundaries are integer counts of
        // permutations. Select the first boundary strictly above rank.
        unsigned lo=0,hi=chart.labels;
        while(lo<hi){
            const unsigned mid=(lo+hi)/2;
            if(rank<blocks.prefix(counts.below(mid+1)))hi=mid;
            else lo=mid+1;
        }
        const unsigned token=lo;
        rank-=blocks.prefix(counts.below(token));
        M=blocks.prefix(counts.at(token));
        counts.decrement(token);
        values[i]=uint8_t(token);
    }
}
template<unsigned Bits>
inline uint64_t encode_multiset(const PlaneChart& chart,const uint8_t* values,const uint8_t* move){
    CountPlanes<Bits> counts(chart);
    uint64_t M=chart.domain,rank=0;
    for(unsigned i=0;i<chart.n&&M>1;++i){
        const unsigned token=values[move?move[i]:i];
        const ProportionalBlocks blocks(M,chart.n-i);
        rank+=blocks.prefix(counts.below(token));
        M=blocks.prefix(counts.at(token));counts.decrement(token);
    }
    return rank;
}
// The proportional prefix boundaries are exact integers. Hence selecting
// a multiset token is equivalent to selecting the floor(rank*m/M)-th
// remaining occurrence. Avoid any per-token multinomial division.
inline uint64_t high_product(uint64_t x,uint64_t y){
    return uint64_t((__uint128_t(x)*y)>>64);
}
inline unsigned scaled_occurrence(uint64_t rank,uint64_t M,unsigned m){
    if(rank<=UINT64_MAX/m)return unsigned((rank*m)/M);
    const uint64_t hi=high_product(rank,m),lo=rank*m;
    unsigned first=0,last=m;
    while(first+1<last){
        unsigned mid=(first+last)/2;
        uint64_t h=high_product(M,mid),l=M*mid;
        if(h<hi||(h==hi&&l<=lo))first=mid;
        else last=mid;
    }
    return first;
}
// Approximate only the small ordinal, then certify it by integer
// product inequalities. Float rounding never determines the returned rank.
inline unsigned scaled_occurrence_certified(uint64_t rank,uint64_t M,unsigned m){
    unsigned t=unsigned((float(rank)*float(m))/float(M));
    if(t>=m)t=m-1;
    const uint64_t lo=rank*m;
    if(M<=UINT64_MAX/m){
        while(M*t>lo)--t;
        while(t+1<m&&M*(t+1)<=lo)++t;
        return t;
    }
    const uint64_t hi=high_product(rank,m);
    auto le=[&](unsigned j){
        uint64_t h=high_product(M,j),l=M*j;
        return h<hi||(h==hi&&l<=lo);
    };
    while(!le(t))--t;
    while(t+1<m&&le(t+1))++t;
    return t;
}
inline void decode_scaled(const Chart& chart,uint64_t rank,uint8_t* values){
    uint8_t counts[max_degree];
    for(unsigned i=0;i<chart.labels;++i)counts[i]=chart.counts[i];
    uint64_t M=chart.domain;
    for(unsigned i=0;i<chart.n;++i){
        const unsigned m=chart.n-i;
        unsigned occ=scaled_occurrence_certified(rank,M,m),lower=0,token=0;
        for(;token<chart.labels;++token){
            if(occ<counts[token])break;
            occ-=counts[token];lower+=counts[token];
        }
        const ProportionalBlocks blocks(M,m);
        rank-=blocks.prefix(lower);M=blocks.prefix(counts[token]);
        values[i]=uint8_t(token);--counts[token];
    }
}

}

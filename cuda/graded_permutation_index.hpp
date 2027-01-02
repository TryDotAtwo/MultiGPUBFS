#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define GRADING_HD __host__ __device__
#else
#define GRADING_HD
#endif
namespace mgbfs::graded_permutation {
constexpr unsigned max_degree=20;
GRADING_HD inline uint64_t factorial(unsigned n) {
    uint64_t out=1; for(unsigned i=2;i<=n;++i) out*=i; return out;
}
GRADING_HD inline unsigned popcount(uint32_t v) {
#ifdef __CUDA_ARCH__
    return __popc(v);
#else
    unsigned p=0;while(v){v&=v-1;++p;}return p;
#endif
}
GRADING_HD inline unsigned nth(uint32_t mask,unsigned digit) {
    while(digit--)mask&=mask-1;
#ifdef __CUDA_ARCH__
    return __ffs(mask)-1;
#else
    unsigned j=0;while(!(mask&1u)){++j;mask>>=1;}return j;
#endif
}
// Two consecutive lexicographic permutations share every token except
// their final two; those two arrangements have opposite signs.
GRADING_HD inline void decode(unsigned n,uint64_t index,unsigned color,uint8_t* values) {
    uint32_t remaining=(1u<<n)-1;
    uint64_t rank=2*index,scale=factorial(n-1);
    unsigned parity=0;
    for(unsigned i=0;i+2<n;++i) {
        unsigned d=unsigned(rank/scale); rank%=scale;
        parity^=d&1; unsigned v=nth(remaining,d);
        values[i]=uint8_t(v);remaining^=1u<<v;scale/=n-i-1;
    }
    unsigned d=parity^color;
    values[n-2]=uint8_t(nth(remaining,d));remaining^=1u<<values[n-2];
    values[n-1]=uint8_t(nth(remaining,0));
}
GRADING_HD inline uint64_t encode(unsigned n,const uint8_t* values,const uint8_t* move) {
    uint64_t rank=0;uint32_t remaining=(1u<<n)-1;
    for(unsigned i=0;i<n;++i) {
        uint32_t bit=1u<<values[move[i]];
        rank=rank*(n-i)+popcount(remaining&(bit-1));
        remaining^=bit;
    }
    return rank/2;
}
GRADING_HD inline uint64_t physical_rank(unsigned n,const uint8_t* values) {
    uint64_t rank=0;uint32_t remaining=(1u<<n)-1;
    for(unsigned i=0;i<n;++i) {
        uint32_t bit=1u<<values[i];rank=rank*(n-i)+popcount(remaining&(bit-1));
        remaining^=bit;
    }
    return rank;
}
}
#undef GRADING_HD

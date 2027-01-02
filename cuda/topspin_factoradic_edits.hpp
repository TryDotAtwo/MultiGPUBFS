#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define MGBFS_RANK_EDIT_HD __host__ __device__
#else
#define MGBFS_RANK_EDIT_HD
#endif

namespace mgbfs::topspin::rank_edits {

// The rank of a permutation of m distinct symbols is a mixed-radix
// Lehmer word. Swapping positions i and i+1 changes only those digits.
// Remaining suffix symbols and all earlier digits are unchanged.
MGBFS_RANK_EDIT_HD constexpr uint64_t factorial(unsigned n) {
    uint64_t out=1;
    for(unsigned k=2;k<=n;++k) out*=k;
    return out;
}

template<class UInt>
MGBFS_RANK_EDIT_HD constexpr UInt adjacent(UInt rank,unsigned length,unsigned position) {
    const unsigned radix=length-position;
    const UInt low=UInt(factorial(radix-2));
    const UInt high=low*(radix-1);
    const UInt a=(rank/high)%radix;
    const UInt b=(rank/low)%(radix-1);
    const UInt new_a=b+UInt(a<=b);
    const UInt new_b=a-UInt(a>b);
    return rank-a*high-b*low+new_a*high+new_b*low;
}

// adj is the independently checked physical cyclic adjacent exchange:
// adj-1 and adj mod n. A nonzero label flag is derived from the complete
// original permutation row, not its name. Only exchanges wholly within
// the canonical middle word can retain the oriented endpoint pair.
template<unsigned N,class UInt>
MGBFS_RANK_EDIT_HD constexpr bool dihedral(UInt ring,unsigned phase,unsigned adj,uint64_t& target) {
    if constexpr(N<5) return false;
    if(!adj||adj>N||phase>=2*N) return false;
    const unsigned anchor=phase%N;
    const unsigned first=adj-1,second=adj%N;
    const bool reversed=phase>=N;
    const unsigned a=reversed?(N+anchor-first)%N:(N+first-anchor)%N;
    const unsigned b=reversed?(N+anchor-second)%N:(N+second-anchor)%N;
    const unsigned lo=a<b?a:b,hi=a>b?a:b;
    if(lo<2||hi>=N-1||hi!=lo+1) return false;
    constexpr UInt span=UInt(factorial(N-3));
    const UInt lex=ring%span;
    // Pair index and physical anchor/orientation are unchanged.
    target=uint64_t(ring-lex+adjacent(lex,N-3,lo-2))*(2*N)+phase;
    return true;
}

// Multiset counts use the native four-bit multiplicity word. Its total
// is at most 15, so the packed prefix sums cannot carry between nibbles.
MGBFS_RANK_EDIT_HD inline unsigned lower_count(uint64_t counts,unsigned token) {
    const unsigned shift=4*(token-2);
    return unsigned(((counts&((uint64_t{1}<<shift)-1))*0x1111111111111111ull)>>60);
}

MGBFS_RANK_EDIT_HD inline unsigned first_set(uint64_t nonzero) {
#if defined(__CUDA_ARCH__)
    return unsigned(__ffsll(nonzero)-1);
#elif defined(__GNUC__) || defined(__clang__)
    return unsigned(__builtin_ctzll(nonzero));
#else
    unsigned i=0;
    while(!(nonzero&1)){nonzero>>=1;++i;}
    return i;
#endif
}

MGBFS_RANK_EDIT_HD inline uint64_t multiset_span(uint64_t counts,unsigned remaining) {
    uint64_t span=factorial(remaining);
    // Only multiplicities >=2 have a nontrivial factorial divisor.
    for(uint64_t repeated=counts&0xeeeeeeeeeeeeeeeeull;repeated;) {
        const unsigned shift=first_set(repeated)&~3u;
        span/=factorial(unsigned((counts>>shift)&15));
        repeated &= ~(uint64_t{15}<<shift);
    }
    return span;
}

// Closed-form difference rank(b,a)-rank(a,b) for a<b, with c the
// multiplicities of the unchanged suffix immediately before the pair.
// Both old/new prefix and the post-pair suffix are identical. Each
// individual lexicographic contribution is integral, hence so is this
// combined quotient. With at most 15 suffix letters the numerator fits
// uint64_t (15!*15^2). Return its positive magnitude.
MGBFS_RANK_EDIT_HD inline uint64_t multiset_pair_delta(uint64_t counts,unsigned remaining,
                                                       unsigned a,unsigned b) {
    if(a==b)return 0;
    if(a>b){const unsigned x=a;a=b;b=x;}
    const uint64_t la=lower_count(counts,a),lb=lower_count(counts,b);
    const uint64_t ca=(counts>>(4*(a-2)))&15,cb=(counts>>(4*(b-2)))&15;
    const uint64_t terms=uint64_t(remaining-1)*(lb-la)+cb*la-ca*(lb-1);
    return multiset_span(counts,remaining)*terms/(remaining*(remaining-1));
}

// In the native multiset chart, anchor tokens 0,1 determine the frame;
// when antipodal, the additional singleton 2 fixes orientation. Retain
// the old ring ordinal iff neither touched position is an anchor.
// The packed ring was already needed by the multiset crossing path.
// Cheaply recover actual suffix multiplicities from the shorter side.
template<unsigned N,class Tokens>
MGBFS_RANK_EDIT_HD inline bool multiset_dihedral(uint64_t ring,unsigned phase,unsigned adj,
        unsigned distance,uint64_t initial,const Tokens& packed,uint64_t& target) {
    if(!adj||adj>N||phase>=2*N||distance<1||distance>N/2)return false;
    const unsigned anchor=phase%N,first=adj-1,second=adj%N;
    const bool reversed=phase>=N;
    const unsigned a=reversed?(N+anchor-first)%N:(N+first-anchor)%N;
    const unsigned b=reversed?(N+anchor-second)%N:(N+second-anchor)%N;
    const unsigned lo=a<b?a:b,hi=a>b?a:b;
    if(!lo||hi!=lo+1||lo==distance||hi==distance)return false;
    const unsigned x=packed.get(lo),y=packed.get(hi);
    const bool antipodal=N%2==0&&2*distance==N;
    if(x==y){target=ring*(2*N)+phase;return true;}
    if(antipodal&&(x==2||y==2))return false;
    const unsigned first_token=antipodal?3:2;
    const unsigned before=lo-1,after=N-hi-1;
    const unsigned reads=(before<after?before:after)+2;
    const unsigned full_digits=N-3-unsigned(antipodal);
    // Do not buy a local rank edit with no strict reduction in actual
    // mandatory token reads. The division count is also smaller; real
    // speed still belongs to the matched-pilot selector.
    if(reads>=full_digits)return false;
    unsigned remaining=N-first_token;
    uint64_t counts=antipodal?initial-1:initial;
    if(before<after) {
        for(unsigned i=1;i<lo;++i) {
            const unsigned v=packed.get(i);
            if(v<first_token)continue;
            counts-=uint64_t{1}<<(4*(v-2));--remaining;
        }
    } else {
        // The two pair symbols are already read and necessarily nonanchors.
        counts=(uint64_t{1}<<(4*(x-2)))+(uint64_t{1}<<(4*(y-2)));
        remaining=2;
        for(unsigned i=hi+1;i<N;++i) {
            const unsigned v=packed.get(i);
            if(v<first_token)continue;
            counts+=uint64_t{1}<<(4*(v-2));++remaining;
        }
    }
    const uint64_t delta=multiset_pair_delta(counts,remaining,x,y);
    target=(x<y?ring+delta:ring-delta)*(2*N)+phase;
    return true;
}

} // namespace mgbfs::topspin::rank_edits
#undef MGBFS_RANK_EDIT_HD

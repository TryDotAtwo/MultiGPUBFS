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

} // namespace mgbfs::topspin::rank_edits
#undef MGBFS_RANK_EDIT_HD

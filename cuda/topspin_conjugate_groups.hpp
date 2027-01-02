#pragma once

#include <cstdint>
#include <map>
#include <vector>

#if defined(__CUDACC__)
#define MGBFS_PHASE_HD __host__ __device__
#else
#define MGBFS_PHASE_HD
#endif

namespace mgbfs::topspin::phase_groups {

// Exactly the existing native limits: degree <=17, off-orbit labels <=16.
constexpr unsigned max_degree=17,max_moves=16,max_pairs=2*max_degree*max_moves;
struct Groups {
    uint16_t next[max_pairs]{};
    uint32_t pair_count=0,unique=0;
};
static_assert(sizeof(Groups)==1096,"dihedral conjugate descriptor ABI v1");

MGBFS_PHASE_HD inline unsigned apply(unsigned n,unsigned phase,unsigned slot) {
    return (phase%n+(phase>=n?n-slot:slot))%n;
}
MGBFS_PHASE_HD inline unsigned inverse(unsigned n,unsigned phase,unsigned x) {
    return phase>=n?(n+phase%n-x)%n:(n+x-phase%n)%n;
}
MGBFS_PHASE_HD inline unsigned relative(unsigned n,unsigned parent,unsigned target) {
    return inverse(n,parent,target%n)+n*((parent>=n)!=(target>=n));
}
MGBFS_PHASE_HD inline unsigned compose(unsigned n,unsigned parent,unsigned delta) {
    return apply(n,parent,delta%n)+n*((parent>=n)!=(delta>=n));
}

// Group the complete actual conjugated source rows. Equality here is
// equality of every permutation entry, not a digest or family signature.
// Each equivalence class is a circular list of original phase/label IDs.
template<class Move>
Groups build(unsigned n,unsigned count,const Move& moves) {
    Groups out;
    if(n<1||n>max_degree||count>max_moves)return out;
    out.pair_count=2*n*count;
    std::map<std::vector<unsigned>,std::vector<unsigned>> classes;
    for(unsigned phase=0;phase<2*n;++phase)for(unsigned g=0;g<count;++g) {
        std::vector<unsigned> normalized(n);
        for(unsigned s=0;s<n;++s)
            normalized[s]=inverse(n,phase,moves[g][apply(n,phase,s)]);
        classes[normalized].push_back(phase*count+g);
    }
    out.unique=classes.size();
    for(const auto& entry:classes) {
        const auto& ids=entry.second;
        for(unsigned i=0;i<ids.size();++i)
            out.next[ids[i]]=uint16_t(ids[(i+1)%ids.size()]);
    }
    return out;
}

// A pair is a leader exactly when no earlier member of its class is
// active in this actual frontier word; inactive pairs confer no reuse.
MGBFS_PHASE_HD inline bool leader(const Groups& groups,unsigned count,uint64_t active,unsigned pair) {
    for(unsigned p=groups.next[pair];p!=pair;p=groups.next[p])
        if(p<pair&&(active&(uint64_t{1}<<(p/count))))return false;
    return true;
}

// For physical source frame H and normalized target frame K, the
// new physical frame is H K. All class members have the same K and
// destination ring. Combine destination phases for exact BFS set union.
MGBFS_PHASE_HD inline uint64_t target_phases(const Groups& groups,unsigned n,unsigned count,
                              uint64_t active,unsigned pair,unsigned target_phase) {
    const unsigned delta=relative(n,pair/count,target_phase);
    uint64_t out=0;
    unsigned p=pair;
    do {
        const unsigned phase=p/count;
        if(active&(uint64_t{1}<<phase))out|=uint64_t{1}<<compose(n,phase,delta);
        p=groups.next[p];
    }while(p!=pair);
    return out;
}

} // namespace mgbfs::topspin::phase_groups
#undef MGBFS_PHASE_HD

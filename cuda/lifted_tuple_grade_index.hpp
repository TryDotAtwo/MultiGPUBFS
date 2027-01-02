#pragma once
#include <cstdint>
#include <limits>
#include <vector>
#include <stdexcept>
#ifdef __CUDACC__
#define LIFTED_HD __host__ __device__
#else
#define LIFTED_HD
#endif
namespace mgbfs::lifted_tuple_grade {
constexpr unsigned max_digits=63; // implementation-local stack contract
struct Chart {
    uint32_t n=0,m=0,labels=0,states=0,edges_count=0,phase_count=0;
    uint64_t domain=0,class_size=0,suffix_count=0;
    const uint32_t *radices=nullptr,*phase_offsets=nullptr,*phases=nullptr;
    const uint32_t *starts=nullptr,*offsets=nullptr,*levels=nullptr,*shifts=nullptr,*edges=nullptr;
    const uint64_t *suffix=nullptr;
};
LIFTED_HD inline uint32_t sub(uint32_t a,uint32_t b,uint32_t m){
    return uint32_t((uint64_t(a)+m-b)%m);
}
LIFTED_HD inline uint32_t phase(const Chart& c,unsigned i,unsigned d){return c.phases[c.phase_offsets[i]+d];}
LIFTED_HD inline uint64_t suffix(const Chart& c,unsigned i,unsigned g){return c.suffix[uint64_t(i)*c.m+g];}
LIFTED_HD inline uint64_t before(const Chart& c,unsigned i,unsigned d,unsigned g){
    uint64_t rank=0;
    for(unsigned j=0;j<d;++j)rank+=suffix(c,i+1,sub(g,phase(c,i,j),c.m));
    return rank;
}
LIFTED_HD inline void unrank(const Chart& c,uint32_t g,uint64_t rank,uint32_t* digits){
    for(unsigned i=0;i<c.n;++i){
        for(unsigned d=0;d<c.radices[i];++d){
            auto next=sub(g,phase(c,i,d),c.m);auto count=suffix(c,i+1,next);
            if(rank<count){digits[i]=d;g=next;break;}
            rank-=count;
        }
    }
}
LIFTED_HD inline uint64_t rank(const Chart& c,const uint32_t* digits,uint32_t g){
    uint64_t v=0;
    for(unsigned i=0;i<c.n;++i){
        auto d=digits[i];v+=before(c,i,d,g);g=sub(g,phase(c,i,d),c.m);
    }
    return v;
}
LIFTED_HD inline uint64_t raw_ordinal(const Chart& c,const uint32_t* digits){
    uint64_t value=0;for(unsigned i=0;i<c.n;++i)value=value*c.radices[i]+digits[i];return value;
}
LIFTED_HD inline uint64_t action_rank(const Chart& c,const uint32_t* digits,uint32_t grade,unsigned label,uint32_t shift){
    uint64_t v=0;uint32_t state=c.starts[label],g=uint32_t((uint64_t(grade)+shift)%c.m);
    for(unsigned i=0;i<c.n;++i){
        uint64_t edge=uint64_t(c.offsets[state])+digits[i];
        auto d=c.edges[2*edge];state=c.edges[2*edge+1];
        v+=before(c,i,d,g);g=sub(g,phase(c,i,d),c.m);
    }
    return v;
}
LIFTED_HD inline uint64_t predecessor_rank(const Chart& c,const uint32_t* digits,uint32_t target_grade,unsigned label){return action_rank(c,digits,target_grade,label,c.m-1);}
// Validate the finite transducer and arithmetic layout independently.
// Source-to-chart equivalence and positive return witnesses are separate
// host algebraic proofs; this function does not claim them from a table.
inline bool validate(const Chart& c,bool (*stop)(void*)=nullptr,void* context=nullptr,uint32_t expected_shift=UINT32_MAX){
    auto check=[&](){if(stop&&stop(context))throw std::runtime_error("lifted return proof deferred");};
    if(c.n==0||c.n>max_digits||c.m<2||!c.labels||!c.states||!c.domain||!c.class_size||
       !c.radices||!c.phase_offsets||!c.phases||!c.starts||!c.offsets||
       !c.levels||!c.shifts||!c.edges||!c.suffix)return false;
    if(c.suffix_count!=uint64_t(c.n+1)*c.m||c.phase_offsets[0]!=0||c.levels[0]!=c.n||
       c.offsets[0]!=0||c.shifts[0]!=0)return false;
    uint64_t D=1,off=0;
    for(unsigned i=0;i<c.n;++i){
        check();auto r=c.radices[i];
        if(!r||D>UINT64_MAX/r||off+r>c.phase_count)return false;
        D*=r;off+=r;
        if(c.phase_offsets[i+1]!=off||phase(c,i,0)!=0)return false;
        for(unsigned d=0;d<r;++d)if(phase(c,i,d)>=c.m)return false;
    }
    if(off!=c.phase_count||D!=c.domain||D%c.m||D/c.m!=c.class_size)return false;
    for(unsigned g=0;g<c.m;++g)if(suffix(c,c.n,g)!=(g==0))return false;
    uint64_t suffix_domain=1;
    for(unsigned k=c.n;k;--k){
        unsigned i=k-1;suffix_domain*=c.radices[i];
        for(unsigned g=0;g<c.m;++g){
            check();uint64_t count=0;
            for(unsigned d=0;d<c.radices[i];++d){
                auto n=suffix(c,i+1,sub(g,phase(c,i,d),c.m));
                if(n>suffix_domain-count)return false;count+=n;
            }
            if(count!=suffix(c,i,g))return false;
        }
    }
    for(unsigned g=0;g<c.m;++g)if(suffix(c,0,g)!=c.class_size)return false;
    off=0;
    for(unsigned s=1;s<c.states;++s){
        check();auto i=c.levels[s],shift=c.shifts[s];
        if(i>=c.n||shift>=c.m||c.offsets[s]!=off)return false;
        auto r=c.radices[i];if(off+r>c.edges_count)return false;
        std::vector<uint8_t> seen(r);
        for(unsigned d=0;d<r;++d){
            auto y=c.edges[2*(off+d)],next=c.edges[2*(off+d)+1];
            if(y>=r||seen[y]||next>=c.states||c.levels[next]!=i+1||c.shifts[next]>=c.m)return false;
            seen[y]=1;
            if((uint64_t(phase(c,i,y))+c.shifts[next]+c.m-phase(c,i,d))%c.m!=shift)return false;
        }
        off+=r;
    }
    if(off!=c.edges_count)return false;
    if(expected_shift==UINT32_MAX)expected_shift=c.m-1;
    if(expected_shift>=c.m)return false;
    for(unsigned j=0;j<c.labels;++j){
        auto s=c.starts[j];if(s>=c.states||c.levels[s]!=0||c.shifts[s]!=expected_shift)return false;
    }
    return true;
}
}
#undef LIFTED_HD

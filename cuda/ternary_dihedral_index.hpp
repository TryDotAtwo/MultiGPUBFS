#pragma once
#include <cstdint>
#include "topspin_factoradic_edits.hpp"
#if defined(__CUDACC__)
#define TDIH_HD __host__ __device__
#else
#define TDIH_HD
#endif
namespace mgbfs::ternary_dihedral {
constexpr unsigned degree_limit=17;
using mgbfs::topspin::rank_edits::factorial;
using mgbfs::topspin::rank_edits::first_set;
using mgbfs::topspin::rank_edits::lower_count;
struct Chart {
    unsigned n=0,labels=0;
    uint8_t counts[degree_limit]{};
    uint64_t domain=0,suffix_count=0,packed_counts=0;
};
TDIH_HD inline bool initialize(Chart& c){
    if(c.n<3||c.n>degree_limit||c.labels<2||c.labels>c.n||
       c.counts[0]!=1||c.counts[1]!=1||(!(c.n&1)&&c.counts[2]!=1))return false;
    unsigned total=0;c.domain=factorial(c.n);c.suffix_count=factorial(c.n-2);c.packed_counts=0;
    for(unsigned i=0;i<c.labels;++i){
        unsigned amount=c.counts[i];
        if(!amount||amount>15)return false;
        total+=amount;c.domain/=factorial(amount);
        if(i>=2){c.suffix_count/=factorial(amount);c.packed_counts|=uint64_t(amount)<<(4*(i-2));}
    }
    return total==c.n&&c.domain%(2*c.n)==0;
}
struct Move {
    uint8_t kind=0,axis=0,adjacent=0; // 1 rotation, 2 reflection, 0 crossing
};
TDIH_HD inline Move classify(unsigned n,const uint8_t* row){
    Move m{};bool shift=true,reflect=true;unsigned changed=0,first=0,last=0;
    for(unsigned i=0;i<n;++i){
        shift&=row[i]==(i+row[0])%n;
        reflect&=row[i]==(n+row[0]-i)%n;
        if(row[i]!=i){if(!changed)first=i;last=i;++changed;}
    }
    if(shift||reflect){m.kind=shift?1:2;m.axis=row[0];}
    if(changed==2){
        if(last==first+1)m.adjacent=uint8_t(first+1);
        else if(!first&&last==n-1)m.adjacent=uint8_t(n);
    }
    return m;
}
TDIH_HD inline unsigned position(unsigned n,unsigned physical,unsigned anchor,bool reverse){
    return reverse?(n+anchor-physical)%n:(n+physical-anchor)%n;
}
TDIH_HD inline unsigned physical(unsigned n,unsigned canonical,unsigned anchor,bool reverse){
    return (anchor+(reverse?n-canonical:canonical))%n;
}
TDIH_HD inline void rank_digit(unsigned token,unsigned remaining,uint64_t& counts,uint64_t& span,uint64_t& rank){
    unsigned shift=4*(token-2),amount=(counts>>shift)&15;
    rank+=span*lower_count(counts,token)/remaining;
    span=span*amount/remaining;counts-=uint64_t{1}<<shift;
}
TDIH_HD inline unsigned unrank_digit(unsigned remaining,uint64_t& counts,uint64_t& span,uint64_t& rank){
    // N-2 <= 15: every packed cumulative prefix fits four bits.
    const unsigned threshold=unsigned(rank*remaining/span)+1;
    constexpr uint64_t ones=0x1111111111111111ull,high=8*ones;
    const uint64_t prefix=counts*ones;
    const uint64_t ge_low=(prefix|high)-(threshold&7u)*ones;
    const uint64_t matches=high&(threshold<8?prefix|ge_low:prefix&ge_low);
    const unsigned shift=first_set(matches)-3;
    const unsigned amount=(counts>>shift)&15;
    const unsigned before=((prefix>>shift)&15)-amount;
    rank-=span*before/remaining;span=span*amount/remaining;
    counts-=uint64_t{1}<<shift;
    return 2+shift/4;
}
struct Frame {
    uint64_t ring=0,lex=0,span=0;
    unsigned anchor=0,distance=0,third=0,length=0;
    bool reverse=false;
};
TDIH_HD inline Frame frame(const Chart& c,uint64_t id){
    Frame f{};f.ring=id/(2*c.n);unsigned phase=id%(2*c.n);
    f.anchor=phase%c.n;f.reverse=phase>=c.n;
    f.distance=unsigned(f.ring/c.suffix_count)+1;
    f.lex=f.ring%c.suffix_count;f.span=c.suffix_count;f.length=c.n-2;
    if(2*f.distance==c.n){
        f.span/=f.length;--f.length;
        f.third=unsigned(f.lex/f.span)+1;f.lex%=f.span;
    }
    return f;
}
TDIH_HD inline void decode_ring(const Chart& c,const Frame& f,uint8_t* canonical){
    uint64_t counts=c.packed_counts,span=f.span,rank=f.lex;
    unsigned remaining=f.length;canonical[0]=0;canonical[f.distance]=1;
    if(f.third){canonical[f.third]=2;--counts;}
    for(unsigned j=1;j<c.n;++j){
        if(j==f.distance||j==f.third)continue;
        canonical[j]=uint8_t(unrank_digit(remaining--,counts,span,rank));
    }
}
TDIH_HD inline void decode(const Chart& c,uint64_t id,uint8_t* out){
    Frame f=frame(c,id);uint8_t canonical[degree_limit]{};
    decode_ring(c,f,canonical);
    for(unsigned i=0;i<c.n;++i)out[i]=canonical[position(c.n,i,f.anchor,f.reverse)];
}
TDIH_HD inline uint64_t encode(const Chart& c,const uint8_t* state){
    unsigned a=0,b=0,t=0;
    for(unsigned i=0;i<c.n;++i){
        if(state[i]==0)a=i;else if(state[i]==1)b=i;else if(state[i]==2)t=i;
    }
    const unsigned separation=(c.n+b-a)%c.n;
    unsigned d=separation,third=0;bool reverse=separation>c.n/2;
    uint64_t span=c.suffix_count,counts=c.packed_counts,rank=0;
    unsigned remaining=c.n-2;
    if(2*separation==c.n){
        unsigned delta=(c.n+t-a)%c.n;reverse=delta>c.n/2;
        third=reverse?c.n-delta:delta;
        span/=remaining--;--counts;rank=uint64_t(third-1)*span;
    }else if(reverse)d=c.n-separation;
    for(unsigned j=1;j<c.n;++j){
        if(j==d||j==third)continue;
        rank_digit(state[physical(c.n,j,a,reverse)],remaining--,counts,span,rank);
    }
    return ((d-1)*c.suffix_count+rank)*(2*c.n)+a+(reverse?c.n:0);
}
enum class Work : uint8_t { phase, direct, crossing };
struct Transition {
    Frame f;
    uint8_t canonical[degree_limit]{};
    bool decoded=false;
    TDIH_HD explicit Transition(const Chart& c,uint64_t id):f(frame(c,id)){}
    TDIH_HD void ensure(const Chart& c){if(!decoded){decode_ring(c,f,canonical);decoded=true;}}
    TDIH_HD uint64_t neighbor(const Chart& c,const uint8_t* row,Move info,Work* work=nullptr){
        const unsigned n=c.n;
        const uint64_t phase=f.anchor+(f.reverse?n:0);
        if(info.kind){
            unsigned anchor=info.kind==1?(n+f.anchor-info.axis)%n:(n+info.axis-f.anchor)%n;
            bool reverse=f.reverse^(info.kind==2);
            if(work)*work=Work::phase;
            return f.ring*(2*n)+anchor+(reverse?n:0);
        }
        if(info.adjacent){
            const unsigned x=position(n,info.adjacent-1,f.anchor,f.reverse),
                           y=position(n,info.adjacent%n,f.anchor,f.reverse);
            const unsigned lo=x<y?x:y,hi=x<y?y:x;
            if(lo&&hi==lo+1&&lo!=f.distance&&hi!=f.distance&&lo!=f.third&&hi!=f.third){
                const unsigned pos=lo-1-unsigned(f.distance<lo)-unsigned(f.third&&f.third<lo);
                const uint64_t base=f.ring-f.lex;
                uint64_t next=f.lex;
                if(c.labels==n)
                    next=mgbfs::topspin::rank_edits::adjacent(f.lex,f.length,pos);
                else{
                    ensure(c);
                    const unsigned a=canonical[lo],b=canonical[hi];
                    if(a!=b){
                        uint64_t counts=c.packed_counts;
                        if(f.third)--counts;
                        // Read the shorter side of the actual rank suffix.
                        unsigned remaining=f.length-pos;
                        if(pos<remaining){
                            for(unsigned j=1;j<lo;++j)if(j!=f.distance&&j!=f.third)
                                counts-=uint64_t{1}<<(4*(canonical[j]-2));
                        }else{
                            counts=0;
                            for(unsigned j=lo;j<n;++j)if(j!=f.distance&&j!=f.third)
                                counts+=uint64_t{1}<<(4*(canonical[j]-2));
                        }
                        uint64_t delta=mgbfs::topspin::rank_edits::multiset_pair_delta(counts,remaining,a,b);
                        next=a<b?next+delta:next-delta;
                    }
                }
                if(work)*work=Work::direct;
                return (base+next)*(2*n)+phase;
            }
        }
        ensure(c);uint8_t next[degree_limit]{};
        for(unsigned i=0;i<n;++i)next[i]=canonical[position(n,row[i],f.anchor,f.reverse)];
        if(work)*work=Work::crossing;
        return encode(c,next);
    }
};
}
#undef TDIH_HD

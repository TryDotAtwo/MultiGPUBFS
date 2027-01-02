#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
namespace mgbfs::graded_layer_cost {
using Clock=std::chrono::steady_clock;
enum Field : unsigned {
    TOTAL,SAMPLE,PREPARE,PUSH,CLEAR,PULL,COUNT,
    PREPARE_WORDS,SNAPSHOT_BYTES,COPY_WORDS,SOURCE_WORDS,PUSH_EDGES,PULL_WORDS,PULL_NEUTRAL,CLEAR_OLD,
    OLD,CURRENT,FOLLOWING,MODE,KIND,DECISION,PUSH_LO,PUSH_HI,PULL_LO,PULL_HI,
    PREP_MASK_LO,PREP_MASK_HI,CHUNK_MASK_LO,CHUNK_MASK_HI,PREP_FAILED,WIDTH
};
inline uint64_t elapsed(Clock::time_point t){
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count());
}
inline uint64_t add(uint64_t a,uint64_t b){return b>UINT64_MAX-a?UINT64_MAX:a+b;}
inline uint64_t mul(uint64_t a,uint64_t b){return a&&b>UINT64_MAX/a?UINT64_MAX:a*b;}
struct Row {
    uint64_t* out;
    std::array<uint64_t,WIDTH> v{};
    Clock::time_point start{},mark{};
    explicit Row(uint64_t* target):out(target){if(out)start=mark=Clock::now();}
    void phase(Field f){if(out){auto now=Clock::now();v[f]+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now-mark).count());mark=now;}}
    void restart(){if(out)mark=Clock::now();}
    void inc(Field f,uint64_t x){if(out)v[f]=add(v[f],x);}
    void mask(Field lo,unsigned rank){if(out)v[lo+(rank>=64)]|=uint64_t{1}<<(rank%64);}
    void finish(){if(out){v[TOTAL]=elapsed(start);std::copy(v.begin(),v.end(),out);}}
};
struct Envelope {
    uint64_t lo=UINT64_MAX,hi=0;
    bool valid()const{return hi!=0;}
#if defined(__SIZEOF_INT128__)
    static uint64_t scale(uint64_t t,uint64_t a,uint64_t b,bool ceil){
        const __uint128_t x=__uint128_t(t)*a;
        const __uint128_t y=x/b+(ceil&&x%b!=0);
        return y>UINT64_MAX?UINT64_MAX:uint64_t(y);
    }
    void observe(uint64_t t,uint64_t low_num,uint64_t low_den,uint64_t high_num,uint64_t high_den){
        if(!t||!low_den||!high_den)return;
        const uint64_t low=std::min(t,scale(t,low_num,low_den,false));
        const uint64_t high=std::max(t,scale(t,high_num,high_den,true));
        lo=std::min(lo,low);hi=std::max(hi,high);
    }
#endif
};
// Conditional same-invocation work-scaling envelope. Within one owner,
// one chart, and one zero/full-snapshot mode, fixed scan/setup work
// remains fixed. Label generation scales by actual edge count; inverse
// probes are only known to lie between N and k*N for N neutral states.
// Under a nonnegative additive cost model, every possible allocation of
// cost to fixed work and these counts yields the ratio interval below.
// Pool the full range across observations to preserve variation. This
// is a conditional forecast, not a deterministic timing bound.
inline bool prefer_pull(Row& current,const uint64_t* records,uint64_t layer,uint64_t p,uint64_t f,
    uint64_t C,uint64_t labels,uint32_t cap,unsigned kind){
#if !defined(__SIZEOF_INT128__)
    (void)current;(void)records;(void)layer;(void)p;(void)f;(void)C;(void)labels;(void)cap;(void)kind;
    return false; // do not manufacture non-exact arithmetic bounds
#else
    if(!current.out||!records||f<=cap||!labels||f>UINT64_MAX/labels||
        (kind!=2&&kind!=3)||C-p>UINT64_MAX/labels)return false;
    Envelope push,pull;
    const uint64_t edges=labels*f,N=C-p;
    for(uint64_t i=1;i<layer;++i){
        const uint64_t* r=records+i*WIDTH;
        if(r[CURRENT]<=cap||r[PREP_FAILED]||!r[TOTAL]||r[CURRENT]>C||r[OLD]>C)continue;
        if(r[MODE]==2&&r[KIND]==kind&&r[CURRENT]<=UINT64_MAX/labels){
            const uint64_t prev=labels*r[CURRENT];
            push.observe(r[TOTAL],edges,prev,edges,prev);
        }else if(r[MODE]==1&&(r[OLD]?3u:2u)==kind){
            const uint64_t prev=r[PULL_NEUTRAL];
            if(prev&&prev<=UINT64_MAX/labels)
                pull.observe(r[TOTAL],N,labels*prev,labels*N,prev);
        }
    }
    if(!push.valid()||!pull.valid())return false;
    current.v[PUSH_LO]=push.lo;current.v[PUSH_HI]=push.hi;
    current.v[PULL_LO]=pull.lo;current.v[PULL_HI]=pull.hi;
    if(pull.hi<push.lo){current.v[DECISION]=1;return true;}
    return false;
#endif
}
// Multi-age expansion forecasts split fixed setup, generation/sweep and
// retirement. A feature interval is scaled outward; zero observed
// support for newly possible work leaves the upper bound unbounded.
#if defined(__SIZEOF_INT128__)
struct PhaseBand {
    uint64_t time,lo,hi;
    explicit PhaseBand(uint64_t t):time(t),lo(t),hi(t){}
    void feature(uint64_t a,uint64_t b,uint64_t old_lo,uint64_t old_hi){
        if(!old_hi){if(b)hi=UINT64_MAX;return;}
        lo=std::min(lo,Envelope::scale(time,a,old_hi,false));
        if(!old_lo){if(b)hi=UINT64_MAX;}
        else hi=std::max(hi,Envelope::scale(time,b,old_lo,true));
    }
};
inline void pool(Envelope& out,uint64_t lo,uint64_t hi){
    out.lo=std::min(out.lo,lo);out.hi=std::max(out.hi,hi);
}
#endif
inline unsigned prefer_rolling_pull(Row& current,const uint64_t* records,const uint64_t* layers,
    uint64_t layer,uint64_t p,uint64_t R,uint64_t f,uint64_t C,uint64_t k,
    unsigned period,unsigned history,uint32_t cap,unsigned kind,bool bidirectional=false,bool logical_push=true){
#if !defined(__SIZEOF_INT128__)
    (void)current;(void)records;(void)layers;(void)layer;(void)p;(void)R;(void)f;(void)C;(void)k;
    (void)period;(void)history;(void)cap;(void)kind;(void)bidirectional;(void)logical_push;return 0;
#else
    if(!current.out||!records||!layers||history<=1||f<=cap||!k||f>UINT64_MAX/k||
        p>C||R>p||C-p>UINT64_MAX/k||(kind!=2&&kind!=3))return false;
    const uint64_t E=k*f,N=C-p,glo=f>p?f-p:0,ghi=std::min(E,N);
    if(glo>ghi)return false;
    const uint64_t age=uint64_t(history)*period;
    Envelope push,pull;
    for(uint64_t i=1;i<layer;++i){
        const auto* r=records+i*WIDTH;
        if(r[CURRENT]<=cap||r[PREP_FAILED]||r[PREP_MASK_LO]||r[PREP_MASK_HI]||
           !r[TOTAL]||r[CURRENT]>C||r[OLD]>C||r[CURRENT]>UINT64_MAX/k)continue;
        const uint64_t prevE=k*r[CURRENT],prevN=C-r[OLD],G=r[FOLLOWING],
            prevR=i>=age?layers[i-age]:0;
        if(G>std::min(prevE,prevN)||prevR>r[OLD]||prevN>UINT64_MAX/k)continue;
        if(r[MODE]==2&&r[KIND]==kind&&r[PUSH]&&r[PUSH]<=r[TOTAL]&&r[CLEAR]<=r[TOTAL]-r[PUSH]){
            // Same mode/arena: preparation, sampling and host remainder fixed.
            const uint64_t fixed=r[TOTAL]-r[PUSH]-r[CLEAR];
            PhaseBand generate(r[PUSH]),retire(r[CLEAR]);
            generate.feature(E,E,prevE,prevE);
            generate.feature(glo,ghi,G,G);
            generate.feature(E-ghi,E-glo,prevE-G,prevE-G);
            if(kind==3)retire.feature(R,R,prevR,prevR);
            pool(push,add(fixed,add(generate.lo,retire.lo)),add(fixed,add(generate.hi,retire.hi)));
        }else if(r[MODE]==1&&r[PULL]&&r[PULL]<=r[TOTAL]&&prevN&&r[PULL_NEUTRAL]==prevN){
            // Same complete packed sweep. Inverse attempts lie in [N,kN].
            const uint64_t fixed=r[TOTAL]-r[PULL];
            PhaseBand sweep(r[PULL]);
            sweep.feature(N,N,prevN,prevN);
            sweep.feature(N,k*N,prevN,k*prevN);
            sweep.feature(R,R,prevR,prevR);
            sweep.feature(glo,ghi,G,G);
            sweep.feature(N-ghi,N-glo,prevN-G,prevN-G);
            pool(pull,add(fixed,sweep.lo),add(fixed,sweep.hi));
        }
    }
    if(!push.valid()||!pull.valid())return false;
    current.v[PUSH_LO]=push.lo;current.v[PUSH_HI]=push.hi;
    current.v[PULL_LO]=pull.lo;current.v[PULL_HI]=pull.hi;
    if(logical_push&&pull.hi<push.lo){current.v[DECISION]=1;return 1;}
    if(bidirectional&&!logical_push&&push.hi<pull.lo){current.v[DECISION]=2;return 2;}
    return 0;
#endif
}

}

#pragma once
#include <cstdint>
#include <vector>
#include <limits>

#ifdef __CUDACC__
#define MGBFS_GRADE_HD __host__ __device__
#else
#define MGBFS_GRADE_HD
#endif
namespace mgbfs::graded_affine {
constexpr unsigned max_digits=63; // each nonfixed digit radix >=2, domain <2^64
MGBFS_GRADE_HD inline uint32_t gcd(uint32_t a,uint32_t b){while(b){auto r=a%b;a=b;b=r;}return a;}
MGBFS_GRADE_HD inline uint64_t mulmod(uint64_t a,uint64_t b,uint32_t q){return a*b%q;}
inline uint32_t inverse_unit(uint32_t a,uint32_t q){
    int64_t r=q,s=a%q,t=0,u=1;
    while(s){int64_t k=r/s;auto v=r-k*s;r=s;s=v;v=t-k*u;t=u;u=v;}
    if(r!=1)return UINT32_MAX;
    t%=q;if(t<0)t+=q;return uint32_t(t);
}
struct Chart {
    uint32_t q=0,m=0,n=0;
    uint64_t domain=0,class_size=0;
    uint32_t divisor[max_digits]{},coefficient[max_digits]{},prefix[max_digits]{},
        ratio[max_digits]{},unit[max_digits]{},free[max_digits]{};
};
inline bool initialize(Chart& c,uint32_t q,uint32_t m,unsigned n,const uint32_t* d,const uint32_t* a){
    // q<2^31 is the existing packed ring contract and bounds all
    // modular products/Bezout arithmetic in signed/unsigned 64 bits.
    if(q<2||q>=uint32_t{1}<<31||m<2||q%m||!n||n>max_digits||!d||!a)return false;
    c={};c.q=q;c.m=m;c.n=n;c.domain=c.class_size=1;
    uint32_t h=m;
    for(unsigned i=0;i<n;++i){
        if(!d[i]||d[i]>=q||q%d[i]||a[i]>=m)return false;
        const uint32_t radix=q/d[i],next=gcd(h,a[i]),r=h/next;
        if(radix%r||mulmod(a[i],radix,m)||c.domain>UINT64_MAX/radix)return false;
        c.divisor[i]=d[i];c.coefficient[i]=a[i];c.prefix[i]=next;c.ratio[i]=r;
        c.free[i]=radix/r;c.unit[i]=r>1?inverse_unit(a[i]/next,r):0;
        if(c.unit[i]==UINT32_MAX)return false;
        c.domain*=radix;c.class_size*=c.free[i];h=next;
    }
    return h==1&&c.domain/m==c.class_size&&c.domain%m==0;
}
MGBFS_GRADE_HD inline void decode(const Chart& c,uint32_t grade,uint64_t rank,uint32_t* z){
    for(unsigned i=0;i<c.n;++i){z[i]=uint32_t(rank%c.free[i]);rank/=c.free[i];}
    for(unsigned k=c.n;k;--k){
        unsigned i=k-1;const uint32_t r=c.ratio[i],h=c.prefix[i];
        const uint32_t residue=r>1?uint32_t(mulmod(grade/h,c.unit[i],r)):0;
        const uint32_t x=residue+r*z[i];z[i]=c.divisor[i]*x;
        grade=uint32_t((uint64_t(grade)+c.m-mulmod(c.coefficient[i],x,c.m))%c.m);
    }
}
MGBFS_GRADE_HD inline uint64_t rank(const Chart& c,const uint32_t* z,uint32_t* grade=nullptr){
    uint64_t value=0,place=1,g=0;
    for(unsigned i=0;i<c.n;++i){
        const uint32_t x=z[i]/c.divisor[i];
        value+=place*(x/c.ratio[i]);place*=c.free[i];
        if(grade)g=(g+mulmod(c.coefficient[i],x,c.m))%c.m;
    }
    if(grade)*grade=uint32_t(g);return value;
}
MGBFS_GRADE_HD inline uint64_t raw_ordinal(const Chart& c,const uint32_t* z){
    uint64_t value=0,place=1;
    for(unsigned i=0;i<c.n;++i){value+=place*(z[i]/c.divisor[i]);place*=c.q/c.divisor[i];}
    return value;
}
MGBFS_GRADE_HD inline uint64_t predecessor_rank(const Chart& c,const uint32_t* z,const uint32_t* matrix){
    uint64_t value=0,place=1;
    for(unsigned i=0;i<c.n;++i){
        const uint32_t* row=matrix+i*(c.n+1);
        uint64_t v=row[c.n];
        for(unsigned j=0;j<c.n;++j)if(row[j])v=(v+mulmod(row[j],z[j],c.q))%c.q;
        value+=place*(v/c.divisor[i]/c.ratio[i]);place*=c.free[i];
    }
    return value;
}
inline bool verify_label(const Chart& c,const uint32_t* a){
    if(!a)return false;
    const unsigned n=c.n,w=n+1;uint64_t bias=0;
    for(unsigned i=0;i<n;++i){
        const auto b=a[i*w+n];
        if(b>=c.q||b%c.divisor[i])return false;
        bias=(bias+mulmod(c.coefficient[i],b/c.divisor[i],c.m))%c.m;
    }
    if(bias!=1)return false;
    for(unsigned j=0;j<n;++j){
        uint64_t delta=0;
        for(unsigned i=0;i<n;++i){
            const auto x=a[i*w+j];if(x>=c.q)return false;
            const auto actual=mulmod(x,c.divisor[j],c.q);
            if(actual%c.divisor[i])return false;
            const auto v=(actual+c.q-(i==j?c.divisor[j]:0))%c.q;
            delta=(delta+mulmod(c.coefficient[i],v/c.divisor[i],c.m))%c.m;
        }
        if(delta)return false;
    }
    return true;
}
inline std::vector<uint32_t> identity(unsigned w){
    std::vector<uint32_t> a(size_t(w)*w);
    for(unsigned i=0;i<w;++i)a[i*w+i]=1;return a;
}
inline std::vector<uint32_t> homogeneous(const Chart& c,const uint32_t* a){
    unsigned w=c.n+1;auto out=identity(w);
    for(unsigned i=0;i<c.n*w;++i)out[i]=a[i];return out;
}
inline std::vector<uint32_t> compose(uint32_t q,unsigned w,const std::vector<uint32_t>& a,const std::vector<uint32_t>& b){
    std::vector<uint32_t> out(size_t(w)*w);
    for(unsigned i=0;i<w;++i)for(unsigned k=0;k<w;++k)if(a[i*w+k])
        for(unsigned j=0;j<w;++j)
            out[i*w+j]=uint32_t((uint64_t(out[i*w+j])+mulmod(a[i*w+k],b[k*w+j],q))%q);
    return out;
}
inline bool identity_on_box(const Chart& c,const std::vector<uint32_t>& a){
    unsigned n=c.n,w=n+1;
    for(unsigned i=0;i<n;++i){
        if(a[i*w+n])return false;
        for(unsigned j=0;j<n;++j)
            if(mulmod((uint64_t(a[i*w+j])+c.q-(i==j))%c.q,c.divisor[j],c.q))return false;
    }
    return true;
}
inline bool verify_returns(const Chart& c,const uint32_t* forward,unsigned labels,const uint32_t* witness,
    std::vector<uint32_t>& inverse){
    if(!forward||!labels||!witness)return false;
    unsigned w=c.n+1;size_t width=size_t(c.n)*w;
    inverse.clear();
    for(unsigned j=0;j<labels;++j)if(!verify_label(c,forward+size_t(j)*width))return false;
    for(unsigned j=0;j<labels;++j){
        auto a=homogeneous(c,forward+size_t(j)*width);std::vector<uint32_t> b;
        if(witness[j]==UINT32_MAX){
            uint32_t k=c.m-1;b=identity(w);auto power=a;
            while(k){if(k&1)b=compose(c.q,w,power,b);k/=2;if(k)power=compose(c.q,w,power,power);}
        }else{
            // A direct witness is a positive word of length one only
            // in grade two. General longer witnesses remain unadmitted.
            if(c.m!=2||witness[j]>=labels)return false;
            b=homogeneous(c,forward+size_t(witness[j])*width);
        }
        if(!identity_on_box(c,compose(c.q,w,a,b))||!identity_on_box(c,compose(c.q,w,b,a)))return false;
        inverse.insert(inverse.end(),b.begin(),b.begin()+width);
    }
    return true;
}
// A rolling witness is (0, positive same-label exponent) or
// (1, actual direct inverse label). The witness bound is verified, not
// inferred from an unsupported nominal group order.
inline bool verify_rolling_returns(const Chart& c,const uint32_t* forward,unsigned labels,
    const uint64_t* witness,uint32_t history,std::vector<uint32_t>& inverse){
    if(!forward||!labels||!witness||history<=1||history==UINT32_MAX)return false;
    unsigned w=c.n+1;size_t width=size_t(c.n)*w;uint64_t largest=0;
    inverse.clear();
    for(unsigned j=0;j<labels;++j)if(!verify_label(c,forward+size_t(j)*width))return false;
    for(unsigned j=0;j<labels;++j){
        auto a=homogeneous(c,forward+size_t(j)*width);std::vector<uint32_t> b;
        uint64_t kind=witness[size_t(j)*2],value=witness[size_t(j)*2+1],length=0;
        if(kind==0){
            if(!value||value>=uint64_t(history)*c.m||(value+1)%c.m)return false;
            length=value;uint64_t k=value;b=identity(w);auto power=a;
            while(k){if(k&1)b=compose(c.q,w,power,b);k/=2;if(k)power=compose(c.q,w,power,power);}
        }else if(kind==1&&c.m==2&&value<labels){
            length=1;b=homogeneous(c,forward+size_t(value)*width);
        }else return false;
        if(!identity_on_box(c,compose(c.q,w,a,b))||!identity_on_box(c,compose(c.q,w,b,a)))return false;
        if(length>largest)largest=length;
        inverse.insert(inverse.end(),b.begin(),b.begin()+width);
    }
    return (largest+1)/c.m==history;
}

// Variable positive words are an independent versioned ABI. The stream
// is [length, labels...] per actual generator. Both inverse orders are
// verified on the complete admitted ideal box, not sampled states.
inline bool verify_positive_words(const Chart& c,const uint32_t* forward,unsigned labels,
    const uint64_t* witness,uint64_t witness_count,uint32_t history,std::vector<uint32_t>& inverse,
    bool (*stop)(void*)=nullptr,void* context=nullptr){
    if(!forward||!labels||!witness||!history||history==UINT32_MAX)return false;
    unsigned w=c.n+1;size_t width=size_t(c.n)*w;uint64_t largest=0,at=0;
    inverse.clear();
    for(unsigned j=0;j<labels;++j)if(!verify_label(c,forward+size_t(j)*width))return false;
    for(unsigned j=0;j<labels;++j){
        if(at>=witness_count||(stop&&stop(context)))return false;
        uint64_t length=witness[at++];
        if(!length||length>=uint64_t(history)*c.m||length>witness_count-at||(length+1)%c.m)return false;
        auto b=identity(w);auto a=homogeneous(c,forward+size_t(j)*width);
        for(uint64_t i=0;i<length;++i){
            if((stop&&stop(context))||witness[at]>=labels)return false;
            auto step=homogeneous(c,forward+size_t(witness[at++])*width);b=compose(c.q,w,step,b);
        }
        if(!identity_on_box(c,compose(c.q,w,a,b))||!identity_on_box(c,compose(c.q,w,b,a)))return false;
        if(length>largest)largest=length;
        inverse.insert(inverse.end(),b.begin(),b.begin()+width);
    }
    return at==witness_count&&(largest+1)/c.m==history;
}

}
#undef MGBFS_GRADE_HD

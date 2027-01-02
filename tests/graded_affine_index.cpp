#include "../cuda/graded_affine_index.hpp"
#include <cassert>
#include <iostream>
#include <random>
#include <algorithm>
using namespace mgbfs::graded_affine;
int main(){
    std::mt19937 rng(79118);uint64_t controls=0,cases=0;
    for(uint32_t q=2;q<31;++q)for(unsigned rep=0;rep<100;++rep){
        const unsigned n=1+rng()%4;uint32_t d[4],a[4];uint32_t step=q;
        std::vector<uint32_t> div;for(uint32_t v=1;v<q;++v)if(q%v==0)div.push_back(v);
        for(unsigned i=0;i<n;++i){d[i]=div[rng()%div.size()];a[i]=(rng()%q)*d[i]%q;step=gcd(step,a[i]);}
        if(step==q)continue;
        const uint32_t m=q/step;for(unsigned i=0;i<n;++i)a[i]/=step;
        Chart c{};assert(initialize(c,q,m,n,d,a));++cases;
        // Every rank on small domains; samples on larger products.
        const auto iterations=std::min<uint64_t>(c.domain,4096);
        for(uint64_t j=0;j<iterations;++j){
            const uint64_t raw=c.domain==iterations?j:(uint64_t(rng())<<32|rng())%c.domain;
            uint64_t rem=raw;uint32_t z[4]{},out[4]{},grade=0;
            for(unsigned i=0;i<n;++i){z[i]=d[i]*(rem%(q/d[i]));rem/=q/d[i];}
            auto rank_id=rank(c,z,&grade);decode(c,grade,rank_id,out);
            assert(std::equal(z,z+n,out)&&raw_ordinal(c,out)==raw);++controls;
        }
    }
    for(uint32_t q:{3u,5u,7u,9u,11u,15u,31u}){
        Chart c{};uint32_t ds[]={1,1},a[]={1,0};
        assert(initialize(c,q,q,2,ds,a));
        uint32_t labels[]={1,0,1,0,1,1, 1,0,1,1,1,0},witness[]={UINT32_MAX,UINT32_MAX};
        std::vector<uint32_t> inverse;assert(verify_returns(c,labels,2,witness,inverse));
        for(uint32_t g=0;g<q;++g)for(uint64_t i=0;i<c.class_size;++i){
            uint32_t z[2],y[2]{};decode(c,g,i,z);
            for(unsigned j=0;j<2;++j){
                for(unsigned k=0;k<2;++k)y[k]=(labels[j*6+k*3]*z[0]+labels[j*6+k*3+1]*z[1]+labels[j*6+k*3+2])%q;
                uint32_t h;rank(c,y,&h);assert(h==(g+1)%q);
                assert(predecessor_rank(c,y,inverse.data()+j*6)==i);++controls;
            }
        }
        labels[2]=0;assert(!verify_returns(c,labels,2,witness,inverse));
    }
    std::cout<<"cases "<<cases<<" controls "<<controls<<"\n";
}

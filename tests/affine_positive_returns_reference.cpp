#include "graded_affine_index.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
using namespace mgbfs::graded_affine;
struct State{uint32_t x,y;};
static State apply(unsigned q,const uint32_t* a,State v){
    return {uint32_t((uint64_t(a[0])*v.x+uint64_t(a[1])*v.y+a[2])%q),
            uint32_t((uint64_t(a[3])*v.x+uint64_t(a[4])*v.y+a[5])%q)};
}
int main(){
    std::mt19937 rng(109274);uint64_t graphs=0,controls=0;
    for(unsigned q=3;q<=30;++q)for(unsigned m:{2u,3u})if(q%m==0)
      for(unsigned trial=0;trial<20;++trial){
        unsigned J=m==3?1:2,L=J*m,d=q/m;
        uint32_t ds[]={d,1},coeff[]={1,0};Chart c{};
        assert(initialize(c,q,m,2,ds,coeff));
        std::vector<uint32_t> rows;
        // Generate a positive identity relation of length J*m. The
        // final label is derived independently from explicit composition.
        uint64_t H=0,U=1,B=0;
        for(unsigned j=0;j<L-1;++j){
            unsigned h=rng()%q,u=1+rng()%(q-1),b=rng()%q;
            while(std::gcd(u,q)!=1)u=u%(q-1)+1;
            rows.insert(rows.end(),{1,0,d,h,u,b});
            H=(u*H+h)%q;U=u*U%q;B=(u*B+uint64_t(h)*j*d+b)%q;
        }
        // Find u^{-1} by independent bounded integer check on this
        // tiny finite fixture, not the production modular solver.
        uint32_t ui=0;for(unsigned k=1;k<q;++k)if(k*U%q==1){ui=k;break;}assert(ui);
        uint32_t h=uint32_t((q-ui*H%q)%q);
        uint32_t b=uint32_t(ui*((H*(L-1)*d+q-B)%q)%q);
        rows.insert(rows.end(),{1,0,d,h,ui,b});
        std::vector<uint64_t> word;
        for(unsigned j=0;j<L;++j){
            word.push_back(L-1);
            for(unsigned k=1;k<L;++k)word.push_back((j+k)%L);
        }
        std::vector<uint32_t> inverse;
        assert(verify_positive_words(c,rows.data(),L,word.data(),word.size(),J,inverse));
        for(unsigned x=0;x<q;x+=d)for(unsigned y=0;y<q;++y)for(unsigned j=0;j<L;++j){
            State z{x,y};auto v=apply(q,rows.data()+6*j,z);
            auto prior=apply(q,inverse.data()+6*j,v);
            assert(prior.x==x&&prior.y==y);
            uint32_t a[2]={x,y},b[2]={v.x,v.y},grade=0;
            assert(predecessor_rank(c,a,rows.data()+6*j)==rank(c,b,&grade));
            assert(grade==(x/d+1)%m);
            ++controls;
        }
        assert(!verify_positive_words(c,rows.data(),L,word.data(),word.size()-1,J,inverse));
        word[1]=L;assert(!verify_positive_words(c,rows.data(),L,word.data(),word.size(),J,inverse));
        ++graphs;
    }
    std::printf("positive relation graphs=%llu exact forward/inverse controls=%llu\n",
        (unsigned long long)graphs,(unsigned long long)controls);
}

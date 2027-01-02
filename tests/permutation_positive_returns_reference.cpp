#include "rolling_permutation_returns.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
using namespace mgbfs::rolling_permutation_returns;
using Row=std::vector<uint8_t>;
static bool odd(const Row& a){
    unsigned k=0;for(unsigned i=0;i<a.size();++i)for(unsigned j=0;j<i;++j)k^=a[j]>a[i];return k;
}
static Row compose(const Row& a,const Row& b){
    Row c(a.size());for(unsigned i=0;i<a.size();++i)c[i]=b[a[i]];return c;
}
int main(){
    std::mt19937 rng(67821);uint64_t cases=0,checks=0;
    for(unsigned n=4;n<=20;++n)for(unsigned history=2;history<=4;++history)
      for(unsigned trial=0;trial<20;++trial){
        Row id(n);std::iota(id.begin(),id.end(),0);Row product=id;
        std::vector<Row> labels;
        for(unsigned k=0;k<2*history-1;++k){
            Row a=id;std::shuffle(a.begin(),a.end(),rng);if(!odd(a))std::swap(a[0],a[1]);
            product=compose(a,product);labels.push_back(a);
        }
        Row inverse(n);for(unsigned i=0;i<n;++i)inverse[product[i]]=i;assert(odd(inverse));labels.push_back(inverse);
        std::vector<uint64_t> stream;unsigned L=labels.size();
        for(unsigned i=0;i<L;++i){
            stream.push_back(L-1);
            for(unsigned j=1;j<L;++j)stream.push_back((i+j)%L);
        }
        assert(verify(labels,n,stream.data(),stream.size(),history));
        assert(!verify(labels,n,stream.data(),stream.size()-1,history));
        assert(!verify(labels,n,stream.data(),stream.size(),history+1));
        // Independently apply the positive reverse words to every
        // source coordinate, not just a numerical order claim.
        for(unsigned j=0;j<L;++j)for(unsigned p=0;p<n;++p){
            auto at=p;for(unsigned k=0;k<L;++k)at=labels[(j+L-k)%L][at];
            assert(at==p);++checks;
        }
        stream[1]=L;assert(!verify(labels,n,stream.data(),stream.size(),history));++cases;
    }
    std::printf("positive permutation relation controls=%llu positions=%llu\n",
        (unsigned long long)cases,(unsigned long long)checks);
}

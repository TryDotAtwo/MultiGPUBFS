#include "../cuda/ternary_previous_snapshot.hpp"
#include <cassert>
#include <iostream>
#include <random>
#include <vector>
#include <algorithm>
#include <numeric>
using namespace mgbfs::ternary_snapshot;
static void set(std::vector<uint32_t>& a,uint64_t bit){a[bit/32]|=uint32_t{1}<<(bit%32);}
static bool get(const std::vector<uint32_t>& a,uint64_t bit){return (a[bit/32]>>(bit%32))&1;}
static uint64_t verify(uint64_t domain,const std::vector<uint64_t>& ids,uint64_t tiles){
    if(ids.empty())return 0;
    Geometry g{};assert(choose(domain,ids.size(),(domain+19)/20,tiles,UINT64_MAX,g));
    std::vector<uint32_t> low(g.low_words),high(g.high_words);
    std::vector<uint64_t> offset(g.tiles+1);
    const auto words=(domain+19)/20;
    for(uint64_t t=0;t<=g.tiles;++t){
        const auto begin=local_boundary(partition(words,g.tiles,t),domain,20);
        offset[t]=std::lower_bound(ids.begin(),ids.end(),begin)-ids.begin();
    }
    for(uint64_t t=0;t<g.tiles;++t){
        auto start=local_boundary(partition(words,g.tiles,t),domain,20),
             end=local_boundary(partition(words,g.tiles,t+1),domain,20);
        auto high_begin=high_boundary(start,offset[t],g.low_bits),
             high_end=high_boundary(end,offset[t+1],g.low_bits);
        for(uint64_t i=offset[t];i<offset[t+1];++i){
            auto p=high_boundary(ids[i],i,g.low_bits);
            assert(high_begin<=p&&p<high_end);
            set(high,p);
            for(unsigned b=0;b<g.low_bits;++b)if((ids[i]>>b)&1)set(low,i*g.low_bits+b);
        }
    }
    std::vector<uint64_t> decoded;
    for(uint64_t t=0;t<g.tiles;++t){
        auto start=local_boundary(partition(words,g.tiles,t),domain,20),
             end=local_boundary(partition(words,g.tiles,t+1),domain,20);
        auto high_begin=high_boundary(start,offset[t],g.low_bits),
             high_end=high_boundary(end,offset[t+1],g.low_bits);
        auto ordinal=offset[t];
        for(uint64_t pos=high_begin;pos<high_end;++pos)if(get(high,pos)){
            uint64_t digit=0;
            for(unsigned b=0;b<g.low_bits;++b)if(get(low,ordinal*g.low_bits+b))digit|=uint64_t{1}<<b;
            auto id=restore(pos,ordinal,digit,g.low_bits);
            assert(start<=id&&id<end);decoded.push_back(id);++ordinal;
        }
        assert(ordinal==offset[t+1]);
    }
    assert(decoded==ids);
    Geometry tight{};assert(choose(domain,ids.size(),words,tiles,g.bytes(),tight));
    assert(tight.bytes()<=g.bytes());
    return ids.size();
}
int main(){
    std::mt19937_64 rng(75218);uint64_t controls=0,cases=0;
    for(uint64_t n=1;n<=16;++n){
        for(uint64_t m=1;m<(uint64_t{1}<<n);++m){
            std::vector<uint64_t> ids;for(uint64_t i=0;i<n;++i)if(m&(uint64_t{1}<<i))ids.push_back(i);
            controls+=verify(n,ids,1+rng()%8);++cases;
        }
    }
    for(uint64_t n=17;n<5000;n+=7){
        std::vector<uint64_t> ids;auto modulus=1+rng()%n;
        for(uint64_t i=0;i<n;++i)if(rng()%modulus==0)ids.push_back(i);
        controls+=verify(n,ids,1+rng()%128);++cases;
    }
    // Wide IDs and tile boundaries, with cheap sparse high arrays.
    for(unsigned bits=32;bits<=61;++bits){
        uint64_t n=(uint64_t{1}<<bits)+21;
        std::vector<uint64_t> ids={0,19,20,n/3,n/2,n-1};
        controls+=verify(n,ids,13);++cases;
    }
    Geometry large{};
    assert(choose(54486432000ull,2272299914ull,(54486432000ull+19)/20,100000,1920473794ull,large));
    std::cout<<"cases "<<cases<<" ids "<<controls<<" large low "<<large.low_bits<<" bytes "<<large.bytes()<<" tiles "<<large.tiles<<"\n";
}

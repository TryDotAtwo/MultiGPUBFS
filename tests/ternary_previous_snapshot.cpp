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
    // Independently encode chunk-local streams in an arbitrary physical
    // allocation order; the deterministic global padding bound must hold.
    const uint64_t chunk_words=std::max<uint64_t>(1,words/(tiles?tiles:1));
    ChunkGeometry cg{};
    assert(chunk_geometry(g,words,chunk_words,UINT64_MAX,cg));
    uint64_t cursor=0;
    std::vector<uint32_t> payload(cg.payload_words);
    std::vector<Chunk> descriptors(cg.chunks);
    for(uint64_t c=cg.chunks;c-->0;){
        auto a=local_boundary(c*chunk_words,domain,20),
             b=local_boundary(std::min(words,(c+1)*chunk_words),domain,20);
        auto first=std::lower_bound(ids.begin(),ids.end(),a),
             last=std::lower_bound(ids.begin(),ids.end(),b);
        uint64_t p=last-first;
        descriptors[c]={cursor,p};
        const auto local_words=chunk_payload_words(b-a,p,g.low_bits);
        assert(cursor+local_words<=cg.payload_words);
        if(p){
            uint64_t lo=ceil_words(p*g.low_bits);
            for(uint64_t i=0;i<p;++i){
                uint64_t u=first[i]-a;
                for(unsigned k=0;k<g.low_bits;++k)
                    if((u>>k)&1)set(payload,32*cursor+i*g.low_bits+k);
                set(payload,32*(cursor+lo)+high_boundary(u,i,g.low_bits));
            }
        }
        cursor+=local_words;
    }
    decoded.clear();
    for(uint64_t c=0;c<cg.chunks;++c){
        auto a=local_boundary(c*chunk_words,domain,20),
             b=local_boundary(std::min(words,(c+1)*chunk_words),domain,20);
        auto [off,p]=descriptors[c];
        if(!p)continue;
        uint64_t lo=ceil_words(p*g.low_bits),i=0;
        for(uint64_t pos=0;pos<((b-a)>>g.low_bits)+p;++pos)
            if(get(payload,32*(off+lo)+pos)){
                uint64_t digit=0;
                for(unsigned k=0;k<g.low_bits;++k)
                    if(get(payload,32*off+i*g.low_bits+k))digit|=uint64_t{1}<<k;
                decoded.push_back(a+restore(pos,i,digit,g.low_bits));++i;
            }
        assert(i==p);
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
    auto min_words=min_chunk_words(large,(large.domain+19)/20,1920473776ull);
    ChunkGeometry chunk{};assert(chunk_geometry(large,(large.domain+19)/20,min_words,1920473776ull,chunk));
    std::cout<<"chunk words "<<chunk.chunk_words<<" chunks "<<chunk.chunks<<" bound "<<chunk.bytes()<<"\n";
    std::cout<<"cases "<<cases<<" ids "<<controls<<" large low "<<large.low_bits<<" bytes "<<large.bytes()<<" tiles "<<large.tiles<<"\n";
}

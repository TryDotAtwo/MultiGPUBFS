#include "ternary_dihedral_index.hpp"
#include "ternary_permutation_index.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
using namespace mgbfs::ternary_dihedral;
int main(int argc,char** argv){
    Chart c{};unsigned k=0;std::cin>>c.n>>c.labels>>k;
    for(unsigned i=0;i<c.labels;++i){unsigned x;std::cin>>x;c.counts[i]=x;}
    if(!initialize(c))return 1;
    std::vector<uint8_t> rows(c.n*k);std::vector<Move> info(k);
    for(auto& x:rows){unsigned v;std::cin>>v;x=v;}
    for(unsigned j=0;j<k;++j)info[j]=classify(c.n,rows.data()+j*c.n);
    if(argc==2&&std::string(argv[1])=="--wire"){
        uint64_t id=0;
        while(std::cin>>id){
            if(id>=c.domain)return 6;
            uint8_t tokens[degree_limit]{};decode(c,id,tokens);
            std::cout<<id;
            for(unsigned i=0;i<c.n;++i)std::cout<<' '<<unsigned(tokens[i]);
            std::cout<<'\n';
        }
        return 0;
    }
    mgbfs::ternary_permutation::Chart generic{};
    generic.n=c.n;generic.labels=c.labels;generic.domain=c.domain;
    std::copy_n(c.counts,c.labels,generic.counts);
    std::mt19937_64 rng(83791);std::vector<uint64_t> ids(100000),raw(ids.size());
    uint64_t phase=0,direct=0,crossing=0,decodes=0;
    for(unsigned i=0;i<ids.size();++i){
        ids[i]=rng()%c.domain;
        uint8_t state[degree_limit]{},result[degree_limit]{},want[degree_limit]{};
        decode(c,ids[i],state);raw[i]=mgbfs::ternary_permutation::encode(generic,state,nullptr);
        Transition tr(c,ids[i]);
        for(unsigned j=0;j<k;++j){
            Work work;const auto* move=rows.data()+j*c.n;
            uint64_t next=tr.neighbor(c,move,info[j],&work);
            for(unsigned t=0;t<c.n;++t)want[t]=state[move[t]];
            decode(c,next,result);
            if(!std::equal(want,want+c.n,result))return 2;
            phase+=work==Work::phase;direct+=work==Work::direct;crossing+=work==Work::crossing;
        }
        decodes+=tr.decoded;
    }
    auto run=[&](bool orbit){
        auto start=std::chrono::steady_clock::now();uint64_t checksum=0;
        for(unsigned i=0;i<ids.size();++i){
            if(orbit){
                Transition tr(c,ids[i]);
                for(unsigned j=0;j<k;++j)checksum+=tr.neighbor(c,rows.data()+j*c.n,info[j]);
            }else{
                uint8_t values[degree_limit]{};
                mgbfs::ternary_permutation::decode(generic,raw[i],values);
                for(unsigned j=0;j<k;++j)checksum+=mgbfs::ternary_permutation::encode(generic,values,rows.data()+j*c.n);
            }
        }
        return std::pair{checksum,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()};
    };
    auto old=run(false),next=run(true);
    std::cout<<"domain "<<c.domain<<" edges "<<ids.size()*k<<" phase "<<phase<<" direct "<<direct
             <<" crossing "<<crossing<<" lazy_decodes "<<decodes<<" generic_seconds "<<old.second
             <<" dihedral_seconds "<<next.second<<" checksums "<<old.first<<' '<<next.first<<'\n';
}

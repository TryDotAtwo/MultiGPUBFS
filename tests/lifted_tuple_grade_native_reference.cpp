#include "lifted_tuple_grade_index.hpp"
#include "lifted_tuple_grade_returns.hpp"
#include "rolling_grade_radix.hpp"
#include <cassert>
#include <iostream>
#include <vector>
using namespace mgbfs::lifted_tuple_grade;
template<class T> static std::vector<T> read(uint64_t n){
    std::vector<T> a(n);for(auto& v:a)std::cin>>v;return a;
}
int main(){
    unsigned cases;std::cin>>cases;uint64_t controls=0,layer_controls=0;
    for(unsigned trial=0;trial<cases;++trial){
        Chart c{};uint32_t history;uint64_t work,nodes;std::cin>>c.n>>c.m>>c.labels>>c.states>>c.edges_count>>c.phase_count>>c.domain>>c.class_size>>history>>work>>nodes;
        c.suffix_count=uint64_t(c.n+1)*c.m;
        auto r=read<uint32_t>(c.n),p=read<uint32_t>(c.n+1),ph=read<uint32_t>(c.phase_count);
        auto su=read<uint64_t>(c.suffix_count);auto starts=read<uint32_t>(c.labels);
        auto offsets=read<uint32_t>(c.states),levels=read<uint32_t>(c.states),shifts=read<uint32_t>(c.states);
        auto edges=read<uint32_t>(2*uint64_t(c.edges_count));auto witness=read<uint64_t>(2*uint64_t(c.labels));
        c.radices=r.data();c.phase_offsets=p.data();c.phases=ph.data();c.suffix=su.data();
        c.starts=starts.data();c.offsets=offsets.data();c.levels=levels.data();c.shifts=shifts.data();c.edges=edges.data();
        assert(validate(c));ReturnVerifier verifier(c,work,nodes,nullptr,nullptr);assert(verifier.verify(witness.data(),history));uint64_t N;std::cin>>N;assert(N==c.domain);
        std::vector<std::vector<uint64_t>> forward(N);
        for(uint64_t v=0;v<N;++v){
            uint32_t grade;uint64_t index,ordinal;std::cin>>grade>>index>>ordinal;
            uint32_t digits[max_digits]{};unrank(c,grade,index,digits);
            assert(raw_ordinal(c,digits)==ordinal&&rank(c,digits,grade)==index);
            for(unsigned j=0;j<c.labels;++j){
                uint64_t expected;std::cin>>expected;
                assert(predecessor_rank(c,digits,grade,j)==expected);++controls;
                forward[uint64_t(sub(grade,1,c.m))*c.class_size+expected].push_back(uint64_t(grade)*c.class_size+index);
            }
        }
        const auto radix=mgbfs::rolling_grade::geometry(history+1);
        const auto W=(c.class_size+radix.slots-1)/radix.slots;
        std::vector<std::vector<uint32_t>> planes(c.m,std::vector<uint32_t>(W));
        planes[0][0]=1;
        std::vector<bool> seen(N);seen[0]=true;std::vector<uint64_t> frontier{0};
        for(uint64_t t=0;;++t){
            auto src=t%c.m,dst=(t+1)%c.m,slot=1+(t/c.m)%history,reuse=1+((t+1)/c.m)%history;
            std::vector<uint64_t> expected,found;
            for(auto u:frontier)for(auto v:forward[u])if(!seen[v]){seen[v]=true;expected.push_back(v);}
            for(uint64_t w=0;w<W;++w){
                auto old=planes[dst][w];uint64_t sum=0;
                for(unsigned lane=0;lane<radix.slots;++lane){
                    auto index=w*radix.slots+lane;if(index>=c.class_size)break;
                    auto digit=radix.digit(old,lane);bool hit=false;
                    if(!digit){
                        uint32_t digits[max_digits]{};unrank(c,dst,index,digits);
                        for(unsigned j=0;j<c.labels;++j){auto p=predecessor_rank(c,digits,dst,j);
                            if(radix.digit(planes[src][p/radix.slots],p%radix.slots)==slot){hit=true;break;}}
                        if(hit)found.push_back(dst*c.class_size+index);
                    }
                    sum+=uint64_t(mgbfs::rolling_grade::replace_digit(digit,reuse,hit))*radix.powers[lane];
                }
                assert(sum<=UINT32_MAX);planes[dst][w]=uint32_t(sum);
            }
            std::sort(expected.begin(),expected.end());assert(found==expected);++layer_controls;
            if(expected.empty())break;frontier=std::move(expected);
        }
        shifts[starts.front()]=(shifts[starts.front()]+1)%c.m;assert(!validate(c));
    }
    std::cout<<"lifted native chart controls="<<cases<<" inverse rank controls="<<controls<<" exact packed layers="<<layer_controls<<"\n";
}

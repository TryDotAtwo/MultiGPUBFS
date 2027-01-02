#include "graded_affine_index.hpp"
#include "rolling_grade_radix.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
using namespace mgbfs::graded_affine;
using namespace mgbfs::rolling_grade;
struct State{uint32_t x,y;};
static State apply(uint32_t q,const uint32_t* a,State v){
    return {uint32_t((a[0]*v.x+a[1]*v.y+a[2])%q),
            uint32_t((a[3]*v.x+a[4]*v.y+a[5])%q)};
}
static uint64_t id(State v,unsigned q,unsigned d,unsigned m){return v.x/d+uint64_t(m)*v.y;}
int main(){
    std::mt19937 rng(27593);uint64_t cases=0,checks=0,forward_checks=0,push_layers=0,mixed_layers=0,reused=0;
    for(unsigned q=4;q<=24;++q)for(unsigned m=2;m<=q;++m)if(q%m==0)
      for(unsigned trial=0;trial<20;++trial){
        unsigned d=q/m;uint32_t ds[]={d,1},coeff[]={1,0};
        Chart c{};assert(initialize(c,q,m,2,ds,coeff));
        std::vector<uint32_t> rows;std::vector<uint64_t> witnesses;unsigned J=0;
        const unsigned labels=1+trial%3;
        std::vector<State> vertices;
        for(unsigned y=0;y<q;++y)for(unsigned x=0;x<q;x+=d)vertices.push_back({x,y});
        for(unsigned j=0;j<labels;++j){
            unsigned u=1+rng()%(q-1);while(std::gcd(u,q)!=1)u=u%(q-1)+1;
            std::vector<uint32_t> a={1,0,d,uint32_t(rng()%q),u,uint32_t(rng()%q)};
            rows.insert(rows.end(),a.begin(),a.end());
            // Explicit permutation cycles on the box, independent of
            // homogeneous-matrix powering and native witness checking.
            std::vector<bool> seen(vertices.size());uint64_t order=1;
            for(unsigned v=0;v<vertices.size();++v)if(!seen[v]){
                unsigned w=v,k=0;
                do{seen[w]=true;w=id(apply(q,a.data(),vertices[w]),q,d,m);++k;}while(w!=v);
                order=std::lcm(order,uint64_t(k));
            }
            assert(order%m==0);
            witnesses.push_back(0);witnesses.push_back(order-1);J=std::max(J,unsigned(order/m));
        }
        if(J<=1)continue;
        std::vector<uint32_t> inverse;assert(verify_rolling_returns(c,rows.data(),labels,witnesses.data(),J,inverse));
        assert(!verify_rolling_returns(c,rows.data(),labels,witnesses.data(),J+1,inverse));
        assert(verify_rolling_returns(c,rows.data(),labels,witnesses.data(),J,inverse));
        const auto radix=geometry(J+1);const auto W=(c.class_size+radix.slots-1)/radix.slots;
        std::vector<std::vector<uint32_t>> planes(m,std::vector<uint32_t>(W));planes[0][0]=1;
        std::vector<State> frontier{{0,0}};std::vector<bool> seen(c.domain);seen[0]=true;
        for(unsigned t=0;;++t){
            auto source=t%m,target=(t+1)%m,slot=1+(t/m)%J,reuse=1+((t+1)/m)%J;
            std::vector<State> next;
            for(auto v:frontier)for(unsigned j=0;j<labels;++j){
                auto w=apply(q,rows.data()+6*j,v);auto k=id(w,q,d,m);
                if(!seen[k]){seen[k]=true;next.push_back(w);}
            }
            std::vector<uint64_t> found,expected;
            auto old_plane=planes[target];bool pushed=false,pulled=false;
            auto push_word=[&](uint64_t word){return ((word+t)%3)!=0;};
            for(uint64_t w=0;w<W;++w){
                const auto mask=age_mask(radix,planes[source][w],slot,w,c.class_size);
                for(unsigned lane=0;lane<radix.slots;++lane)if(mask&(1u<<lane)){
                    uint32_t z[max_digits]{};decode(c,source,w*radix.slots+lane,z);
                    for(unsigned j=0;j<labels;++j){
                        const auto id=predecessor_rank(c,z,rows.data()+6*j);
                        auto direct=apply(q,rows.data()+6*j,{z[0],z[1]});
                        uint32_t v[2]={direct.x,direct.y},grade=0;
                        assert(rank(c,v,&grade)==id&&grade==target);++forward_checks;
                        if(!push_word(id/radix.slots))continue;
                        auto& value=planes[target][id/radix.slots];const auto k=id%radix.slots;
                        if(!radix.digit(value,k)){
                            value+=reuse*radix.powers[k];found.push_back(raw_ordinal(c,v));
                        }
                    }
                }
            }
            for(uint64_t w=0;w<W;++w)if(push_word(w)){
                pushed=true;
                auto mask=age_mask(radix,old_plane[w],reuse,w,c.class_size);
                assert((mask&age_mask(radix,planes[target][w],reuse,w,c.class_size))==mask);
                reused+=__builtin_popcount(mask);
                planes[target][w]=clear_age_mask(radix,planes[target][w],reuse,mask);
            }
            for(uint64_t w=0;w<W;++w){
                if(push_word(w))continue;pulled=true;
                auto old=planes[target][w];uint64_t sum=0;
                for(unsigned lane=0;lane<radix.slots;++lane){
                    auto idx=w*radix.slots+lane;if(idx>=c.class_size)break;
                    auto digit=radix.digit(old,lane);bool hit=false;
                    if(!digit){
                        uint32_t z[max_digits]{};decode(c,target,idx,z);
                        for(unsigned j=0;j<labels;++j){
                            auto k=predecessor_rank(c,z,inverse.data()+6*j);++checks;
                            if(radix.digit(planes[source][k/radix.slots],k%radix.slots)==slot){hit=true;break;}
                        }
                        if(hit)found.push_back(raw_ordinal(c,z));
                    }
                    sum+=uint64_t(replace_digit(digit,reuse,hit))*radix.powers[lane];
                }
                assert(sum<=UINT32_MAX);planes[target][w]=uint32_t(sum);
            }
            for(auto z:next)expected.push_back(id(z,q,d,m));
            push_layers+=pushed;mixed_layers+=pushed&&pulled;
            std::sort(expected.begin(),expected.end());std::sort(found.begin(),found.end());
            assert(found==expected);if(next.empty())break;frontier=std::move(next);
        }
        ++cases;
    }
    std::printf("rolling affine graph controls=%llu inverse rank checks=%llu forward=%llu push=%llu mixed=%llu retired=%llu\n",
        (unsigned long long)cases,(unsigned long long)checks,(unsigned long long)forward_checks,(unsigned long long)push_layers,(unsigned long long)mixed_layers,(unsigned long long)reused);
    assert(forward_checks&&push_layers&&mixed_layers&&reused);
}

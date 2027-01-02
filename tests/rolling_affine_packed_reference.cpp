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
    std::mt19937 rng(27593);uint64_t cases=0,checks=0;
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
            for(uint64_t w=0;w<W;++w){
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
            std::sort(expected.begin(),expected.end());std::sort(found.begin(),found.end());
            assert(found==expected);if(next.empty())break;frontier=std::move(next);
        }
        ++cases;
    }
    std::printf("rolling affine graph controls=%llu inverse rank checks=%llu\n",
        (unsigned long long)cases,(unsigned long long)checks);
}

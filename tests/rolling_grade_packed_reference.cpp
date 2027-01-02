// Portable control of the same native digit and parity-rank helpers.
// Explicit forward BFS is independent of the packed inverse sweep.
#include "graded_permutation_index.hpp"
#include "rolling_grade_radix.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
using namespace mgbfs::graded_permutation;
using namespace mgbfs::rolling_grade;
using State=std::array<uint8_t,max_degree>;
static unsigned sign(const State& s,unsigned n){
    unsigned v=0;for(unsigned i=0;i<n;++i)for(unsigned j=i+1;j<n;++j)v^=s[i]>s[j];return v;
}
int main(){
    std::mt19937 gen(20270102);uint64_t cases=0,checks=0,forward_checks=0,push_layers=0,mixed_layers=0,reused=0;
    for(unsigned n=4;n<=7;++n)for(unsigned trial=0;trial<40;++trial){
        State id{};for(unsigned i=0;i<max_degree;++i)if(i<n)id[i]=uint8_t(i);
        std::vector<State> labels;
        for(unsigned j=0;j<1+trial%4;++j){
            State s=id;std::shuffle(s.begin(),s.begin()+n,gen);
            if(!sign(s,n))std::swap(s[0],s[1]);
            if(std::find(labels.begin(),labels.end(),s)==labels.end())labels.push_back(s);
        }
        std::vector<State> inverses;
        unsigned K=0;
        for(const auto& row:labels){
            State inverse{},p=id;unsigned order=0;
            for(unsigned i=0;i<n;++i)inverse[row[i]]=i;
            do{State next{};for(unsigned i=0;i<n;++i)next[i]=p[row[i]];p=next;++order;}while(p!=id);
            K=std::max(K,std::find(labels.begin(),labels.end(),inverse)!=labels.end()?1u:order-1);
            inverses.push_back(inverse);
        }
        unsigned J=(K+1)/2;if(J<2)continue;
        auto r=geometry(J+1);
        auto D=factorial(n),half=D/2,W=(half+r.slots-1)/r.slots;
        std::vector<uint32_t> plane[2]{std::vector<uint32_t>(W),std::vector<uint32_t>(W)};
        plane[0][0]=1;
        std::vector<State> frontier{id};std::vector<bool> seen(D);seen[0]=true;
        unsigned t=0;
        while(true){
            std::vector<State> next;
            for(const auto& v:frontier)for(const auto& a:labels){
                State w{};for(unsigned i=0;i<n;++i)w[i]=v[a[i]];
                auto rank=physical_rank(n,w.data());if(!seen[rank]){seen[rank]=true;next.push_back(w);}
            }
            auto grade=t%2,target=1-grade,slot=1+(t/2)%J,reuse=1+((t+1)/2)%J;
            std::vector<uint64_t> found,expected;
            auto old_plane=plane[target];bool pushed=false,pulled=false;
            auto push_word=[&](uint64_t word){return ((word+t)%3)!=0;};
            for(uint64_t w=0;w<W;++w){
                const auto mask=age_mask(r,plane[grade][w],slot,w,half);
                for(unsigned lane=0;lane<r.slots;++lane)if(mask&(1u<<lane)){
                    State z{};decode(n,w*r.slots+lane,grade,z.data());
                    for(const auto& a:labels){
                        auto idx=encode(n,z.data(),a.data());State v{},restore{};
                        for(unsigned i=0;i<n;++i)v[i]=z[a[i]];
                        decode(n,idx,target,restore.data());assert(v==restore);++forward_checks;
                        if(!push_word(idx/r.slots))continue;
                        auto& value=plane[target][idx/r.slots];const auto k=idx%r.slots;
                        if(!r.digit(value,k)){
                            value+=reuse*r.powers[k];found.push_back(physical_rank(n,v.data()));
                        }
                    }
                }
            }
            for(uint64_t w=0;w<W;++w)if(push_word(w)){
                pushed=true;auto mask=age_mask(r,old_plane[w],reuse,w,half);
                assert((mask&age_mask(r,plane[target][w],reuse,w,half))==mask);
                reused+=__builtin_popcount(mask);
                plane[target][w]=clear_age_mask(r,plane[target][w],reuse,mask);
            }
            for(uint64_t w=0;w<W;++w){
                if(push_word(w))continue;pulled=true;
                const uint32_t old=plane[target][w];uint64_t sum=0;
                for(unsigned lane=0;lane<r.slots;++lane){
                    const auto idx=w*r.slots+lane;if(idx>=half)break;
                    auto old_digit=r.digit(old,lane);bool hit=false;
                    if(!old_digit){
                        State v{};decode(n,idx,target,v.data());
                        for(const auto& a:inverses){
                            auto u=encode(n,v.data(),a.data());++checks;
                            if(r.digit(plane[grade][u/r.slots],u%r.slots)==slot){hit=true;break;}
                        }
                        if(hit)found.push_back(physical_rank(n,v.data()));
                    }
                    sum+=uint64_t(replace_digit(old_digit,reuse,hit))*r.powers[lane];
                }
                assert(sum<=UINT32_MAX);plane[target][w]=uint32_t(sum);
            }
            for(const auto& v:next)expected.push_back(physical_rank(n,v.data()));
            push_layers+=pushed;mixed_layers+=pushed&&pulled;
            std::sort(found.begin(),found.end());std::sort(expected.begin(),expected.end());
            assert(found==expected);
            if(next.empty())break;
            frontier=std::move(next);++t;
        }
        ++cases;
    }
    std::printf("directed packed graph controls=%llu inverse checks=%llu forward=%llu push=%llu mixed=%llu retired=%llu\n",
                (unsigned long long)cases,(unsigned long long)checks,(unsigned long long)forward_checks,(unsigned long long)push_layers,(unsigned long long)mixed_layers,(unsigned long long)reused);
    assert(forward_checks&&push_layers&&mixed_layers&&reused);
}

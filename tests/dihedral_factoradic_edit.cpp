// Independent physical rank oracle; compile and run on CPU, no CUDA launch.
#include "../cuda/topspin_factoradic_edits.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <utility>

using mgbfs::topspin::rank_edits::dihedral;

template<unsigned N>
uint64_t physical_rank(const std::array<unsigned,N>& state) {
    unsigned origin=std::find(state.begin(),state.end(),0)-state.begin();
    bool reversed=state[(origin+1)%N]>state[(origin+N-1)%N];
    std::array<unsigned,N> canonical{};
    for(unsigned i=0;i<N;++i)canonical[i]=state[(origin+(reversed?N-i:i))%N];
    uint64_t pair=0;
    // Independent lex ordering of (ascending first, descending last).
    for(unsigned first=1;first<N;++first) {
        for(unsigned last=N-1;last>first;--last) {
            if(first==canonical[1]&&last==canonical[N-1])goto found;
            ++pair;
        }
    }
    assert(false);
found:
    uint64_t lex=0,span=1;
    for(unsigned i=N-2;i>=2;--i) {
        unsigned digit=0;
        for(unsigned j=i+1;j<N-1;++j)digit+=canonical[j]<canonical[i];
        lex+=digit*span;
        span*=N-i-1;
        if(i==2)break;
    }
    return (pair*span+lex)*(2*N)+origin+(reversed?N:0);
}

template<unsigned N>
void check(const std::array<unsigned,N>& state,uint64_t& fast,uint64_t& total,bool& wide) {
    const uint64_t id=physical_rank<N>(state),ring=id/(2*N);
    const unsigned phase=id%(2*N);
    wide|=ring>UINT32_MAX;
    unsigned hits=0;
    for(unsigned adj=1;adj<=N;++adj) {
        auto next=state;std::swap(next[adj-1],next[adj%N]);
        uint64_t actual=~uint64_t{0};
        bool accepted=dihedral<N>(ring,phase,adj,actual);
        if(accepted) {
            assert(actual==physical_rank<N>(next));
            assert(actual%(2*N)==phase);
            if constexpr(N<=14){uint64_t narrow=0;assert(dihedral<N>(uint32_t(ring),phase,adj,narrow)&&narrow==actual);}
            ++fast;++hits;
        }
        else assert(actual==~uint64_t{0});
        ++total;
    }
    assert(hits==(N>4?N-4:0));
    uint64_t unused=0;
    assert(!dihedral<N>(ring,phase,0,unused));
}

template<unsigned N>
void exhaustive(uint64_t& fast,uint64_t& total,bool& wide) {
    std::array<unsigned,N> state{};
    std::iota(state.begin(),state.end(),0);
    do {check<N>(state,fast,total,wide);} while(std::next_permutation(state.begin(),state.end()));
}

template<unsigned N>
void sampled(std::mt19937_64& rng,uint64_t& fast,uint64_t& total,bool& wide) {
    std::array<unsigned,N> state{};
    std::iota(state.begin(),state.end(),0);
    for(unsigned i=0;i<4096;++i){std::shuffle(state.begin(),state.end(),rng);check<N>(state,fast,total,wide);}
}

int main() {
    uint64_t fast=0,total=0;bool wide=false;
    exhaustive<3>(fast,total,wide);exhaustive<4>(fast,total,wide);
    exhaustive<5>(fast,total,wide);exhaustive<6>(fast,total,wide);
    exhaustive<7>(fast,total,wide);exhaustive<8>(fast,total,wide);
    std::mt19937_64 rng(617);
    sampled<9>(rng,fast,total,wide);sampled<10>(rng,fast,total,wide);
    sampled<11>(rng,fast,total,wide);sampled<12>(rng,fast,total,wide);
    sampled<13>(rng,fast,total,wide);sampled<14>(rng,fast,total,wide);
    sampled<15>(rng,fast,total,wide);sampled<16>(rng,fast,total,wide);
    sampled<17>(rng,fast,total,wide);
    assert(wide);
    std::cout<<"physical rank controls "<<total<<" fast "<<fast<<" wide "<<wide<<"\n";
}

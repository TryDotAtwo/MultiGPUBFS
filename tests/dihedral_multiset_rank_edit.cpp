// Independent physical multiset ranking oracle, no CUDA launch.
#include "../cuda/topspin_factoradic_edits.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using mgbfs::topspin::rank_edits::multiset_dihedral;

template<unsigned N> struct Packed {
    std::array<unsigned,N> values{};
    mutable unsigned reads=0;
    unsigned get(unsigned i)const{++reads;return values[i];}
};

uint64_t oracle_factorial(unsigned n) {
    uint64_t out=1;
    while(n>1)out*=n--;
    return out;
}

uint64_t exact_word_rank(const std::vector<unsigned>& word) {
    uint64_t rank=0;
    for(unsigned i=0;i<word.size();++i) {
        std::array<unsigned,17> counts{};
        for(unsigned j=i;j<word.size();++j)++counts[word[j]];
        for(unsigned k=0;k<word[i];++k)if(counts[k]) {
            --counts[k];
            uint64_t span=oracle_factorial(word.size()-i-1);
            for(auto c:counts)span/=oracle_factorial(c);
            rank+=span;
            ++counts[k];
        }
    }
    return rank;
}

template<unsigned N>
uint64_t physical_rank(const std::array<unsigned,N>& state,Packed<N>* packed=nullptr,
                       unsigned* distance=nullptr,uint64_t* initial=nullptr) {
    const unsigned p=std::find(state.begin(),state.end(),0)-state.begin();
    const unsigned q=std::find(state.begin(),state.end(),1)-state.begin();
    unsigned d=(N+q-p)%N;
    bool reverse=d>N/2;
    if(2*d==N) {
        const unsigned t=std::find(state.begin(),state.end(),2)-state.begin();
        reverse=(N+t-p)%N>N/2;
    }
    if(reverse)d=N-d;
    Packed<N> canon;
    uint64_t nibble_counts=0;
    std::array<unsigned,17> counts{};
    for(unsigned i=0;i<N;++i) {
        canon.values[i]=state[(p+(reverse?N-i:i))%N];
        if(state[i]>=2) {
            nibble_counts+=uint64_t{1}<<(4*(state[i]-2));
            ++counts[state[i]];
        }
    }
    uint64_t span=oracle_factorial(N-2);
    for(auto c:counts)span/=oracle_factorial(c);
    uint64_t ring=(d-1)*span;
    std::vector<unsigned> word;
    if(N%2==0&&2*d==N) {
        const unsigned t=std::find(canon.values.begin(),canon.values.end(),2)-canon.values.begin();
        ring+=(t-1)*(span/(N-2));
        for(auto v:canon.values)if(v>=3)word.push_back(v);
    } else {
        for(auto v:canon.values)if(v>=2)word.push_back(v);
    }
    ring+=exact_word_rank(word);
    if(packed)*packed=canon;
    if(distance)*distance=d;
    if(initial)*initial=nibble_counts;
    return ring*(2*N)+p+(reverse?N:0);
}

struct Stats {
    uint64_t edges=0,direct=0,nonzero=0,antipodal=0,reads=0,full_reads=0;
};
template<unsigned N>
void check(const std::array<unsigned,N>& state,Stats& stats) {
    Packed<N> packed;
    unsigned d=0;
    uint64_t c=0;
    const uint64_t root=physical_rank<N>(state,&packed,&d,&c),ring=root/(2*N);
    for(unsigned adj=1;adj<=N;++adj) {
        auto next=state;
        std::swap(next[adj-1],next[adj%N]);
        uint64_t target=~uint64_t{0};
        packed.reads=0;
        if(multiset_dihedral<N>(ring,root%(2*N),adj,d,c,packed,target)) {
            const uint64_t exact=physical_rank<N>(next);
            assert(target==exact);
            assert(target%(2*N)==root%(2*N));
            ++stats.direct;
            const bool antipodal=2*d==N;
            stats.antipodal+=antipodal;
            if(target!=root) {
                ++stats.nonzero;
                const unsigned full=N-3-unsigned(antipodal);
                assert(packed.reads<full);
                stats.reads+=packed.reads;
                stats.full_reads+=full;
            }
        } else assert(target==~uint64_t{0});
        ++stats.edges;
    }
    uint64_t unused=0;
    assert(!multiset_dihedral<N>(ring,root%(2*N),0,d,c,packed,unused));
}

template<unsigned N>
void exhaustive(Stats& stats) {
    std::array<unsigned,N> state{};
    state[0]=0;state[1]=1;state[2]=2;
    for(unsigned i=3;i<N;++i)state[i]=3+(i-3)/2;
    do {check<N>(state,stats);} while(std::next_permutation(state.begin(),state.end()));
}

template<unsigned N>
void sampled(std::mt19937_64& rng,Stats& stats) {
    std::array<unsigned,N> state{};
    for(int trial=0;trial<5000;++trial) {
        state[0]=0;state[1]=1;state[2]=2;
        const unsigned alph=1+rng()%(N-3);
        for(unsigned i=3;i<N;++i)state[i]=3+rng()%alph;
        std::shuffle(state.begin(),state.end(),rng);
        check<N>(state,stats);
    }
}

int main() {
    Stats stats;
    exhaustive<4>(stats);exhaustive<5>(stats);exhaustive<6>(stats);
    exhaustive<7>(stats);exhaustive<8>(stats);
    std::mt19937_64 rng(19);
    sampled<6>(rng,stats);sampled<7>(rng,stats);sampled<8>(rng,stats);
    sampled<9>(rng,stats);sampled<10>(rng,stats);sampled<11>(rng,stats);
    sampled<12>(rng,stats);sampled<13>(rng,stats);sampled<14>(rng,stats);
    sampled<15>(rng,stats);sampled<16>(rng,stats);sampled<17>(rng,stats);
    assert(stats.direct&&stats.nonzero&&stats.antipodal&&stats.reads<stats.full_reads);
    std::cout<<stats.edges<<" physical multiset edges, "<<stats.direct<<" direct, "
             <<stats.nonzero<<" nonzero, "<<stats.antipodal<<" antipodal; "
             <<stats.reads<<"/"<<stats.full_reads<<" token reads\n";
    // One reproducible example with 11 singleton labels and four copies
    // of the twelfth label, as in the M2(15,4) benchmark. This is a
    // sampled physical-state geometry check, not a frontier distribution.
    Stats sample;
    std::array<unsigned,15> state{};
    for(unsigned i=0;i<15;++i)state[i]=std::min(i,11u);
    for(unsigned i=0;i<4096;++i) {
        std::shuffle(state.begin(),state.end(),rng);
        check<15>(state,sample);
    }
    std::cout<<"11+4 multiset: "<<sample.edges<<" edges, "<<sample.direct<<" direct, "
             <<sample.nonzero<<" nonzero; "<<sample.reads<<"/"<<sample.full_reads<<" token reads\n";
}

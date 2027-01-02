// Exact physical action oracle for conjugate phase batching, no GPU.
#include "../cuda/topspin_conjugate_groups.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <utility>

using namespace mgbfs::topspin::phase_groups;
using Word=std::vector<unsigned>;
using Edge=std::pair<Word,unsigned>;

Word physical(const Word& w,unsigned phase) {
    const unsigned n=w.size(),anchor=phase%n;
    Word out(n);
    for(unsigned i=0;i<n;++i)
        out[(anchor+(phase>=n?n-i:i))%n]=w[i];
    return out;
}
Word action(const Word& w,const Word& move) {
    Word out(move.size());
    for(unsigned i=0;i<move.size();++i)out[i]=w[move[i]];
    return out;
}
Edge canonical(const Word& x) {
    unsigned n=x.size(),a=std::find(x.begin(),x.end(),0)-x.begin();
    bool reverse=false;
    if(std::set<unsigned>(x.begin(),x.end()).size()==n) {
        reverse=x[(a+1)%n]>x[(a+n-1)%n];
    }else{
        unsigned b=std::find(x.begin(),x.end(),1)-x.begin(),d=(n+b-a)%n;
        if(2*d==n) {
            unsigned c=std::find(x.begin(),x.end(),2)-x.begin();
            reverse=2*((n+c-a)%n)>n;
        }else reverse=2*d>n;
    }
    Word w(n);
    for(unsigned i=0;i<n;++i)w[i]=x[(a+(reverse?n-i:i))%n];
    return {w,a+unsigned(reverse)*n};
}
struct Counts{uint64_t edges=0,ranked=0,unique=0;};
void check(const Word& root,const std::vector<Word>& moves,uint64_t active,Counts& stats) {
    unsigned n=root.size(),g=moves.size();
    auto groups=build(n,g,moves);
    assert(groups.pair_count==2*n*g && groups.unique<=groups.pair_count);
    std::set<Edge> expected,actual;
    for(unsigned phase=0;phase<2*n;++phase)if(active&(uint64_t{1}<<phase)) {
        for(unsigned label=0;label<g;++label) {
            auto x=physical(root,phase);
            expected.insert(canonical(action(x,moves[label])));
            ++stats.edges;
            unsigned pair=phase*g+label;
            if(!leader(groups,g,active,pair))continue;
            ++stats.ranked;
            auto chosen=canonical(action(x,moves[label]));
            auto mask=target_phases(groups,n,g,active,pair,chosen.second);
            assert(mask&(uint64_t{1}<<chosen.second));
            for(unsigned p=0;p<2*n;++p)if(mask&(uint64_t{1}<<p))
                actual.insert({chosen.first,p});
        }
    }
    assert(actual==expected);
    stats.unique+=actual.size();
}
int main() {
    std::mt19937_64 rng(87);
    Counts stats,deduplicated;
    for(unsigned n=5;n<=17;++n)for(unsigned trial=0;trial<250;++trial) {
        Word w(n);
        std::iota(w.begin(),w.end(),0);
        if(trial%2)for(unsigned i=3;i<n;++i)w[i]=3+rng()%(n-3);
        std::shuffle(w.begin(),w.end(),rng);
        w=canonical(w).first;
        std::vector<Word> moves;
        unsigned count=1+rng()%max_moves;
        for(unsigned j=0;j<count;++j) {
            Word move(n);std::iota(move.begin(),move.end(),0);
            if(j%3==0) {unsigned a=rng()%n,b=(a+1+rng()%(n-1))%n;std::swap(move[a],move[b]);}
            else if(j%3==1)std::shuffle(move.begin(),move.end(),rng);
            else move=moves.back(); // deliberate duplicate label
            moves.push_back(move);
        }
        uint64_t active=rng()&((uint64_t{1}<<(2*n))-1);
        if(trial%5==0)active=(uint64_t{1}<<(2*n))-1;
        check(w,moves,active,stats);
        const std::set<Word> unique_moves(moves.begin(),moves.end());
        check(w,std::vector<Word>(unique_moves.begin(),unique_moves.end()),active,deduplicated);
    }
    assert(stats.ranked<stats.edges);
    std::cout<<"physical crossings "<<stats.edges<<", rank evaluations "
             <<stats.ranked<<", unique targets "<<stats.unique<<"\n";
    std::cout<<"distinct labelled rows "<<deduplicated.edges<<", rank evaluations "
             <<deduplicated.ranked<<", unique targets "<<deduplicated.unique<<"\n";
    for(unsigned n:{7u,14u,15u,17u}) {
        Word root(n),move(n);std::iota(root.begin(),root.end(),0);
        std::iota(move.begin(),move.end(),0);std::swap(move.front(),move.back());
        auto groups=build(n,1,std::vector<Word>{move});
        assert(groups.pair_count==2*n&&groups.unique==n);
        Counts full;
        check(root,std::vector<Word>{move},(uint64_t{1}<<(2*n))-1,full);
        assert(full.edges==2*n&&full.ranked==n);
        std::cout<<n<<" full phases "<<full.edges<<" -> "<<full.ranked<<" ranks\n";
    }
}

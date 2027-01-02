#include "lifted_tuple_grade_index.hpp"
#include <cassert>
#include <iostream>
#include <vector>
using namespace mgbfs::lifted_tuple_grade;
template<class T> static std::vector<T> read(uint64_t n){
    std::vector<T> a(n);for(auto& v:a)std::cin>>v;return a;
}
int main(){
    unsigned cases;std::cin>>cases;uint64_t controls=0;
    for(unsigned trial=0;trial<cases;++trial){
        Chart c{};std::cin>>c.n>>c.m>>c.labels>>c.states>>c.edges_count>>c.phase_count>>c.domain>>c.class_size;
        c.suffix_count=uint64_t(c.n+1)*c.m;
        auto r=read<uint32_t>(c.n),p=read<uint32_t>(c.n+1),ph=read<uint32_t>(c.phase_count);
        auto su=read<uint64_t>(c.suffix_count);auto starts=read<uint32_t>(c.labels);
        auto offsets=read<uint32_t>(c.states),levels=read<uint32_t>(c.states),shifts=read<uint32_t>(c.states);
        auto edges=read<uint32_t>(2*uint64_t(c.edges_count));
        c.radices=r.data();c.phase_offsets=p.data();c.phases=ph.data();c.suffix=su.data();
        c.starts=starts.data();c.offsets=offsets.data();c.levels=levels.data();c.shifts=shifts.data();c.edges=edges.data();
        assert(validate(c));uint64_t N;std::cin>>N;assert(N==c.domain);
        for(uint64_t v=0;v<N;++v){
            uint32_t grade;uint64_t index,ordinal;std::cin>>grade>>index>>ordinal;
            uint32_t digits[max_digits]{};unrank(c,grade,index,digits);
            assert(raw_ordinal(c,digits)==ordinal&&rank(c,digits,grade)==index);
            for(unsigned j=0;j<c.labels;++j){
                uint64_t expected;std::cin>>expected;
                assert(predecessor_rank(c,digits,grade,j)==expected);++controls;
            }
        }
        shifts[starts.front()]=(shifts[starts.front()]+1)%c.m;assert(!validate(c));
    }
    std::cout<<"lifted native chart controls="<<cases<<" inverse rank controls="<<controls<<"\n";
}

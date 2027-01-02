#include "graded_layer_cost.hpp"
#include <array>
#include <cassert>
#include <cstdio>
using namespace mgbfs::graded_layer_cost;
int main(){
    std::array<uint64_t,5*WIDTH> rows{};
    auto* p=rows.data()+2*WIDTH;p[MODE]=2;p[KIND]=3;p[CURRENT]=10;p[OLD]=1;p[TOTAL]=10000;
    auto* q=rows.data()+3*WIDTH;q[MODE]=1;q[CURRENT]=600;q[OLD]=10;q[PULL_NEUTRAL]=990;q[TOTAL]=100;
    Row choice(rows.data()+4*WIDTH);
#if defined(__SIZEOF_INT128__)
    assert(prefer_pull(choice,rows.data(),4,600,20,1000,2,1,3));
    assert(choice.v[PUSH_LO]==10000&&choice.v[PUSH_HI]==20000&&choice.v[PULL_LO]==20&&choice.v[PULL_HI]==100);
    assert(Envelope::scale(UINT64_MAX,UINT64_MAX,1,true)==UINT64_MAX);
#endif
    Row no_probe(rows.data()+4*WIDTH);assert(!prefer_pull(no_probe,rows.data(),4,600,20,1000,2,20,3));
    std::puts("graded cost arithmetic native controls passed");
}

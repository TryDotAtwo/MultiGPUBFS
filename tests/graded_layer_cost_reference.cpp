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
#if defined(__SIZEOF_INT128__)
    std::array<uint64_t,7*WIDTH> rolling{};
    uint64_t layers[]={1,10,20,30,40,30,10};
    auto* a=rolling.data()+4*WIDTH;
    a[MODE]=2;a[KIND]=3;a[OLD]=21;a[CURRENT]=30;a[FOLLOWING]=40;
    a[TOTAL]=10000;a[PUSH]=500;a[CLEAR]=100;
    auto* b=rolling.data()+5*WIDTH;
    b[MODE]=1;b[OLD]=40;b[CURRENT]=40;b[FOLLOWING]=30;b[TOTAL]=100;
    b[PULL]=80;b[PULL_NEUTRAL]=960;
    Row multi(rolling.data()+6*WIDTH);
    assert(prefer_rolling_pull(multi,rolling.data(),layers,6,60,20,30,1000,2,2,2,1,3));
    assert(multi.v[PUSH_LO]==9500&&multi.v[PUSH_HI]==12900&&multi.v[PULL_LO]==20&&multi.v[PULL_HI]==180);
    auto* z=rolling.data()+2*WIDTH;
    z[MODE]=1;z[OLD]=1;z[CURRENT]=10;z[FOLLOWING]=20;z[TOTAL]=100;z[PULL]=70;z[PULL_NEUTRAL]=999;
    Row unknown(rolling.data()+6*WIDTH);
    assert(!prefer_rolling_pull(unknown,rolling.data(),layers,6,60,20,30,1000,2,2,2,1,3));
    assert(unknown.v[PULL_HI]==UINT64_MAX);
    std::array<uint64_t,7*WIDTH> alternate{};
    uint64_t alternative_layers[]={1,8,50,100,200,150,100};
    auto* ap=alternate.data()+4*WIDTH;
    ap[MODE]=2;ap[KIND]=3;ap[CURRENT]=100;ap[OLD]=51;ap[FOLLOWING]=200;
    ap[TOTAL]=100;ap[PUSH]=20;ap[CLEAR]=2;
    auto* aq=alternate.data()+5*WIDTH;
    aq[MODE]=1;aq[CURRENT]=200;aq[OLD]=108;aq[FOLLOWING]=150;aq[PULL_NEUTRAL]=892;
    aq[TOTAL]=100000;aq[PULL]=1000;
    Row better(alternate.data()+6*WIDTH);
    assert(prefer_rolling_pull(better,alternate.data(),alternative_layers,6,250,50,150,1000,8,2,2,1,3,true,false)==2);
    assert(better.v[PUSH_HI]<better.v[PULL_LO]&&better.v[DECISION]==2);
    Row old_abi(alternate.data()+6*WIDTH);
    assert(prefer_rolling_pull(old_abi,alternate.data(),alternative_layers,6,250,50,150,1000,8,2,2,1,3,false,false)==0);
    assert(old_abi.v[DECISION]==0);
    Row no_support(alternate.data()+6*WIDTH);
    assert(prefer_rolling_pull(no_support,alternate.data(),alternative_layers,6,250,50,150,1000,8,2,2,150,3,true,false)==0);
#endif
    std::puts("graded cost arithmetic native controls passed");
}

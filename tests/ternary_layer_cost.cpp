#include "../cuda/ternary_layer_cost.hpp"
#include <cassert>
#include <iostream>
using namespace mgbfs::ternary_layer_cost;
int main(){
    Evidence e;Row r{};
    assert(e.choose(5,2,10,7,false,r)==0&&!e.ready());
    e.observe(true,2,1,10);e.observe(true,8,3,20);
    e.observe(false,5,5,30);e.observe(false,20,10,40);
    assert(e.choose(5,2,10,7,false,r)==1);
    assert(r.push_lo==10&&r.push_hi==20&&r.pull_lo==30&&r.pull_hi==40);
    assert(e.choose(50,2,10,7,false,r)==0); // no extrapolation
    Evidence slower;
    slower.observe(true,2,1,50);slower.observe(true,8,3,60);
    slower.observe(false,5,5,20);slower.observe(false,20,10,30);
    assert(slower.choose(5,2,10,7,false,r)==0); // future cache value unpriced
    assert(slower.choose(5,2,10,7,true,r)==2);
    Evidence overlap;
    overlap.observe(true,2,1,10);overlap.observe(true,8,3,60);
    overlap.observe(false,5,5,20);overlap.observe(false,20,10,30);
    assert(overlap.choose(5,2,10,7,true,r)==0);
    std::vector<Point> crossed={{1,1,100},{3,3,10}};
    assert(!bracket(crossed,2,2).valid);
    uint64_t a=UINT64_MAX-1;add(a,3);assert(a==UINT64_MAX);
    std::cout<<"same-run full-cost envelope controls passed\n";
}

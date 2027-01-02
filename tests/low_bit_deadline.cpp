#include "../cuda/low_bit_deadline.hpp"
#include <cassert>
#include <iostream>
using namespace mgbfs::low_bit_deadline;
int main(){
    Meter m;
    assert(m.next(100000,1024,10000)==1024);
    assert(m.next(100,1024,10000)==100);
    assert(m.next(100,1024,0)==0);
    m.observe(10001,1000);
    assert(m.slow_ns_per_word==11&&m.next(100000,1024,11000)==1000);
    m.observe(21,2);assert(m.slow_ns_per_word==11);
    m.observe(12,1);assert(m.slow_ns_per_word==12);
    assert(m.next(100,1024,11)==0);
    assert(m.next(100,1024,UINT64_MAX)==100);
    Budget b(0);assert(b.finite()&&b.stop(nullptr,nullptr));
    Budget unlimited(UINT64_MAX);assert(!unlimited.finite()&&!unlimited.stop(nullptr,nullptr));
    struct Rank {uint64_t words=0;uint32_t blocks=1,threads=32;Meter meter;};
    std::array<Rank,3> ranks{{{13},{0},{9}}};
    std::array<uint64_t,3> done{};
    auto launch=[&](unsigned i,uint64_t begin,uint64_t length){
        assert(begin==done[i]&&length&&begin+length<=ranks[i].words);done[i]+=length;
    };
    auto sync=[](unsigned){};
    unsigned calls=0;
    auto cancel=[](void* p)->int{return ++*static_cast<unsigned*>(p)>1;};
    Budget available(UINT64_MAX-1);
    auto stop=bounded_scan(ranks,3,available,cancel,&calls,false,launch,sync);
    assert(stop==EXPIRED_OR_CANCELLED&&done[0]==1&&done[1]==0&&done[2]==1);
    // Uninterrupted execution sees disjoint contiguous chunks for every
    // rank; a serial sweep similarly covers all words exactly once.
    done={};assert(bounded_scan(ranks,3,available,nullptr,nullptr,false,launch,sync)==NONE);
    assert(done[0]==13&&done[1]==0&&done[2]==9);
    done={};assert(bounded_scan(ranks,3,available,nullptr,nullptr,true,launch,sync)==NONE);
    assert(done[0]==13&&done[1]==0&&done[2]==9);
    std::cout<<"budget and current-run envelope checks passed\n";
}

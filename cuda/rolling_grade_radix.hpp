#pragma once
#include <cstdint>
#include <stdexcept>
#ifdef __CUDACC__
#define ROLLING_HD __host__ __device__
#else
#define ROLLING_HD
#endif
namespace mgbfs::rolling_grade {
struct Radix {
    uint32_t colors=0,slots=0,powers[32]{};
    ROLLING_HD unsigned digit(uint32_t value,unsigned lane)const{
        return (value/powers[lane])%colors;
    }
};
inline Radix geometry(unsigned colors){
    if(colors<2)throw std::invalid_argument("rolling radix colors");
    Radix r{};r.colors=colors;uint64_t power=1;
    while(power<= (uint64_t{1}<<32)/colors){
        r.powers[r.slots++]=uint32_t(power);power*=colors;
    }
    if(!r.slots)throw std::invalid_argument("rolling radix geometry");
    return r;
}
// All old live ages exclude discovery, and only the reused age is retired.
ROLLING_HD inline unsigned replace_digit(unsigned old,unsigned target_slot,bool reached){
    return old?(old==target_slot?0:old):(reached?target_slot:0);
}
}
#undef ROLLING_HD

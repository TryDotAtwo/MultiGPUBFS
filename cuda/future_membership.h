// Exact residue-image membership with the physical signed-word contract.
#pragma once
#include <stdint.h>

struct MgbfsFutureTerm {uint32_t row,reserved;uint64_t coefficient;};
struct MgbfsFutureConstraint {uint64_t divisor;uint32_t begin,count;};
struct MgbfsFutureImage {uint32_t begin,count;};
struct MgbfsFutureCover {
    uint64_t modulus; // 0 denotes the whole word ring Z/(2^64)
    uint32_t rows,cols,image_count,constraint_count,term_count;
    const MgbfsFutureImage* images;
    const MgbfsFutureConstraint* constraints;
    const MgbfsFutureTerm* terms;
};

// v3: each label-image branch has its own physical output bound.
// The projected ring may be a common divisor, an lcm, or the word ring.
struct MgbfsFutureBranch {uint64_t physical_bound;uint32_t begin,count;};
struct MgbfsFutureCoverV3 {
    uint64_t modulus;
    uint32_t rows,cols,image_count,constraint_count,term_count;
    const MgbfsFutureBranch* images;
    const MgbfsFutureConstraint* constraints;
    const MgbfsFutureTerm* terms;
};
enum class MgbfsFutureMembership : uint8_t { Member,Excluded,Invalid };

#ifdef __CUDACC__
#define MGBFS_FUTURE_HD __host__ __device__
#define MGBFS_FUTURE_QUERY __device__
#else
#define MGBFS_FUTURE_HD
#define MGBFS_FUTURE_QUERY
#endif

MGBFS_FUTURE_HD inline bool mgbfs_future_shape(const MgbfsFutureCover& c) {
    return c.rows && c.cols && uint64_t(c.rows)*c.cols<=UINT32_MAX &&
           c.modulus<=UINT32_MAX && c.image_count && c.images &&
           (!c.constraint_count||c.constraints) && (!c.term_count||c.terms);
}
MGBFS_FUTURE_HD inline bool mgbfs_future_divisor(uint64_t q,uint64_t d) {
    if(q) return d>1 && d<=q && q%d==0;
    return d==0 || (d>1 && !(d&(d-1)));
}
MGBFS_FUTURE_HD inline uint64_t mgbfs_future_add(uint64_t acc,int64_t value,
                                                uint64_t coefficient,uint64_t d) {
    if(!d) return acc+uint64_t(value)*coefficient;
    if(!(d&(d-1))) return (acc+uint64_t(value)*coefficient)&(d-1);
    // Non-power divisors are at most u32: both the product of
    // canonical residues and the reduced addition fit u64.
    int64_t residue=value%int64_t(d);if(residue<0)residue+=int64_t(d);
    return (acc+(uint64_t(residue)*coefficient)%d)%d;
}

// The projected ring and physical output bound are distinct. Zero
// physical bound permits every signed word; a positive bound contains
// all post-action outputs of the certified graph.
MGBFS_FUTURE_HD inline bool mgbfs_future_physical_shape(const MgbfsFutureCover& c,uint64_t bound) {
    return mgbfs_future_shape(c)&&bound<=UINT32_MAX&&
           (!bound||(c.modulus&&bound%c.modulus==0));
}
// A checked image is a conjunction of congruences. This shared
// implementation is independent of the branch's physical interval.
template<class Cover,class Getter>
MGBFS_FUTURE_QUERY inline MgbfsFutureMembership mgbfs_future_check_image(
        const Cover& cover,uint32_t begin,uint32_t count,const Getter& get){
    if(begin>cover.constraint_count||count>cover.constraint_count-begin)
        return MgbfsFutureMembership::Invalid;
    for(uint32_t k=begin;k<begin+count;++k){
        const auto c=cover.constraints[k];
        if(!mgbfs_future_divisor(cover.modulus,c.divisor)||c.begin>cover.term_count||
           c.count>cover.term_count-c.begin)return MgbfsFutureMembership::Invalid;
        for(uint32_t col=0;col<cover.cols;++col){
            uint64_t residue=0;
            for(uint32_t j=c.begin;j<c.begin+c.count;++j){
                const auto t=cover.terms[j];
                if(t.row>=cover.rows||t.reserved||!t.coefficient||
                   (c.divisor&&t.coefficient>=c.divisor))return MgbfsFutureMembership::Invalid;
                residue=mgbfs_future_add(residue,get(t.row*cover.cols+col),t.coefficient,c.divisor);
            }
            if(residue)return MgbfsFutureMembership::Excluded;
        }
    }
    return MgbfsFutureMembership::Member;
}
// Getter(element) returns exact physical int64 state value.
template<class Getter>
MGBFS_FUTURE_QUERY inline MgbfsFutureMembership mgbfs_future_membership_projected(
        const MgbfsFutureCover& cover,uint64_t physical_bound,const Getter& get) {
    if(!mgbfs_future_physical_shape(cover,physical_bound))return MgbfsFutureMembership::Invalid;
    if(physical_bound) {
        for(uint32_t e=0;e<uint64_t(cover.rows)*cover.cols;++e){
            const int64_t v=get(e);
            if(v<0||uint64_t(v)>=physical_bound)return MgbfsFutureMembership::Excluded;
        }
    }
    for(uint32_t i=0;i<cover.image_count;++i) {
        const auto image=cover.images[i];
        const auto result=mgbfs_future_check_image(cover,image.begin,image.count,get);
        if(result!=MgbfsFutureMembership::Excluded)return result;
    }
    return MgbfsFutureMembership::Excluded;
}
MGBFS_FUTURE_HD inline bool mgbfs_future_shape_v3(const MgbfsFutureCoverV3& c) {
    return c.rows && c.cols && uint64_t(c.rows)*c.cols<=UINT32_MAX &&
           c.modulus<=UINT32_MAX && c.image_count && c.images &&
           (!c.constraint_count||c.constraints) && (!c.term_count||c.terms);
}
template<class Getter>
MGBFS_FUTURE_QUERY inline MgbfsFutureMembership mgbfs_future_membership_v3(
        const MgbfsFutureCoverV3& cover,const Getter& get) {
    if(!mgbfs_future_shape_v3(cover))return MgbfsFutureMembership::Invalid;
    for(uint32_t i=0;i<cover.image_count;++i){
        const auto branch=cover.images[i];
        if(branch.physical_bound>UINT32_MAX)return MgbfsFutureMembership::Invalid;
        bool in_range=true;
        if(branch.physical_bound){
            for(uint32_t e=0;e<uint64_t(cover.rows)*cover.cols;++e){
                const int64_t v=get(e);
                if(v<0||uint64_t(v)>=branch.physical_bound){in_range=false;break;}
            }
        }
        if(!in_range)continue;
        auto result=mgbfs_future_check_image(cover,branch.begin,branch.count,get);
        if(result!=MgbfsFutureMembership::Excluded)return result;
    }
    return MgbfsFutureMembership::Excluded;
}
// v1 compatibility: the physical domain is the residue ring itself.
template<class Getter>
MGBFS_FUTURE_QUERY inline MgbfsFutureMembership mgbfs_future_membership(
        const MgbfsFutureCover& cover,const Getter& get) {
    return mgbfs_future_membership_projected(cover,cover.modulus,get);
}
#undef MGBFS_FUTURE_HD
#undef MGBFS_FUTURE_QUERY

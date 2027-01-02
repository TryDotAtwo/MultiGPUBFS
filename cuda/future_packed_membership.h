#pragma once
#include "future_membership.h"
#include "affine_packed.h"

/* Exact homogeneous state (z,1) over the resident residue ring. Never
 * interpret packed bytes as original physical coordinates. */
#if defined(__CUDACC__)
#define MGBFS_PACKED_FUTURE_HD __host__ __device__
#define MGBFS_PACKED_FUTURE_QUERY __device__
#else
#define MGBFS_PACKED_FUTURE_HD
#define MGBFS_PACKED_FUTURE_QUERY
#endif

static MGBFS_PACKED_FUTURE_HD inline bool mgbfs_future_packed_shape(const MgbfsFutureCoverV3& c){
    if(!mgbfs_future_shape_v3(c)||c.modulus<2||c.cols!=1)return false;
    const uint32_t bits=mgbfs_affine_packed_digit_bits(uint32_t(c.modulus));
    // The coordinate compiler admits at most 256 u32 digits; the key
    // may live in a separately allocated byte-SoA row beyond inline 24.
    return c.rows-1<=256 && mgbfs_affine_packed_key_bytes(c.rows-1,bits)<=256*sizeof(uint32_t);
}

struct MgbfsFuturePackedGetter{
    const uint8_t* input;
    uint64_t stride,row;
    uint32_t bits,rank;
    MGBFS_PACKED_FUTURE_QUERY int64_t operator()(uint32_t coordinate) const{
        return coordinate==rank?1:int64_t(mgbfs_affine_packed_read_digit(input,stride,row,bits,coordinate));
    }
};

// All packed digits and the final homogeneous 1 have already passed
// canonical validation against q. Re-reading the complete key for every
// branch with a physical bound >=q cannot change membership. Branches
// with a genuinely smaller range retain the original exact check.
template<class Getter>
static MGBFS_PACKED_FUTURE_QUERY inline MgbfsFutureMembership mgbfs_future_packed_canonical_membership(
    const MgbfsFutureCoverV3& cover,const Getter& get){
    for(uint32_t i=0;i<cover.image_count;++i){
        const auto branch=cover.images[i];
        if(branch.physical_bound>UINT32_MAX)return MgbfsFutureMembership::Invalid;
        if(branch.physical_bound && branch.physical_bound<cover.modulus){
            bool inside=true;
            for(uint32_t e=0;e<cover.rows;++e){const int64_t x=get(e);
                if(x<0||uint64_t(x)>=branch.physical_bound){inside=false;break;}}
            if(!inside)continue;
        }
        auto result=mgbfs_future_check_image(cover,branch.begin,branch.count,get);
        if(result!=MgbfsFutureMembership::Excluded)return result;
    }
    return MgbfsFutureMembership::Excluded;
}

static MGBFS_PACKED_FUTURE_QUERY inline MgbfsFutureMembership mgbfs_future_packed_member(
    const MgbfsFutureCoverV3& cover,const uint8_t* input,uint64_t stride,uint64_t row){
    if(!mgbfs_future_packed_shape(cover)||!input||row>=stride)return MgbfsFutureMembership::Invalid;
    const auto q=uint32_t(cover.modulus);
    const auto rank=cover.rows-1,bits=mgbfs_affine_packed_digit_bits(q);
    const auto bytes=mgbfs_affine_packed_key_bytes(rank,bits);
    if(stride>SIZE_MAX/bytes||
        !mgbfs_affine_packed_key_is_canonical(input,stride,row,q,rank,bits,uint32_t(bytes)))
        return MgbfsFutureMembership::Invalid;
    return mgbfs_future_packed_canonical_membership(cover,MgbfsFuturePackedGetter{input,stride,row,bits,rank});
}

#undef MGBFS_PACKED_FUTURE_HD
#undef MGBFS_PACKED_FUTURE_QUERY

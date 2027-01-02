#include "../cuda/future_packed_membership.h"
#include <cassert>
#include <chrono>
#include <iostream>
#include <vector>
#include <array>
using Clock=std::chrono::steady_clock;
struct CountingGetter {MgbfsFuturePackedGetter get;uint64_t* reads;
 int64_t operator()(uint32_t i)const{++*reads;return get(i);}};
static void set(std::vector<uint8_t>& bytes,uint32_t stride,uint32_t row,uint32_t bits,uint32_t d,uint32_t v){
 for(uint32_t i=0;i<bits;++i){uint64_t p=uint64_t(d)*bits+i;auto&x=bytes[(p/8)*stride+row];x=uint8_t((x&~(1u<<(p%8)))|(((v>>i)&1u)<<(p%8)));}}
int main(){
 // Compare actual generic and optimized membership even when branch
 // bounds are smaller, heterogeneous, zero, invalid, or wider than q.
 for(uint32_t q:{2u,3u,6u,514u,65537u})for(uint32_t rank:{1u,9u,80u}){
   uint32_t bits=mgbfs_affine_packed_digit_bits(q),bytes=mgbfs_affine_packed_key_bytes(rank,bits),stride=8;
   std::vector<uint8_t> input(bytes*stride,0);
   for(uint32_t row=0;row<stride;++row)for(uint32_t i=0;i<rank;++i)set(input,stride,row,bits,i,(row*7+i*11)%q);
   MgbfsFutureConstraint cs[2]={{q,0,2},{q,2,1}};MgbfsFutureTerm ts[3]={{0,0,1},{rank,0,q-1},{rank-1,0,1}};
   for(uint64_t b:{uint64_t(0),uint64_t(1),uint64_t(q-1),uint64_t(q),uint64_t(q)+1,uint64_t(UINT32_MAX)+1}){
       MgbfsFutureBranch branches[2]={{b,0,1},{q,1,1}};MgbfsFutureCoverV3 cover{q,rank+1,1,2,2,3,branches,cs,ts};
       for(uint32_t row=0;row<stride;++row){MgbfsFuturePackedGetter get{input.data(),stride,row,bits,rank};
         assert(mgbfs_future_membership_v3(cover,get)==mgbfs_future_packed_member(cover,input.data(),stride,row));}
   }
 }
 // Worst-case useful union: each sparse branch has one independent
 // binary congruence, and the offered key fails every branch.
 const uint32_t q=2,rank=80,stride=4096,bits=1,bytes=mgbfs_affine_packed_key_bytes(rank,bits);
 std::vector<uint8_t> input(bytes*stride,0);std::vector<MgbfsFutureBranch> branches;std::vector<MgbfsFutureConstraint> cs;std::vector<MgbfsFutureTerm> ts;
 for(uint32_t i=0;i<rank;++i){branches.push_back({q,i,1});cs.push_back({q,2*i,2});ts.push_back({i,0,1});ts.push_back({rank,0,1});}
 MgbfsFutureCoverV3 cover{q,rank+1,1,rank,rank,2*rank,branches.data(),cs.data(),ts.data()};
 uint64_t old_reads=0,new_reads=0;
 CountingGetter a{{input.data(),stride,0,bits,rank},&old_reads},b{{input.data(),stride,0,bits,rank},&new_reads};
 assert(mgbfs_future_membership_v3(cover,a)==MgbfsFutureMembership::Excluded);
 assert(mgbfs_future_packed_canonical_membership(cover,b)==MgbfsFutureMembership::Excluded);
 assert(old_reads==uint64_t(rank)*(rank+3)&&new_reads==2*rank);
 auto elapsed=[&](bool optimized){auto start=Clock::now();uint64_t excluded=0;
   for(uint32_t row=0;row<stride;++row){
      assert(mgbfs_affine_packed_key_is_canonical(input.data(),stride,row,q,rank,bits,bytes));
      MgbfsFuturePackedGetter get{input.data(),stride,row,bits,rank};
      const auto v=optimized?mgbfs_future_packed_canonical_membership(cover,get):mgbfs_future_membership_v3(cover,get);
      excluded+=v==MgbfsFutureMembership::Excluded;
   }assert(excluded==stride);return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
 std::array<double,2> old{},now{};old[0]=elapsed(false);now[0]=elapsed(true);now[1]=elapsed(true);old[1]=elapsed(false);
 std::cout<<"getter calls: "<<old_reads<<" -> "<<new_reads<<"; matched 4096 key host milliseconds "<<old[0]<<", "<<old[1]<<" -> "<<now[0]<<", "<<now[1]<<"\n";
}

#include "../cuda/future_packed_membership.h"
#include <cassert>
#include <vector>
#include <iostream>

int main(){
 // Test exact equality of linear congruence on a packed digit and
 // homogeneous constant. Vary composite, prime, and multi-byte digit.
 for(uint32_t q:{2u,3u,6u,257u,65537u,2147483647u}){
   const uint32_t bits=mgbfs_affine_packed_digit_bits(q),rank=2;
   const uint32_t bytes=mgbfs_affine_packed_key_bytes(rank,bits),stride=3;
   std::vector<uint8_t> input(bytes*stride);
   // z_0=1, z_1 arbitrary -> z_0-1=0 mod q.
   MgbfsFutureBranch b{q,0,1};
   MgbfsFutureConstraint c{q,0,2};
   MgbfsFutureTerm t[2]={{0,0,1},{2,0,q-1}};
   MgbfsFutureCoverV3 cover{q,rank+1,1,1,1,2,&b,&c,t};
   auto set=[&](uint32_t row,uint32_t digit,uint32_t v){
     for(uint32_t i=0;i<bits;++i){
      uint64_t at=uint64_t(digit)*bits+i;
      auto& x=input[(at/8)*stride+row];
      x=uint8_t((x&~(1u<<(at%8)))|(((v>>i)&1u)<<(at%8)));
     }
   };
   set(0,0,1);set(0,1,q-1);
   set(1,0,0);set(1,1,q-1);
   set(2,0,q-1);set(2,1,1);
   assert(mgbfs_future_packed_member(cover,input.data(),stride,0)==MgbfsFutureMembership::Member);
   assert(mgbfs_future_packed_member(cover,input.data(),stride,1)==MgbfsFutureMembership::Excluded);
   assert(mgbfs_future_packed_member(cover,input.data(),stride,2)==(q==2?MgbfsFutureMembership::Member:MgbfsFutureMembership::Excluded));
   const uint32_t tail=(rank*bits)%8;
   if(tail){
     input[(bytes-1)*stride]|=uint8_t(1u<<tail);
     assert(mgbfs_future_packed_member(cover,input.data(),stride,0)==MgbfsFutureMembership::Invalid);
   }
   if((uint64_t(1)<<bits)>q){
     set(1,0,q);
     assert(mgbfs_future_packed_member(cover,input.data(),stride,1)==MgbfsFutureMembership::Invalid);
   }
   assert(mgbfs_future_packed_member(cover,input.data(),stride,stride)==MgbfsFutureMembership::Invalid);
 }
 std::cout<<"packed homogeneous membership exact on all test rings\n";
}

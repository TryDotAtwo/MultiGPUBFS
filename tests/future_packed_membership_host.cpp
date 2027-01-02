#include "../cuda/future_packed_membership.h"
#include <cassert>
#include <vector>
#include <iostream>

int main(){
 // Test exact equality of linear congruence on a packed digit and
 // homogeneous constant. Vary composite, prime, and multi-byte digit.
 for(uint32_t q:{2u,3u,6u,257u,65537u,2147483647u,4294967291u})for(uint32_t rank:{2u,7u}){
   const uint32_t bits=mgbfs_affine_packed_digit_bits(q);
   const uint32_t bytes=mgbfs_affine_packed_key_bytes(rank,bits),stride=3;
   std::vector<uint8_t> input(bytes*stride);
   // z_0=1, z_1 arbitrary -> z_0-1=0 mod q.
   MgbfsFutureBranch b{q,0,1};
   MgbfsFutureConstraint c{q,0,2};
   MgbfsFutureTerm t[2]={{0,0,1},{rank,0,q-1}};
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
   // The actual shared native transition byte routine supports every
   // byte of the complete key, not just the inline record prefix.
   MgbfsAffinePackedProgramV1 program{};
   std::vector<uint64_t> offsets(rank+1,0);std::vector<uint32_t> bias(rank,0);
   bias[0]=1;bias[rank-1]=q-1;
   program.prime=q;program.rank=rank;program.digit_bits=bits;
   program.packed_bytes=bytes;program.generators=1;
   program.transition_row_offsets=offsets.data();program.transition_bias=bias.data();
   std::vector<uint8_t> child(bytes);
   for(uint32_t byte=0;byte<bytes;++byte)
     child[byte]=mgbfs_affine_packed_transition_byte(&program,input.data(),stride,0,0,byte);
   assert(mgbfs_affine_packed_key_is_canonical(child.data(),1,0,q,rank,bits,bytes));
   assert(mgbfs_affine_packed_read_digit(child.data(),1,0,bits,0)==(2ull%q));
   assert(mgbfs_affine_packed_read_digit(child.data(),1,0,bits,rank-1)==
          (rank==2?(uint64_t(q-1)*2)%q:q-1));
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
 // Actual product-coset wire with a proper divisor of the modulus,
 // including a disjunction of independently certified branches.
 for(uint32_t q:{4u,6u,12u,514u,1024u}){
   const uint32_t rank=2,bits=mgbfs_affine_packed_digit_bits(q),bytes=mgbfs_affine_packed_key_bytes(rank,bits);
   for(uint32_t d:{2u,q}){
     const uint32_t choices[5]={0,1,d-1,d%q,q-1},stride=25;
     std::vector<uint8_t> input(bytes*stride,0);
     MgbfsFutureBranch branches[2]={{q,0,1},{q,1,1}};
     MgbfsFutureConstraint constraints[2]={{d,0,2},{d,2,1}};
     MgbfsFutureTerm terms[3]={{0,0,1},{rank,0,d-1},{1,0,1}};
     MgbfsFutureCoverV3 cover{q,rank+1,1,2,2,3,branches,constraints,terms};
     auto set=[&](uint32_t row,uint32_t digit,uint32_t v){for(uint32_t i=0;i<bits;++i){uint64_t at=uint64_t(digit)*bits+i;input[(at/8)*stride+row]|=uint8_t(((v>>i)&1u)<<(at%8));}};
     for(uint32_t a=0;a<5;++a)for(uint32_t b=0;b<5;++b){uint32_t row=a*5+b;set(row,0,choices[a]);set(row,1,choices[b]);
       bool inside=choices[a]%d==1||choices[b]%d==0;
       assert(mgbfs_future_packed_member(cover,input.data(),stride,row)==(inside?MgbfsFutureMembership::Member:MgbfsFutureMembership::Excluded));}
   }
 }
 std::cout<<"packed homogeneous membership exact on all test rings\n";
}

#include "../cuda/future_packed_membership.h"
#include <cassert>
#include <algorithm>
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
 // Same q-ring future proof on heterogeneous ordinal keys; include
 // a zero-width physical residue and a proper branch range.
 {
   constexpr uint32_t q=60,rank=6,stride=5;
   std::vector<uint32_t> mod{60,5,3,1,2,1};
   std::vector<uint64_t> metadata;uint64_t bit=0;
   for(auto m:mod){metadata.push_back((bit<<32)|m);bit+=mgbfs_affine_packed_digit_bits(m);}
   metadata.push_back(bit<<32);
   MgbfsAffinePackedProgramV1 program{};
   program.abi_version=MGBFS_AFFINE_PACKED_IDEAL_SPARSE_V4;program.struct_bytes=sizeof(program);
   program.rank=rank;program.prime=q;program.digit_bits=mgbfs_affine_packed_digit_bits(q);
   program.packed_bytes=uint32_t((bit+7)/8);program.transition_row_offsets=metadata.data();
   uint32_t ready[2]={0,MGBFS_AFFINE_PACKED_READY_V1};
   MgbfsFutureBranch branches[2]={{q,0,1},{30,1,1}};
   MgbfsFutureConstraint constraints[2]={{12,0,3},{10,3,2}};
   MgbfsFutureTerm terms[5]={{0,0,1},{1,0,5},{rank,0,11},{2,0,1},{rank,0,2}};
   MgbfsFutureCoverV3 cover{q,rank+1,1,2,2,5,branches,constraints,terms};
   std::vector<uint8_t> keys(program.packed_bytes*stride);
   int64_t actual[rank+1];
   struct Getter{const int64_t* x;int64_t operator()(uint32_t i)const{return x[i];}};
   for(uint32_t a=0;a<60;++a)for(uint32_t b=0;b<5;++b)for(uint32_t c=0;c<3;++c)for(uint32_t d=0;d<2;++d){
     uint32_t ord[]={a,b,c,0,d,0};std::fill(keys.begin(),keys.end(),0);
     for(uint32_t i=0;i<rank;++i){
       actual[i]=ord[i]*(q/mod[i]);auto at=metadata[i]>>32;
       for(uint32_t k=0;k<mgbfs_affine_packed_digit_bits(mod[i]);++k)
         keys[((at+k)/8)*stride+2]|=uint8_t(((ord[i]>>k)&1u)<<((at+k)%8));
     }
     actual[rank]=1;
     auto expected=mgbfs_future_membership_v3(cover,Getter{actual});
     assert(mgbfs_future_packed_ideal_member(cover,program,ready,keys.data(),stride,2)==expected);
   }
   keys[(program.packed_bytes-1)*stride+2]|=0x80;
   assert(mgbfs_future_packed_ideal_member(cover,program,ready,keys.data(),stride,2)==MgbfsFutureMembership::Invalid);
   ready[1]=0;assert(mgbfs_future_packed_ideal_member(cover,program,ready,keys.data(),stride,2)==MgbfsFutureMembership::Invalid);
 }
 std::cout<<"packed homogeneous membership exact on all test rings\n";
}

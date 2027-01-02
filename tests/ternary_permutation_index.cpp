#include "ternary_permutation_index.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <random>
using namespace mgbfs::ternary_permutation;
int main(){
 std::mt19937_64 rng(5471);uint64_t checks=0;
 for(unsigned n=2;n<=20;++n){
  for(unsigned trial=0;trial<100;++trial){
   Chart ch{};ch.n=n;
   std::array<uint8_t,max_degree>a{},b{},move{},child{};
   for(unsigned i=0;i<n;++i){move[i]=i;unsigned token=i==0?0:rng()%(ch.labels+1);
     if(token==ch.labels)++ch.labels;++ch.counts[token];a[i]=token;}
   ch.domain=mgbfs::graded_permutation::factorial(n);
   for(unsigned j=0;j<ch.labels;++j)ch.domain/=mgbfs::graded_permutation::factorial(ch.counts[j]);
   std::sort(a.begin(),a.begin()+n);
   uint64_t cap=std::min<uint64_t>(ch.domain,100);
   for(uint64_t k=0;k<cap;++k){
    uint64_t rank=ch.domain<=100?k:rng()%ch.domain;
    decode(ch,rank,b.data());
    assert(encode(ch,b.data(),nullptr)==rank);
    uint8_t counts[max_degree];std::copy_n(ch.counts,ch.labels,counts);
    uint64_t M=ch.domain,oracle=0;
    for(unsigned i=0;i<n;++i){
      for(unsigned t=0;t<b[i];++t)oracle+=uint64_t((__uint128_t(M)*counts[t])/(n-i));
      M=uint64_t((__uint128_t(M)*counts[b[i]])/(n-i));--counts[b[i]];
    }
    assert(oracle==rank);
    if(ch.domain<=100){assert(a==b);std::next_permutation(a.begin(),a.begin()+n);}
    std::shuffle(move.begin(),move.begin()+n,rng);
    for(unsigned i=0;i<n;++i)child[i]=b[move[i]];
    uint64_t childrank=encode(ch,b.data(),move.data());
    assert(childrank==encode(ch,child.data(),nullptr));
    decode(ch,childrank,a.data());
    assert(a==child);++checks;
    if(ch.domain<=100){decode(ch,k,a.data());std::next_permutation(a.begin(),a.begin()+n);}
   }
  }
 }
 std::cout<<checks<<" multiset index controls\n";
}

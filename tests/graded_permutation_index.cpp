#include "graded_permutation_index.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <random>
using namespace mgbfs::graded_permutation;
int main(){
 std::mt19937_64 rng(543123);uint64_t cases=0;
 for(unsigned n=2;n<=20;++n){
  std::array<uint8_t,max_degree> a{},b{},m{};
  for(unsigned i=0;i<n;++i)a[i]=m[i]=i;
  uint64_t rank=0;
  do{
   if(n>8){std::shuffle(a.begin(),a.begin()+n,rng);rank=physical_rank(n,a.data());}
   unsigned c=0;for(unsigned i=0;i<n;++i)for(unsigned j=i+1;j<n;++j)c^=a[i]>a[j];
   decode(n,rank/2,c,b.data());assert(a==b);
   std::shuffle(m.begin(),m.begin()+n,rng);
   for(unsigned i=0;i<n;++i)b[i]=a[m[i]];
   assert(encode(n,a.data(),m.data())==physical_rank(n,b.data())/2);
   ++cases;
   if(n>8){if(cases>=46234+uint64_t(n-8)*10000)break;}
   else ++rank;
  }while(n>8||std::next_permutation(a.begin(),a.begin()+n));
 }
 std::cout<<cases<<" controls\n";
}

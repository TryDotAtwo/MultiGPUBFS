#include "ternary_dihedral_index.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <random>
using namespace mgbfs::ternary_dihedral;
int main(){
 std::mt19937_64 rng(74291);uint64_t states=0,edges=0,local=0,direct=0,decoded=0;
 for(unsigned n=3;n<=17;++n){
  for(unsigned scenario=0;scenario<3;++scenario){
   Chart c{};c.n=n;std::array<uint8_t,degree_limit>a{},b{},child{},row{};
   unsigned anchors=2+!(n&1);
   for(unsigned i=0;i<n;++i){unsigned t=i<anchors||!scenario?i:anchors+(i-anchors)/(scenario+1);
     a[i]=t;++c.counts[t];c.labels=std::max(c.labels,t+1);}
   assert(initialize(c));const bool all=c.domain<=50000;
   std::sort(a.begin(),a.begin()+n);
   const uint64_t limit=all?c.domain:2000;std::vector<bool> seen(all?c.domain:0);
   for(uint64_t k=0;k<limit;++k){
    if(!all)std::shuffle(a.begin(),a.begin()+n,rng);
    const uint64_t id=encode(c,a.data());assert(id<c.domain);
    if(all){assert(!seen[id]);seen[id]=true;}
    decode(c,id,b.data());assert(a==b);++states;
    Transition transition(c,id);
    for(unsigned type=0;type<4;++type){
     if(type==0){unsigned s=rng()%n;for(unsigned i=0;i<n;++i)row[i]=(i+s)%n;}
     else if(type==1){unsigned s=rng()%n;for(unsigned i=0;i<n;++i)row[i]=(n+s-i)%n;}
     else if(type==2){unsigned i=rng()%n;for(unsigned j=0;j<n;++j)row[j]=j;std::swap(row[i],row[(i+1)%n]);}
     else{for(unsigned i=0;i<n;++i)row[i]=i;std::shuffle(row.begin(),row.begin()+n,rng);}
     for(unsigned i=0;i<n;++i)child[i]=a[row[i]];
     Work work;uint64_t got=transition.neighbor(c,row.data(),classify(n,row.data()),&work);
     assert(got==encode(c,child.data()));decode(c,got,b.data());assert(b==child);
     ++edges;local+=work==Work::phase;direct+=work==Work::direct;
    }
    decoded+=transition.decoded;
    if(all)std::next_permutation(a.begin(),a.begin()+n);
   }
   if(all)assert(std::all_of(seen.begin(),seen.end(),[](bool x){return x;}));
  }
 }
 std::cout<<states<<" states "<<edges<<" edges "<<local<<" phase "<<direct<<" direct "<<decoded<<" lazy ring decodes\n";
}

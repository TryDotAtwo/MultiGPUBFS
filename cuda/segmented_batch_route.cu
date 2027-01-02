// Bounded batch route prototype. No full-layer children, allocation, or CPU
// readback. A completed tile is scattered only after every queue fits.
#include "generic_route.h"
#include "launch_resources.cuh"
#include "generic_action.cuh"
#include "affine_packed_action.cuh"
#include "packed_route_record.cuh"
#include "permutation_bitmap.cuh"
#include "bitmap_owner_page.cuh"
#include "bitmap_pack4_action.cuh"
#include "bitmap_pack4_route.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include "csr_frontier_access.cuh"
#include "dense_bitmap_active.cuh"
#include "segmented_warp_route.cuh"
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

namespace {
constexpr size_t kAlignment=256;
struct BatchWorkspace {
 size_t keys_in,keys_out,origins_in,origins_out,identity,bounds,active_origins,temp,total,temp_bytes;
};
bool advance(size_t &cursor,size_t bytes,size_t *offset){
 if(cursor>std::numeric_limits<size_t>::max()-(kAlignment-1))return false;
 cursor=(cursor+kAlignment-1)&~(kAlignment-1);*offset=cursor;
 if(bytes>std::numeric_limits<size_t>::max()-cursor)return false;
 cursor+=bytes;return true;
}
int bits_needed(uint32_t n){int b=0;uint32_t v=n-1;while(v){v>>=1;++b;}return b?b:1;}
cudaError_t layout(uint32_t children,uint32_t buckets,BatchWorkspace *w,bool sparse=false,bool skip_loops=false){
 if(!w||!buckets||buckets>128u*4096u||children>=0x7fffffffU)return cudaErrorInvalidValue;
 *w={};if(!children)return cudaSuccess;
 size_t temp=0;
 cudaError_t rc=cub::DeviceRadixSort::SortPairs(nullptr,temp,
  static_cast<const uint32_t*>(nullptr),static_cast<uint32_t*>(nullptr),
  static_cast<const uint32_t*>(nullptr),static_cast<uint32_t*>(nullptr),
  int(children),0,bits_needed(buckets+uint32_t(skip_loops)));
 if(rc!=cudaSuccess)return rc;
 size_t cursor=0;
 if(!advance(cursor,size_t(children)*4,&w->keys_in)||
    !advance(cursor,size_t(children)*4,&w->keys_out)||
    !advance(cursor,size_t(children)*4,&w->origins_in)||
    !advance(cursor,size_t(children)*4,&w->origins_out)||
    !advance(cursor,size_t(children)*8,&w->identity)||
    !advance(cursor,size_t(buckets)*2*sizeof(uint32_t),&w->bounds)||
    (sparse&&!advance(cursor,size_t(children)*sizeof(uint32_t),&w->active_origins))||
    !advance(cursor,temp,&w->temp))return cudaErrorInvalidValue;
 w->temp_bytes=temp;w->total=cursor;return cudaSuccess;
}
static __device__ __constant__ uint32_t batch_bitmap_owner_page=0;
static __device__ __constant__ uint64_t batch_bitmap_owner_boundary=0;
extern "C" int mgbfs_bitmap_batch_set_owner_page(uint32_t page,uint64_t boundary){
 cudaError_t code=cudaMemcpyToSymbol(batch_bitmap_owner_page,&page,sizeof(page));if(code!=cudaSuccess)return int(code);
 return int(cudaMemcpyToSymbol(batch_bitmap_owner_boundary,&boundary,sizeof(boundary)));
}

// Read the parent before applying any generator. Each parent rank is
// reusable across every child in the tile; the usual route retains its state payload.
template<class T>
struct ParentCoordinates {
 const T* states;
 uint64_t stride;
 __device__ int64_t value(uint32_t row,uint32_t element) const {
  return states[uint64_t(element)*stride+row];
 }
};

template<class T>
__global__ void rank_tile_parents(const T* states,uint64_t stride,uint32_t count,
                                  BitmapDeviceDomain domain,uint32_t* ranks,uint32_t* error){
 const ParentCoordinates<T> parent{states,stride};
 for(uint32_t row=blockIdx.x*blockDim.x+threadIdx.x;row<count;row+=blockDim.x*gridDim.x){
  uint64_t id=0;
  if(!bitmap_rank(domain,parent,row,&id)||id>UINT32_MAX){
   atomicOr(error,8u);
   id=0;
  }
  ranks[row]=uint32_t(id);
 }
}

// On the certified line, each nonloop swap touches a minority symbol and a
// position can touch at most two edges. Scan each parent once and leave the
// unused bounded slots behind a sentinel sort key. Child IDs retain the
// original generator order, including for relabeled generator lists.
template<class T>
__global__ void adjacent_boundaries(ActionT<T> action,const uint32_t* edge_to_generator,
 uint32_t moves,uint32_t* origins,uint32_t* error){
 for(uint32_t parent=blockIdx.x*blockDim.x+threadIdx.x;parent<action.count;parent+=blockDim.x*gridDim.x){
  uint32_t used=0;
  const uint32_t first=parent*moves;
  T previous=action.parents[parent];
  for(uint32_t element=1;element<action.elements;element++){
   const T current=action.parents[uint64_t(element)*action.stride+parent];
   if(previous!=current){
    const uint32_t generator=edge_to_generator[element-1];
    if(used==moves||generator>=action.generators){atomicOr(error,8u);break;}
    origins[first+used++]=parent*action.generators+generator;
   }
   previous=current;
  }
  for(;used<moves;used++)origins[first+used]=UINT32_MAX;
 }
}

template<class T>
__device__ bool permutation_self_loop(ActionT<T> action,uint32_t child){
 const uint32_t parent=child/action.generators;
 const uint32_t* permutation=action.permutations+uint64_t(child%action.generators)*action.elements;
 for(uint32_t e=0;e<action.elements;e++){
  const uint32_t source=permutation[e];
  if(source!=e&&action.parents[uint64_t(source)*action.stride+parent]!=
                action.parents[uint64_t(e)*action.stride+parent])return false;
 }
 return true;
}

template<class Action,bool Bitmap,bool Immutable,bool Interval,bool Sparse,bool SkipLoops>
__global__ void prepare(Action action,BitmapDeviceDomain domain,uint32_t word_shard,
 uint64_t seed,uint32_t bits,uint32_t world,uint32_t shards,const uint32_t* map,
 const uint64_t* cuts,uint32_t* keys,uint32_t* origins,uint64_t* identity,uint32_t* error,uint32_t layout_page,uint64_t layout_boundary,const uint32_t* parent_ranks,const uint64_t* xor_masks,const uint32_t* active,uint32_t count){
 for(uint32_t slot=blockIdx.x*blockDim.x+threadIdx.x;slot<count;slot+=blockDim.x*gridDim.x){
  uint32_t child=slot;
  if constexpr(SkipLoops){
   if constexpr(Sparse)child=active[slot];
   const bool omitted=Sparse?child==UINT32_MAX:permutation_self_loop(action,child);
   if(omitted){keys[slot]=world*shards;origins[slot]=slot;continue;}
  }
  uint64_t id=0;uint32_t owner=0,shard=0,valid=1;
  if constexpr(Bitmap){
   if constexpr(std::is_same_v<Action,BitmapPack4Action>){
    bool ranked;
    if constexpr(Interval){
     ranked=action.template rank_candidate<true>(domain,child,&id,
#ifdef MGBFS_PACK4_FAULT_DIAGNOSTICS
         error,
#endif
         layout_page&mgbfs_bitmap_suffix_mask);
    }else if(layout_page==mgbfs_bitmap_relative_order){
     ranked=action.rank_relative_order(child,&id);
    }else{
#ifdef MGBFS_PACK4_FAULT_DIAGNOSTICS
     ranked=action.rank_candidate(domain,child,&id,error);
#else
     ranked=action.rank_candidate(domain,child,&id);
#endif
    }
    if(!ranked){atomicOr(error,8u);valid=0;}
   }else if(parent_ranks){
    id=uint64_t(parent_ranks[child/action.generators])^xor_masks[child%action.generators];
    if(id>=domain.total){atomicOr(error,8u);valid=0;}
   }else if(!bitmap_rank(domain,action,child,&id)){atomicOr(error,8u);valid=0;}
   if(valid){
    if constexpr(Interval){
     id=mgbfs_interval_owner_id(id,world,domain.total);
    }else if constexpr(Immutable){
     if(layout_page!=mgbfs_bitmap_relative_order)id=mgbfs_bitmap_permute_owner_id(id,world,layout_page,layout_boundary);
    }else id=mgbfs_bitmap_permute_owner_id(id,world,batch_bitmap_owner_page,batch_bitmap_owner_boundary);
    owner=uint32_t(id%world);
    uint64_t key=word_shard?((id/world)>>6):id;
    shard=uint32_t((uint64_t(uint32_t(mix64(key)))*shards)>>32);
   }
  }else{
   id=action.hash(child,seed,bits);
   uint32_t high=uint32_t(id>>32);
   if(cuts){
    if(cuts[0]!=0||cuts[world]!=(uint64_t(1)<<32)){atomicOr(error,4u);valid=0;}
    if(valid){
     uint32_t low=0,upper=world;
     while(low+1<upper){uint32_t mid=low+(upper-low)/2;if(uint64_t(high)<cuts[mid])upper=mid;else low=mid;}
     owner=low;if(!(cuts[owner]<=high&&high<cuts[owner+1])){atomicOr(error,4u);valid=0;}
    }
   }else owner=uint32_t((uint64_t(high)*world)>>32);
   shard=uint32_t((uint64_t(uint32_t(id))*shards)>>32);
  }
  uint32_t rank=valid?(map?map[owner]:owner):0;
  if(rank>=world){atomicOr(error,2u);valid=0;rank=0;}
  keys[slot]=valid?rank*shards+shard:0;origins[slot]=slot;identity[slot]=id;
 }
}
__global__ void mark_bounds(const uint32_t* sorted,uint32_t n,uint32_t buckets,
 uint32_t* begins,uint32_t* ends,const uint32_t* error){
 if(*error)return;
 for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(blockDim.x)*gridDim.x){
  uint32_t bucket=sorted[i];if(bucket>=buckets)continue;
  if(!i||sorted[i-1]!=bucket)begins[bucket]=i;
  if(i+1==n||sorted[i+1]!=bucket)ends[bucket]=i+1;
 }
}
__global__ void finish_counts(const uint32_t* begins,const uint32_t* ends,
 uint32_t buckets,uint32_t capacity,uint32_t* counts,uint32_t* error){
 for(uint32_t q=blockIdx.x*blockDim.x+threadIdx.x;q<buckets;q+=blockDim.x*gridDim.x){
  uint32_t count=ends[q]-begins[q];counts[q]=count;
  if(count>capacity)atomicOr(error,1u);
 }
}
// Origin records carry shard rather than queue; avoid relying on launch geometry.
template<class T,bool Packed,bool Compact,bool Sparse,bool SkipLoops,class Action>
__global__ void scatter_exact(Action action,uint32_t source,uint32_t shards,uint32_t capacity,uint64_t begin,
 const uint32_t* sorted_keys,const uint32_t* sorted_origins,const uint64_t* identity,
 const uint32_t* begins,const uint32_t* ends,uint32_t n,GenericRouteRecord* output,T* states,const uint32_t* error,
 const uint32_t* active,uint32_t buckets){
 if(*error)return;
 for(uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
  const uint32_t queue=sorted_keys[i],slot=sorted_origins[i];
  uint32_t child=slot;
  if constexpr(SkipLoops){if(queue>=buckets)continue;}
  if constexpr(Sparse)child=active[slot];
  const uint32_t row=i-begins[queue];
  const uint64_t output_row=Compact?i:uint64_t(queue)*capacity+row;
  if constexpr(Packed){
   if constexpr(is_affine_packed_action<Action>)output[output_row]=action.inline_record(child,identity[slot]);
   else output[output_row]=pack_route_state(action,child,identity[slot]);
  }else{
   output[output_row]={identity[slot],begin+child/action.generators,source,child%action.generators,queue%shards,0};
   if constexpr(is_affine_packed_action<Action>){
    static_assert(std::is_same_v<T,uint8_t>);
    const uint64_t stride=Compact?ends[queue]-begins[queue]:capacity;
    const uint64_t base=Compact?uint64_t(begins[queue])*action.elements+row:
     uint64_t(queue)*action.elements*capacity+row;
    action.write_payload(child,states+base,stride);
   }else for(uint32_t e=0;e<action.elements;e++){
    const uint64_t state_row=Compact?uint64_t(begins[queue])*action.elements+uint64_t(e)*(ends[queue]-begins[queue])+row:
     (uint64_t(queue)*action.elements+e)*capacity+row;
    states[state_row]=T(action.value(child,e));
   }
  }
 }
}
// Each slot is installed once. A different state sharing a slot, even with
// the same routing hash, passes through to the exact owner.
template<bool Sparse>
__global__ void prefilter_wide_remote_states(ActionT<int64_t> action, uint32_t rows,
 uint32_t source, uint32_t shards, uint32_t buckets, uint32_t cache_mask,
 uint32_t* cache, uint32_t* keys, const uint64_t* hashes, const uint32_t* active, uint32_t* status) {
 if (status[0]) return;
 uint32_t removed = 0;
 for (uint32_t row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
      row += blockDim.x * gridDim.x) {
  if constexpr (Sparse) {
   // The sparse prepare kernel does not fill hashes for inactive slots.
   if (keys[row] == buckets) continue;
  }
  if (keys[row] / shards == source) continue;
  const uint64_t hash = hashes[row];
  const uint32_t first = atomicCAS(cache + (mix64(hash) & cache_mask), UINT32_MAX, row);
  // Equal hashes imply the same destination and shard. The slot winner always
  // survives and its immutable action origin identifies the exact row.
  if (first == UINT32_MAX || hashes[first] != hash) continue;
  const uint32_t child = Sparse ? active[row] : row;
  const uint32_t first_child = Sparse ? active[first] : first;
  uint32_t element = 0;
  while (element < action.elements && action.value(child, element) == action.value(first_child, element))
   ++element;
  if (element == action.elements) {
   keys[row] = buckets;
   ++removed;
  }
 }
 using Reduce = cub::BlockReduce<uint32_t, 256>;
 __shared__ Reduce::TempStorage shared;
 const uint32_t block_removed = Reduce(shared).Sum(removed);
 if (threadIdx.x == 0 && block_removed) atomicAdd(status + 1, block_removed);
}

template<class T,bool Bitmap,bool Packed,bool Immutable,bool Compact,bool Interval=false,bool Sparse=false,bool SkipLoops=Sparse,bool FilterWide=false,class Action>
int launch(Action action,BitmapDeviceDomain domain,uint32_t word_shard,
 uint64_t seed,uint32_t bits,uint32_t world,uint32_t source,uint32_t shards,uint32_t capacity,
 uint64_t begin,const uint32_t* map,const uint64_t* cuts,GenericRouteRecord* queues,
 uint32_t* counts,uint32_t* error,void* states,void* scratch,const BatchWorkspace& w,cudaStream_t stream,uint32_t layout_page,uint64_t layout_boundary,const uint64_t* xor_masks=nullptr,const uint32_t* edge_to_generator=nullptr,uint32_t moves=0){
 static_assert(!FilterWide || (!Bitmap && !Packed && Compact && std::is_same_v<T,int64_t>));
 uint32_t n=action.count*(Sparse?moves:action.generators),buckets=world*shards;
 cudaError_t rc=cudaMemsetAsync(counts,0,size_t(buckets)*4,stream);if(rc!=cudaSuccess)return int(rc);
 if(!n)return int(cudaSuccess);
 char* base=static_cast<char*>(scratch);
 auto* ki=reinterpret_cast<uint32_t*>(base+w.keys_in);auto* ko=reinterpret_cast<uint32_t*>(base+w.keys_out);
 auto* oi=reinterpret_cast<uint32_t*>(base+w.origins_in);auto* oo=reinterpret_cast<uint32_t*>(base+w.origins_out);
 auto* ids=reinterpret_cast<uint64_t*>(base+w.identity);auto* first=reinterpret_cast<uint32_t*>(base+w.bounds);
 auto* last=first+buckets;
 rc=cudaMemsetAsync(first,0,size_t(buckets)*2*sizeof(uint32_t),stream);if(rc!=cudaSuccess)return int(rc);
 uint32_t blocks=(n+255)/256;if(blocks>65535)blocks=65535;
 uint32_t* active=nullptr;
 if constexpr(Sparse){
  active=reinterpret_cast<uint32_t*>(base+w.active_origins);
  const uint32_t parent_blocks=(action.count+255)/256;
  adjacent_boundaries<<<parent_blocks<65535?parent_blocks:65535,256,0,stream>>>(action,edge_to_generator,moves,active,error);
  if((rc=cudaGetLastError())!=cudaSuccess)return int(rc);
 }
 const uint32_t* parent_ranks=nullptr;
 if constexpr(Bitmap&&std::is_same_v<Action,ActionT<T>>){
  if(xor_masks){
   // The radix sort writes origins_out only after prepare has consumed the ranks.
   rank_tile_parents<<<(action.count+255)/256,256,0,stream>>>(action.parents,action.stride,action.count,domain,oo,error);
   if((rc=cudaGetLastError())!=cudaSuccess)return int(rc);
   parent_ranks=oo;
  }
 }
 prepare<Action,Bitmap,Immutable,Interval,Sparse,SkipLoops><<<blocks,256,0,stream>>>(action,domain,word_shard,seed,bits,world,shards,map,cuts,ki,oi,ids,error,layout_page,layout_boundary,parent_ranks,xor_masks,active,n);
 if((rc=cudaGetLastError())!=cudaSuccess)return int(rc);
 if constexpr (FilterWide) {
  if (n >= 2) {
   // Radix owns keys_out only after this kernel. The cache uses at most one
   // entry per route row, bounded independently by 64K entries.
   const uint32_t usable = std::min(n, 1u << 16);
   const uint32_t slots = 1u << (bits_needed(usable + 1) - 1);
   rc = cudaMemsetAsync(ko, 0xff, size_t(slots) * sizeof(*ko), stream);
   if (rc != cudaSuccess) return int(rc);
   prefilter_wide_remote_states<Sparse><<<blocks, 256, 0, stream>>>(
    action, n, source, shards, buckets, slots - 1, ko, ki, ids, active, error);
   if ((rc = cudaGetLastError()) != cudaSuccess) return int(rc);
  }
 }
 size_t temp_bytes=w.temp_bytes;
 rc=cub::DeviceRadixSort::SortPairs(base+w.temp,temp_bytes,ki,ko,oi,oo,int(n),0,bits_needed(buckets+uint32_t(SkipLoops || FilterWide)),stream);
 if(rc!=cudaSuccess)return int(rc);
 mark_bounds<<<blocks,256,0,stream>>>(ko,n,buckets,first,last,error);
 if((rc=cudaGetLastError())!=cudaSuccess)return int(rc);
 uint32_t qblocks=(buckets+255)/256;if(qblocks>65535)qblocks=65535;
 finish_counts<<<qblocks,256,0,stream>>>(first,last,buckets,capacity,counts,error);
 if((rc=cudaGetLastError())!=cudaSuccess)return int(rc);
 scatter_exact<T,Packed,Compact,Sparse,SkipLoops || FilterWide><<<blocks,256,0,stream>>>(action,source,shards,capacity,begin,ko,oo,ids,first,last,n,queues,static_cast<T*>(states),error,active,buckets);
 return int(cudaGetLastError());
}
}
extern "C" int mgbfs_segmented_batch_route_scratch_bytes(uint32_t children,uint32_t buckets,size_t* bytes){
 if(!bytes)return int(cudaErrorInvalidValue);BatchWorkspace w{};cudaError_t rc=layout(children,buckets,&w);
 if(rc==cudaSuccess)*bytes=w.total;return int(rc);
}

extern "C" int mgbfs_segmented_loop_free_scratch_v1(uint32_t children,uint32_t buckets,uint32_t sparse,size_t* bytes){
 if(!bytes||sparse>1)return int(cudaErrorInvalidValue);
 BatchWorkspace workspace{};
 const cudaError_t status=layout(children,buckets,&workspace,sparse!=0,true);
 if(status==cudaSuccess)*bytes=workspace.total;
 return int(status);
}

template<class T,bool Packed,bool Compact,bool FilterWide=false>
int launch_loop_free(ActionT<T> action,uint32_t moves,const uint32_t* edge_to_generator,
 uint64_t seed,uint32_t bits,uint32_t world,uint32_t source,uint32_t shards,uint32_t capacity,
 const uint32_t* map,const uint64_t* cuts,GenericRouteRecord* queues,uint32_t* counts,uint32_t* error,
 void* states,void* scratch,const BatchWorkspace& workspace,cudaStream_t stream){
 if(moves)return launch<T,false,Packed,false,Compact,false,true,true,FilterWide>(action,{},0,seed,bits,world,source,shards,capacity,0,map,cuts,queues,counts,error,states,scratch,workspace,stream,0,0,nullptr,edge_to_generator,moves);
 if constexpr(FilterWide)return int(cudaErrorInvalidValue);
 return launch<T,false,Packed,false,Compact,false,false,true>(action,{},0,seed,bits,world,source,shards,capacity,0,map,cuts,queues,counts,error,states,scratch,workspace,stream,0,0);
}

template<bool Compact,bool FilterWide=false>
int loop_free_route(uint32_t state_bytes,uint32_t elements,uint32_t generators,
 const void* parents,uint32_t count,uint64_t stride,const uint32_t* permutations,
 const uint32_t* edge_to_generator,uint32_t moves,uint64_t seed,uint32_t bits,uint32_t world,
 uint32_t source,uint32_t shards,uint32_t capacity,const uint32_t* map,const uint64_t* cuts,
 GenericRouteRecord* queues,uint32_t* counts,uint32_t* error,void* states,
 void* scratch,size_t scratch_bytes,void* opaque_stream){
 const uint32_t route_bound=moves?moves:generators;
 if constexpr(FilterWide){
  if(state_bytes!=sizeof(int64_t)||!moves||world<2)return int(cudaErrorInvalidValue);
 }
 if((state_bytes!=1&&state_bytes!=8)||!elements||!generators||count>stride||
    (moves&&(!edge_to_generator||generators!=elements-1||moves>=generators))||
    uint64_t(count)*route_bound>=0x7fffffffULL||uint64_t(count)*generators>UINT32_MAX||
    bits>64||!world||world>128||source>=world||!shards||shards>4096||!capacity||
    !parents||!permutations||!queues||!counts||!error||
    ((state_bytes!=1||elements>packed_route_max_elements)&&!states)||
    uint64_t(world)*shards>SIZE_MAX/sizeof(GenericRouteRecord)/capacity)return int(cudaErrorInvalidValue);
 BatchWorkspace workspace{};
 const cudaError_t status=layout(count*route_bound,world*shards,&workspace,moves!=0,true);
 if(status!=cudaSuccess)return int(status);
 if(count&&(!scratch||uintptr_t(scratch)%kAlignment||scratch_bytes<workspace.total))return int(cudaErrorInvalidValue);
 const auto stream=static_cast<cudaStream_t>(opaque_stream);
 if(state_bytes==1){
  ActionT<uint8_t> action{0,elements,elements,1,generators,count,stride,static_cast<const uint8_t*>(parents),permutations,nullptr,nullptr};
  if(elements<=packed_route_max_elements)return launch_loop_free<uint8_t,true,Compact>(action,moves,edge_to_generator,seed,bits,world,source,shards,capacity,map,cuts,queues,counts,error,states,scratch,workspace,stream);
  return launch_loop_free<uint8_t,false,Compact>(action,moves,edge_to_generator,seed,bits,world,source,shards,capacity,map,cuts,queues,counts,error,states,scratch,workspace,stream);
 }
 ActionT<int64_t> action{0,elements,elements,1,generators,count,stride,static_cast<const int64_t*>(parents),permutations,nullptr,nullptr};
 return launch_loop_free<int64_t,false,Compact,FilterWide>(action,moves,edge_to_generator,seed,bits,world,source,shards,capacity,map,cuts,queues,counts,error,states,scratch,workspace,stream);
}

extern "C" int mgbfs_segmented_loop_free_route_v1(uint32_t state_bytes,uint32_t elements,uint32_t generators,
 const void* parents,uint32_t count,uint64_t stride,const uint32_t* permutations,
 const uint32_t* edge_to_generator,uint32_t moves,uint64_t seed,uint32_t bits,uint32_t world,
 uint32_t source,uint32_t shards,uint32_t capacity,const uint32_t* map,const uint64_t* cuts,
 GenericRouteRecord* queues,uint32_t* counts,uint32_t* error,void* states,
 void* scratch,size_t scratch_bytes,void* opaque_stream){
 return loop_free_route<false>(state_bytes,elements,generators,parents,count,stride,permutations,
  edge_to_generator,moves,seed,bits,world,source,shards,capacity,map,cuts,queues,counts,error,states,
  scratch,scratch_bytes,opaque_stream);
}

// The compact caller bounds the full tile by its producer rows before dispatch.
// Invalid/unused ranks sort last; the live spans remain contiguous from row zero.
extern "C" int mgbfs_segmented_compact_loop_free_route_v1(uint32_t state_bytes,uint32_t elements,uint32_t generators,
 const void* parents,uint32_t count,uint64_t stride,const uint32_t* permutations,
 const uint32_t* edge_to_generator,uint32_t moves,uint64_t seed,uint32_t bits,uint32_t world,
 uint32_t source,uint32_t shards,uint32_t capacity,const uint32_t* map,const uint64_t* cuts,
 GenericRouteRecord* queues,uint32_t* counts,uint32_t* error,void* states,
 void* scratch,size_t scratch_bytes,void* opaque_stream){
 return loop_free_route<true>(state_bytes,elements,generators,parents,count,stride,permutations,
  edge_to_generator,moves,seed,bits,world,source,shards,capacity,map,cuts,queues,counts,error,states,
  scratch,scratch_bytes,opaque_stream);
}

// Same bounded workspace and outputs as the unfiltered compact boundary route.
// The caller supplies two zero-initialized status words, the second counts deletions.
extern "C" int mgbfs_segmented_compact_boundary_wide_filter_v1(uint32_t state_bytes,uint32_t elements,uint32_t generators,
 const void* parents,uint32_t count,uint64_t stride,const uint32_t* permutations,
 const uint32_t* edge_to_generator,uint32_t moves,uint64_t seed,uint32_t bits,uint32_t world,
 uint32_t source,uint32_t shards,uint32_t capacity,const uint32_t* map,const uint64_t* cuts,
 GenericRouteRecord* queues,uint32_t* counts,uint32_t* status,void* states,
 void* scratch,size_t scratch_bytes,void* opaque_stream){
 return loop_free_route<true,true>(state_bytes,elements,generators,parents,count,stride,permutations,
  edge_to_generator,moves,seed,bits,world,source,shards,capacity,map,cuts,queues,counts,status,states,
  scratch,scratch_bytes,opaque_stream);
}
template<bool Immutable,bool Compact=false,bool FilterWide=false>
static int mgbfs_segmented_batch_route_impl(uint32_t bitmap,uint32_t word_shard,BitmapDeviceDomain domain,
 uint32_t state_bytes,uint32_t kind,uint32_t elements,uint32_t n,uint32_t m,uint32_t generators,
 const void* parents,uint32_t count,uint64_t stride,const uint32_t* permutations,const int64_t* matrices,
 const uint32_t* moduli,uint64_t seed,uint32_t bits,uint32_t world,uint32_t source,uint32_t shards,
 uint32_t capacity,uint64_t begin,const uint32_t* map,const uint64_t* cuts,GenericRouteRecord* queues,
 uint32_t* counts,uint32_t* error,void* states,void* scratch,size_t scratch_bytes,void* opaque_stream,uint32_t layout_page,uint64_t layout_boundary,const uint64_t* xor_masks=nullptr){
 if constexpr(Immutable){
  if(bitmap&&((!layout_page&&layout_boundary)||(layout_page&&((layout_page&(layout_page-1))||layout_page>(1u<<20)||!world||layout_boundary!=domain.total-domain.total%(uint64_t(layout_page)*world)))))return int(cudaErrorInvalidValue);
 }
 if((xor_masks&&(!bitmap||domain.total>(uint64_t{1}<<32)))||bitmap>1||word_shard>1||(word_shard&&!bitmap)||(state_bytes!=1&&state_bytes!=8)||
  kind>1||(state_bytes==1&&kind!=0)||!elements||!n||!m||!generators||count>stride||
  uint64_t(count)*generators>=0x7fffffffULL||bits>64||!world||world>128||source>=world||
  !shards||shards>4096||!capacity||begin>UINT64_MAX-count||!parents||!queues||!counts||!error||
  ((state_bytes!=1||elements>packed_route_max_elements)&&!states)||
  (kind==0&&(!permutations||elements!=n||m!=1))||
  (kind==1&&(!matrices||!moduli||uint64_t(n)*m!=elements))||
  (bitmap&&((kind!=0&&!(kind==1&&bitmap_affine_domain(domain)))||domain.elements!=elements||!domain.symbols||!domain.counts||!domain.total))||
  uint64_t(world)*shards>SIZE_MAX/sizeof(GenericRouteRecord)/capacity)return int(cudaErrorInvalidValue);
 uint32_t children=count*generators;BatchWorkspace w{};cudaError_t rc=layout(children,world*shards,&w,false,FilterWide);
 if(rc!=cudaSuccess)return int(rc);
 if(children&&(!scratch||uintptr_t(scratch)%kAlignment||scratch_bytes<w.total))return int(cudaErrorInvalidValue);
 cudaStream_t st=static_cast<cudaStream_t>(opaque_stream);
 if(state_bytes==1){
  ActionT<uint8_t> a{kind,elements,n,m,generators,count,stride,static_cast<const uint8_t*>(parents),permutations,matrices,moduli};
  if(bitmap){
   if(elements<=packed_route_max_elements)return launch<uint8_t,true,true,Immutable,Compact>(a,domain,word_shard,seed,bits,world,source,shards,capacity,begin,map,cuts,queues,counts,error,states,scratch,w,st,layout_page,layout_boundary,xor_masks);
   return launch<uint8_t,true,false,Immutable,Compact>(a,domain,word_shard,seed,bits,world,source,shards,capacity,begin,map,cuts,queues,counts,error,states,scratch,w,st,layout_page,layout_boundary,xor_masks);
  }
  if(elements<=packed_route_max_elements)return launch<uint8_t,false,true,Immutable,Compact>(a,domain,word_shard,seed,bits,world,source,shards,capacity,begin,map,cuts,queues,counts,error,states,scratch,w,st,layout_page,layout_boundary,xor_masks);
  return launch<uint8_t,false,false,Immutable,Compact>(a,domain,word_shard,seed,bits,world,source,shards,capacity,begin,map,cuts,queues,counts,error,states,scratch,w,st,layout_page,layout_boundary,xor_masks);
 }
 ActionT<int64_t> a{kind,elements,n,m,generators,count,stride,static_cast<const int64_t*>(parents),permutations,matrices,moduli};
 if(bitmap)return launch<int64_t,true,false,Immutable,Compact>(a,domain,word_shard,seed,bits,world,source,shards,capacity,begin,map,cuts,queues,counts,error,states,scratch,w,st,layout_page,layout_boundary,xor_masks);
 return launch<int64_t,false,false,Immutable,Compact,false,false,false,FilterWide>(a,domain,word_shard,seed,bits,world,source,shards,capacity,begin,map,cuts,queues,counts,error,states,scratch,w,st,layout_page,layout_boundary,xor_masks);
}
extern "C" int mgbfs_segmented_batch_route(uint32_t bitmap,uint32_t word_shard,BitmapDeviceDomain domain,
 uint32_t state_bytes,uint32_t kind,uint32_t elements,uint32_t n,uint32_t m,uint32_t generators,
 const void* parents,uint32_t count,uint64_t stride,const uint32_t* permutations,const int64_t* matrices,
 const uint32_t* moduli,uint64_t seed,uint32_t bits,uint32_t world,uint32_t source,uint32_t shards,
 uint32_t capacity,uint64_t begin,const uint32_t* map,const uint64_t* cuts,GenericRouteRecord* queues,
 uint32_t* counts,uint32_t* error,void* states,void* scratch,size_t scratch_bytes,void* opaque_stream){return mgbfs_segmented_batch_route_impl<false>(bitmap,word_shard,domain,state_bytes,kind,elements,n,m,generators,parents,count,stride,permutations,matrices,moduli,seed,bits,world,source,shards,capacity,begin,map,cuts,queues,counts,error,states,scratch,scratch_bytes,opaque_stream,0,0);}
extern "C" int mgbfs_segmented_batch_route_v2(uint32_t bitmap,uint32_t word_shard,BitmapDeviceDomain domain,
 uint32_t state_bytes,uint32_t kind,uint32_t elements,uint32_t n,uint32_t m,uint32_t generators,
 const void* parents,uint32_t count,uint64_t stride,const uint32_t* permutations,const int64_t* matrices,
 const uint32_t* moduli,uint64_t seed,uint32_t bits,uint32_t world,uint32_t source,uint32_t shards,
 uint32_t capacity,uint64_t begin,const uint32_t* map,const uint64_t* cuts,GenericRouteRecord* queues,
 uint32_t* counts,uint32_t* error,void* states,void* scratch,size_t scratch_bytes,void* opaque_stream,uint32_t layout_page,uint64_t layout_boundary){return mgbfs_segmented_batch_route_impl<true>(bitmap,word_shard,domain,state_bytes,kind,elements,n,m,generators,parents,count,stride,permutations,matrices,moduli,seed,bits,world,source,shards,capacity,begin,map,cuts,queues,counts,error,states,scratch,scratch_bytes,opaque_stream,layout_page,layout_boundary);}

// Compact rows follow the sorted queue keys. A bucket's state planes use its
// actual row count as the stride and the prefix sum of the bucket counts as
// its starting row. Neither output allocation needs world*shards*capacity.
extern "C" int mgbfs_segmented_compact_route_v1(uint32_t bitmap,uint32_t word_shard,BitmapDeviceDomain domain,
 uint32_t state_bytes,uint32_t kind,uint32_t elements,uint32_t n,uint32_t m,uint32_t generators,
 const void* parents,uint32_t count,uint64_t stride,const uint32_t* permutations,const int64_t* matrices,
 const uint32_t* moduli,uint64_t seed,uint32_t bits,uint32_t world,uint32_t source,uint32_t shards,
 uint32_t capacity,uint64_t begin,const uint32_t* map,const uint64_t* cuts,GenericRouteRecord* queues,
 uint32_t* counts,uint32_t* error,void* states,void* scratch,size_t scratch_bytes,void* opaque_stream,
 uint32_t layout_page,uint64_t layout_boundary,uint32_t max_output_rows){
 if(uint64_t(count)*generators>max_output_rows)return int(cudaErrorInvalidValue);
 return mgbfs_segmented_batch_route_impl<true,true>(bitmap,word_shard,domain,state_bytes,kind,elements,n,m,generators,
  parents,count,stride,permutations,matrices,moduli,seed,bits,world,source,shards,capacity,begin,map,cuts,queues,
  counts,error,states,scratch,scratch_bytes,opaque_stream,layout_page,layout_boundary);
}

// Same shape as the ordinary compact route, with two zero-initialized status
// words supplied by the caller. status[1] returns omitted remote rows.
extern "C" int mgbfs_segmented_compact_wide_sender_filter_v1(
 uint32_t bitmap, uint32_t word_shard, BitmapDeviceDomain domain, uint32_t state_bytes, uint32_t kind,
 uint32_t elements, uint32_t n, uint32_t m, uint32_t generators, const void* parents, uint32_t count,
 uint64_t stride, const uint32_t* permutations, const int64_t* matrices, const uint32_t* moduli,
 uint64_t seed, uint32_t bits, uint32_t world, uint32_t source, uint32_t shards, uint32_t capacity,
 uint64_t begin, const uint32_t* map, const uint64_t* cuts, GenericRouteRecord* queues, uint32_t* counts,
 uint32_t* status, void* states, void* scratch, size_t scratch_bytes, void* stream,
 uint32_t layout_page, uint64_t layout_boundary, uint32_t max_output_rows) {
 if (bitmap || word_shard || state_bytes != sizeof(int64_t) || kind || world < 2 ||
     layout_page || layout_boundary || uint64_t(count) * generators > max_output_rows)
  return int(cudaErrorInvalidValue);
 return mgbfs_segmented_batch_route_impl<true, true, true>(bitmap, word_shard, domain, state_bytes,
  kind, elements, n, m, generators, parents, count, stride, permutations, matrices, moduli, seed,
  bits, world, source, shards, capacity, begin, map, cuts, queues, counts, status, states, scratch,
  scratch_bytes, stream, layout_page, layout_boundary);
}

extern "C" int mgbfs_segmented_compact_wide_sender_filter_scratch_v1(
 uint32_t children, uint32_t buckets, size_t* bytes) {
 if (!bytes) return int(cudaErrorInvalidValue);
 BatchWorkspace workspace{};
 const auto status = layout(children, buckets, &workspace, false, true);
 if (status == cudaSuccess) *bytes = workspace.total;
 return int(status);
}

extern "C" int mgbfs_segmented_compact_route_xor_v1(uint32_t bitmap,uint32_t word_shard,BitmapDeviceDomain domain,
 uint32_t state_bytes,uint32_t kind,uint32_t elements,uint32_t n,uint32_t m,uint32_t generators,
 const void* parents,uint32_t count,uint64_t stride,const uint32_t* permutations,const int64_t* matrices,
 const uint32_t* moduli,uint64_t seed,uint32_t bits,uint32_t world,uint32_t source,uint32_t shards,
 uint32_t capacity,uint64_t begin,const uint32_t* map,const uint64_t* cuts,GenericRouteRecord* queues,
 uint32_t* counts,uint32_t* error,void* states,void* scratch,size_t scratch_bytes,void* opaque_stream,
 uint32_t layout_page,uint64_t layout_boundary,uint32_t max_output_rows,const uint64_t* xor_masks){
 if(!xor_masks||uint64_t(count)*generators>max_output_rows)return int(cudaErrorInvalidValue);
 return mgbfs_segmented_batch_route_impl<true,true>(bitmap,word_shard,domain,state_bytes,kind,elements,n,m,generators,
  parents,count,stride,permutations,matrices,moduli,seed,bits,world,source,shards,capacity,begin,map,cuts,queues,
  counts,error,states,scratch,scratch_bytes,opaque_stream,layout_page,layout_boundary,xor_masks);
}

// The Pack4 producer in this translation unit accepts exact rank-interval tags.
extern "C" int mgbfs_pack4_compact_rank_interval_abi_v1() { return 1; }
extern "C" int mgbfs_pack4_compact_multiset_rank_interval_abi_v1() { return 1; }

extern "C" int mgbfs_pack4_compact_route_v1(MgbfsPack4RouteArgs a,void* scratch,size_t scratch_bytes,
 uint32_t max_output_rows,void* stream){
 const uint64_t children=uint64_t(a.count)*a.generators;
 const uint64_t page_span=uint64_t(a.owner_page)*a.world;
 const bool relative_order = a.owner_page == mgbfs_bitmap_relative_order;
 const bool interval = mgbfs_bitmap_has_rank_interval(a.owner_page);
 if(!mgbfs_pack4_valid(a.dictionary)||a.domain.elements!=a.dictionary.elements||!a.domain.symbols||!a.domain.counts||
  !a.domain.total||!a.parents||!a.permutations||!a.generators||children>=0x7fffffffULL||children>max_output_rows||
  !a.world||a.world>128||a.source>=a.world||!a.shards||a.shards>4096||!a.capacity||
  (a.state_bytes!=1&&a.state_bytes!=8)||!a.records||!a.counts||!a.error||((a.state_bytes==8||a.dictionary.elements>packed_route_max_elements)&&!a.payload))return int(cudaErrorInvalidValue);
 if(relative_order){
  if(a.world!=2||a.owner_boundary||a.dictionary.elements<2||a.dictionary.elements>mgbfs_pack4_elements||
     a.dictionary.distinct!=a.dictionary.elements||a.domain.distinct!=a.dictionary.distinct||
     a.domain.total!=mgbfs_bitmap_order_domain(a.dictionary.elements))return int(cudaErrorInvalidValue);
  for(uint32_t symbol=0;symbol<a.dictionary.distinct;++symbol)
   if(a.dictionary.symbols[symbol]!=symbol)return int(cudaErrorInvalidValue);
 }else if(interval){
  if(a.owner_boundary||a.dictionary.elements<2||a.dictionary.elements>mgbfs_pack4_elements||a.state_bytes!=1||
     (a.owner_page&mgbfs_bitmap_suffix_mask)>a.dictionary.elements||
     a.domain.distinct!=a.dictionary.distinct||
     a.domain.total>mgbfs_bitmap_order_domain(a.dictionary.elements))return int(cudaErrorInvalidValue);
  if(a.domain.distinct==a.domain.elements&&
     a.domain.total!=mgbfs_bitmap_order_domain(a.domain.elements))return int(cudaErrorInvalidValue);
 }else if((!a.owner_page&&a.owner_boundary)||(a.owner_page&&((a.owner_page&(a.owner_page-1))||a.owner_page>(1u<<20)||
  !page_span||a.owner_boundary!=a.domain.total-a.domain.total%page_span)))return int(cudaErrorInvalidValue);
 if(a.state_bytes==1)for(uint32_t i=0;i<a.dictionary.distinct;i++)
  if(a.dictionary.symbols[i]<0||a.dictionary.symbols[i]>255)return int(cudaErrorInvalidValue);
 BatchWorkspace w{};
 const auto status=layout(uint32_t(children),a.world*a.shards,&w);
 if(status!=cudaSuccess)return int(status);
 if(children&&(!scratch||uintptr_t(scratch)%kAlignment||scratch_bytes<w.total))return int(cudaErrorInvalidValue);
 BitmapPack4Action action{a.dictionary.elements,a.generators,a.count,a.parents,a.permutations,a.dictionary};
#ifdef MGBFS_PACK4_FAULT_DIAGNOSTICS
 action.rank_id=a.source;
#endif
 const auto st=static_cast<cudaStream_t>(stream);
 if(interval){
  return launch<uint8_t,true,true,true,true,true>(action,a.domain,0,0,64,a.world,a.source,a.shards,
      a.capacity,0,a.map,nullptr,a.records,a.counts,a.error,a.payload,scratch,w,st,a.owner_page,a.owner_boundary);
 }
 if(a.state_bytes==1&&a.dictionary.elements>packed_route_max_elements)return launch<uint8_t,true,false,true,true>(action,a.domain,0,0,64,a.world,a.source,a.shards,
  a.capacity,0,a.map,nullptr,a.records,a.counts,a.error,a.payload,scratch,w,st,a.owner_page,a.owner_boundary);
 if(a.state_bytes==1)return launch<uint8_t,true,true,true,true>(action,a.domain,0,0,64,a.world,a.source,a.shards,
  a.capacity,0,a.map,nullptr,a.records,a.counts,a.error,a.payload,scratch,w,st,a.owner_page,a.owner_boundary);
 return launch<int64_t,true,false,true,true>(action,a.domain,0,0,64,a.world,a.source,a.shards,
  a.capacity,0,a.map,nullptr,a.records,a.counts,a.error,a.payload,scratch,w,st,a.owner_page,a.owner_boundary);
}


// Translate compact ordinals to the original source*q+row references.  The
// offsets belong to one shard and are stable until all of its tiles drain.
// Returning an invalid physical reference on bad metadata makes the existing
// incoming-action validation report a fatal error rather than reading memory.
namespace {
__global__ void dense_origins(const uint32_t* offsets,uint32_t world,uint32_t q,
 uint32_t begin,uint32_t n,uint32_t* out){
 for(uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
  uint32_t ordinal=begin+i;
  uint32_t low=0,high=world+1;
  while(low<high){uint32_t mid=low+(high-low)/2;
   if(offsets[mid]<=ordinal)low=mid+1;else high=mid;
  }
  if(!low||low>world||ordinal>=offsets[world]){out[i]=UINT32_MAX;continue;}
  uint32_t source=low-1,row=ordinal-offsets[source];
  out[i]=row<q?source*q+row:UINT32_MAX;
 }
}
}
extern "C" int mgbfs_segmented_dense_origins(const uint32_t* offsets,uint32_t world,uint32_t q,
 uint32_t begin,uint32_t selected,uint32_t* out,void* opaque_stream){
 if(!offsets||!out||!world||world>128||!q||uint64_t(world)*q>=0x80000000ULL||
    uint64_t(begin)+selected>uint64_t(world)*q)return int(cudaErrorInvalidValue);
 if(!selected)return int(cudaSuccess);
 uint32_t blocks=(selected+255)/256;if(blocks>65535)blocks=65535;
 dense_origins<<<blocks,256,0,static_cast<cudaStream_t>(opaque_stream)>>>(offsets,world,q,begin,selected,out);
 return int(cudaGetLastError());
}

#include "product_partition.cuh"

namespace {

// Borrow the unused radix output before sorting. The cache keeps the first
// exact ID in each slot until the tile ends. Unequal IDs sharing a slot pass
// through, so collisions only reduce the hit rate.
constexpr uint32_t kDensePrefilterSlots = 1u << 16;
struct DenseRoutePrefilter {
    uint32_t source = 0;
    uint32_t* removed = nullptr;
    bool premarked = false;
    uint32_t* removed_by_peer = nullptr;
};

template<bool PeerCounts>
__global__ void prefilter_dense_remote_ranks(
    uint32_t rows, uint32_t shards, uint32_t buckets, uint32_t source,
    uint32_t cache_mask, unsigned long long* cache, uint32_t* keys,
    const uint64_t* identities, uint32_t* removed, uint32_t* removed_by_peer,
    const uint32_t* error) {
    if (*error) return;
    if constexpr (PeerCounts) {
        // Every lane of a launched complete warp has the same base and
        // grid-stride iteration count. Even tail lanes participate in the
        // ballot; the named duplicate lanes alone enter match_any_sync.
        const uint32_t lane = threadIdx.x % warpSize;
        for (uint64_t base = uint64_t(blockIdx.x)*blockDim.x + threadIdx.x-lane;
             base < rows; base += uint64_t(blockDim.x)*gridDim.x) {
            const uint64_t row = base+lane;
            bool duplicate = false;
            uint32_t peer = 0;
            if (row < rows && keys[row] < buckets) {
                peer = keys[row]/shards;
                const uint64_t id = identities[row];
                if (peer != source && id != UINT64_MAX) {
                    const auto previous = atomicCAS(cache+(mix64(id)&cache_mask),
                        ~0ull,static_cast<unsigned long long>(id));
                    duplicate = previous == id;
                    if (duplicate) keys[row] = buckets;
                }
            }
#if __CUDA_ARCH__ >= 700
            const unsigned active = __ballot_sync(0xffffffffu,duplicate);
            if (duplicate) {
                const unsigned peers = __match_any_sync(active,peer);
                if (int(lane) == __ffs(peers)-1)
                    atomicAdd(removed_by_peer+peer,__popc(peers));
            }
#else
            if (duplicate) atomicAdd(removed_by_peer+peer,1u);
#endif
        }
    } else {
        // Legacy deployment has no peer attribution or extra metadata.
        uint32_t skipped = 0;
        for (uint64_t row = uint64_t(blockIdx.x)*blockDim.x + threadIdx.x; row < rows;
             row += uint64_t(blockDim.x)*gridDim.x) {
            if (keys[row]/shards == source) continue;
            const uint64_t id = identities[row];
            if (id == UINT64_MAX) continue;
            const auto previous = atomicCAS(cache+(mix64(id)&cache_mask),~0ull,
                static_cast<unsigned long long>(id));
            if (previous == id) {
                keys[row] = buckets;
                ++skipped;
            }
        }
        for (uint32_t stride = warpSize/2; stride; stride >>= 1)
            skipped += __shfl_down_sync(0xffffffffu,skipped,stride);
        if (threadIdx.x % warpSize == 0 && skipped) atomicAdd(removed,skipped);
    }
}

template<bool Filtered>
__global__ void scatter_dense_rank_records(
    const uint32_t* keys, const uint32_t* ordered, const uint64_t* identities,
    uint32_t rows, uint32_t buckets, GenericRouteRecord* records, const uint32_t* error) {
    if (*error) return;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        if constexpr (Filtered) {
            if (keys[row] >= buckets) continue;
        }
        records[row] = {identities[ordered[row]], 0, 0, 0, 0, 0};
    }
}

// The producer clears this table once per layer. Empty slots are claimed
// atomically, and keys already in the table are never replaced. Running out
// of probes emits the candidate for the authoritative owner check.
__device__ bool csr_remote_seen(unsigned long long* cache, uint32_t mask, uint64_t rank) {
    constexpr uint32_t probes = 4;
    const uint32_t slot = uint32_t(mix64(rank));
    for (uint32_t probe = 0; probe < probes; ++probe) {
        const auto previous = atomicCAS(cache + ((slot + probe) & mask), ~0ull,
                                        static_cast<unsigned long long>(rank));
        if (previous == rank) return true;
        if (previous == ~0ull) return false;
    }
    return false;
}

__device__ __forceinline__ uint64_t route_destination(const uint64_t* ids, uint32_t row) {
    return ids[row];
}

__device__ __forceinline__ uint64_t route_destination(CsrGatherView view, uint32_t row) {
    const uint64_t edge = view.edge_begin + row;
    if (edge >= view.prefix[view.parent_rows]) return UINT64_MAX;
    return mgbfs_csr::scalar_destination(view.parents, view.parent_rows, view.offsets,
                                        view.destinations, view.prefix, edge);
}

template<bool Filtered, class Input>
__device__ __forceinline__ void dense_prepare_rank_routes(
    DenseAdjacentRankArgs args, Input input, const uint64_t* owner_ends, uint32_t* keys,
    uint32_t* origins, uint64_t* identities, unsigned long long* cache, uint32_t cache_mask) {
    const uint64_t begin = args.owner ? owner_ends[args.owner - 1] : 0;
    const uint64_t end = owner_ends[args.owner];
    const bool valid_owner = end > begin && end <= args.domain &&
        end - begin == args.owner_rows && owner_ends[args.world - 1] == args.domain;
    for (uint64_t cursor = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; cursor < args.parents;
         cursor += uint64_t(blockDim.x) * gridDim.x) {
        const uint32_t row = uint32_t(cursor);
        const uint64_t rank = route_destination(input, row);
        uint32_t owner = args.world;
        if (valid_owner && rank < args.domain) {
            owner = rank >= begin && rank < end ? args.owner
                : mgbfs_weighted_bitmap_owner(rank, owner_ends, args.world);
        }
        const bool valid = owner < args.world;
        if (!valid) atomicOr(args.error, 8u);
        if constexpr (Filtered) {
            if (valid && owner != args.owner && csr_remote_seen(cache, cache_mask, rank))
                owner = args.world;  // Removed destinations sort last.
        }
        keys[row] = valid ? owner : 0;
        origins[row] = row;
        identities[row] = valid ? rank : UINT64_MAX;
    }
}

template<bool Filtered>
__global__ void dense_prepare_preexpanded_ranks(
    DenseAdjacentRankArgs args, const uint64_t* owner_ends, uint32_t* keys,
    uint32_t* origins, uint64_t* identities, unsigned long long* cache, uint32_t cache_mask) {
    dense_prepare_rank_routes<Filtered>(
        args, args.parent_locals, owner_ends, keys, origins, identities, cache, cache_mask);
}

__global__ void csr_prepare_rank_routes(
    DenseAdjacentRankArgs args, CsrGatherView view, const uint64_t* owner_ends,
    uint32_t* keys, uint32_t* origins, uint64_t* identities) {
    dense_prepare_rank_routes<false>(args, view, owner_ends, keys, origins, identities, nullptr, 0);
}

// At most one record per input edge, regardless of destination skew. This
// scratch is needed only when the source can have more than one remote peer.
struct CsrRemoteRow {
    uint64_t id;
    uint32_t owner, position;
};
static_assert(sizeof(CsrRemoteRow) == 16 && alignof(CsrRemoteRow) == 8);
enum class CsrSplit { Radix, SinglePeer, MultiplePeers };

template<CsrSplit Split, bool DegreeBound = false>
__global__ void csr_prepare_split_rank_routes(
    DenseAdjacentRankArgs args, CsrGatherView view, const uint64_t* owner_ends,
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t* accepted,
    uint32_t* keys, uint32_t* origins, uint64_t* identities, CsrRemoteRow* remote) {
    const uint64_t begin = args.owner ? owner_ends[args.owner - 1] : 0;
    const uint64_t end = owner_ends[args.owner];
    const uint64_t total = view.prefix[view.parent_rows];
    // v2 binds this entire parent slab to the GPU prefix certificate.
    // No sub-window may use the whole slab's proof for an unrelated view.
    if constexpr (DegreeBound) {
        if (total != args.parents || view.prefix[view.parent_rows + 1] != view.reserved) {
            if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(args.error, 8u);
            return;
        }
    }
    // Fail before authoritative claims if the whole source window is invalid.
    if (end <= begin || end > args.domain || end - begin != args.owner_rows ||
        owner_ends[args.world - 1] != args.domain || view.edge_begin > total ||
        uint64_t(args.parents) > total - view.edge_begin) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(args.error, 8u);
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    for (uint64_t aligned = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x - lane;
         aligned < args.parents; aligned += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t id = mgbfs_csr::warp_destination(view, aligned, args.parents);
        const uint64_t row = aligned + lane;
        uint32_t owner = args.world;
        if (row < args.parents) {
            if (id >= args.domain) {
                atomicOr(args.error, 8u);
            } else if (id >= begin && id < end) {
                // This is the same authoritative claim as the RX owner. Only
                // source-local endpoints can take this path; remote IDs remain
                // unclaimed until the destination consumes the packet.
                mgbfs_csr_claim_word(visited, frontier, banks, id - begin, accepted);
            } else if constexpr (Split == CsrSplit::SinglePeer) {
                owner = args.owner ^ 1u;
            } else {
                owner = mgbfs_weighted_bitmap_owner(id, owner_ends, args.world);
                if (owner >= args.world || owner == args.owner) {
                    atomicOr(args.error, 8u);
                    owner = args.world;
                }
            }
            if constexpr (Split == CsrSplit::Radix) {
                keys[row] = owner;
                origins[row] = uint32_t(row);
                identities[row] = id;
            }
        }
        if constexpr (Split != CsrSplit::Radix) {
            // All lanes, including the tail, ballot once. Only one atomic
            // reservation per nonempty warp. A remote ID is never claimed
            // here, and duplicate remote occurrences are all preserved.
            const unsigned mask = __ballot_sync(0xffffffffu, owner < args.world);
            if (owner < args.world) {
                // On multi-peer waves counts[self] temporarily holds the
                // list length. The scatter clears it before metadata D2H.
                const uint32_t queue = Split == CsrSplit::SinglePeer ? owner : args.owner;
                const int leader = __ffs(int(mask)) - 1;
                uint32_t base = 0;
                if (int(lane) == leader) base = atomicAdd(args.counts + queue, uint32_t(__popc(mask)));
                base = __shfl_sync(mask, base, leader);
                const uint32_t position = base + __popc(mask & ((1u << lane) - 1u));
                if (position >= (DegreeBound ? view.reserved : args.parents)) {
                    atomicOr(args.error, 8u);
                } else if constexpr (Split == CsrSplit::SinglePeer) {
                    args.output[position] = GenericRouteRecord{id, 0, 0, 0, 0, 0};
                } else {
                    const uint32_t offset = mgbfs_warp_route_reserve(args.counts, owner);
                    remote[position] = {id, owner, offset};
                }
            }
        }
    }
}

// One CTA scans the bounded peer directory and visits only compact remote
// rows. The stream orders this after all source warps and before the normal
// counts/status readback. No host decisions or global barriers within a tile.
constexpr uint32_t kCsrPeerLimit = 128;
__global__ void csr_scatter_remote_only(DenseAdjacentRankArgs args, const CsrRemoteRow* remote) {
    using Scan = cub::BlockScan<uint32_t, kCsrPeerLimit>;
    __shared__ Scan::TempStorage temp;
    __shared__ uint32_t starts[kCsrPeerLimit], length;
    const uint32_t lane = threadIdx.x;
    const uint32_t count = lane < args.world ? args.counts[lane] : 0;
    if (lane == args.owner) {
        length = count;
        args.counts[lane] = 0;
    }
    uint32_t offset, total;
    Scan(temp).ExclusiveSum(lane == args.owner ? 0u : count, offset, total);
    starts[lane] = offset;
    __syncthreads();
    if (length != total || length > args.parents) {
        if (!lane) atomicOr(args.error, 8u);
        return;
    }
    for (uint32_t i = lane; i < length; i += kCsrPeerLimit) {
        const auto record = remote[i];
        if (record.owner >= args.world || record.owner == args.owner ||
            record.position >= args.counts[record.owner]) {
            atomicOr(args.error, 8u);
            continue;
        }
        args.output[starts[record.owner] + record.position] =
            GenericRouteRecord{record.id, 0, 0, 0, 0, 0};
    }
}

__global__ void dense_stage_local_preexpanded_ranks(
    DenseAdjacentRankArgs args, const uint64_t* owner_ends) {
    if (*owner_ends != args.domain) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(args.error, 8u);
        return;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) args.counts[0] = args.parents;
    for (uint64_t cursor = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; cursor < args.parents;
         cursor += uint64_t(blockDim.x) * gridDim.x) {
        const uint32_t row = uint32_t(cursor);
        const uint64_t id = args.parent_locals[row];
        if (id >= args.domain) {
            atomicOr(args.error, 8u);
            continue;
        }
        args.output[row] = GenericRouteRecord{id, 0, 0, 0, 0, 0};
    }
}

constexpr uint32_t kCsrPartitionThreads = 256;
constexpr uint32_t kCsrPartitionTileRows = 4096;
// Single-peer output is one atomic reservation per warp into a single
// bounded destination. It does not use the binary partition scan scratch.
constexpr uint32_t kCsrSinglePeerWindow = 32768;
constexpr uint32_t kCsrPartitionScanThreads = 32;
static_assert(kCsrPartitionTileRows <= kCsrPartitionThreads * kCsrPartitionScanThreads);
constexpr uint8_t kCsrDiscard = 2;

__device__ bool csr_binary_owner_cut_valid(DenseAdjacentRankArgs args, const uint64_t* owner_ends) {
    const uint64_t cut = owner_ends[0];
    return cut && cut < args.domain && owner_ends[1] == args.domain &&
        (args.owner == 0 ? cut : args.domain - cut) == args.owner_rows;
}

__global__ void csr_binary_histogram(DenseAdjacentRankArgs args, const uint64_t* owner_ends,
                                    uint32_t* zero_offsets) {
    using Reduce = cub::BlockReduce<uint32_t, kCsrPartitionThreads>;
    __shared__ Reduce::TempStorage temporary;
    const uint64_t cut = owner_ends[0];
    if (!csr_binary_owner_cut_valid(args, owner_ends)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(args.error, 8u);
        return;
    }
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t goes_to_zero = 0;
    if (row < args.parents) {
        const uint64_t id = args.parent_locals[row];
        if (id >= args.domain) atomicOr(args.error, 8u);
        goes_to_zero = uint32_t(id < cut);
    }
    const uint32_t total = Reduce(temporary).Sum(goes_to_zero);
    if (threadIdx.x == 0) zero_offsets[blockIdx.x] = total;
}

__global__ void csr_binary_scan(DenseAdjacentRankArgs args, uint32_t blocks, uint32_t* zero_offsets) {
    using Scan = cub::BlockScan<uint32_t, kCsrPartitionScanThreads>;
    __shared__ Scan::TempStorage temporary;
    if (*args.error) {
        if (threadIdx.x == 0) args.counts[0] = args.counts[1] = 0;
        return;
    }
    const uint32_t block = threadIdx.x;
    const uint32_t count = block < blocks ? zero_offsets[block] : 0;
    uint32_t before, total;
    Scan(temporary).ExclusiveSum(count, before, total);
    if (block < blocks) zero_offsets[block] = before;
    if (block == 0) {
        args.counts[0] = total;
        args.counts[1] = args.parents - total;
    }
}

__global__ void csr_binary_scatter(DenseAdjacentRankArgs args, const uint64_t* owner_ends,
                                  const uint32_t* zero_offsets) {
    using Scan = cub::BlockScan<uint32_t, kCsrPartitionThreads>;
    __shared__ Scan::TempStorage temporary;
    if (*args.error) return;
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = row < args.parents;
    const uint64_t id = active ? args.parent_locals[row] : 0;
    const bool goes_to_zero = active && id < owner_ends[0];
    uint32_t zero_in_block;
    Scan(temporary).ExclusiveSum(uint32_t(goes_to_zero), zero_in_block);
    if (active) {
        const uint32_t zeros_before = zero_offsets[blockIdx.x] + zero_in_block;
        // The complement of the zero prefix is the stable offset in bucket one.
        const uint32_t index = goes_to_zero ? zeros_before : args.counts[0] + (row - zeros_before);
        args.output[index] = GenericRouteRecord{id, 0, 0, 0, 0, 0};
    }
}

// Store both counts in one scalar scan. The tile cannot fill either half.
__device__ uint64_t csr_live_bin_count(uint8_t bucket) {
    return bucket == 0 ? uint64_t(1) : (bucket == 1 ? uint64_t(1) << 32 : 0);
}

__global__ void csr_filtered_bin_histogram(DenseAdjacentRankArgs args, const uint64_t* owner_ends,
                                         unsigned long long* cache, uint32_t cache_mask,
                                         uint8_t* classes, uint64_t* offsets) {
    using Reduce = cub::BlockReduce<uint64_t, kCsrPartitionThreads>;
    __shared__ Reduce::TempStorage temporary;
    if (!csr_binary_owner_cut_valid(args, owner_ends)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(args.error, 8u);
        return;
    }
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    uint8_t bucket = kCsrDiscard;
    if (row < args.parents) {
        const uint64_t rank = args.parent_locals[row];
        if (rank >= args.domain) {
            atomicOr(args.error, 8u);
        } else {
            const uint8_t owner = uint8_t(rank >= owner_ends[0]);
            if (owner == args.owner || !csr_remote_seen(cache, cache_mask, rank)) bucket = owner;
        }
        // Persist the cache claim. A second probe would discard the first ID.
        classes[row] = bucket;
    }
    const uint64_t total = Reduce(temporary).Sum(csr_live_bin_count(bucket));
    if (threadIdx.x == 0) offsets[blockIdx.x] = total;
}

__global__ void csr_filtered_bin_scan(DenseAdjacentRankArgs args, uint32_t blocks, uint64_t* offsets) {
    using Scan = cub::BlockScan<uint64_t, kCsrPartitionScanThreads>;
    __shared__ Scan::TempStorage temporary;
    const uint32_t block = threadIdx.x;
    if (*args.error) {
        if (block == 0) args.counts[0] = args.counts[1] = 0;
        return;
    }
    uint64_t before, total;
    Scan(temporary).ExclusiveSum(block < blocks ? offsets[block] : 0, before, total);
    if (block < blocks) offsets[block] = before;
    if (block == 0) {
        args.counts[0] = uint32_t(total);
        args.counts[1] = uint32_t(total >> 32);
    }
}

__global__ void csr_filtered_bin_scatter(DenseAdjacentRankArgs args, const uint8_t* classes,
                                       const uint64_t* offsets) {
    using Scan = cub::BlockScan<uint64_t, kCsrPartitionThreads>;
    __shared__ Scan::TempStorage temporary;
    if (*args.error) return;
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint8_t bucket = row < args.parents ? classes[row] : kCsrDiscard;
    uint64_t previous;
    Scan(temporary).ExclusiveSum(csr_live_bin_count(bucket), previous);
    if (bucket == kCsrDiscard) return;
    previous += offsets[blockIdx.x];
    const uint32_t index = bucket == 0 ? uint32_t(previous) : args.counts[0] + uint32_t(previous >> 32);
    args.output[index] = GenericRouteRecord{args.parent_locals[row], 0, 0, 0, 0, 0};
}

// Whole warps are required by the ballot and prefix protocol. The two
// candidates expose opposite CTA granularities at maximum useful occupancy.
// Equal residency is a resource fact, not an assumption of equal throughput.
using mgbfs::launch::EndpointResources;
using mgbfs::launch::kernel_resources;

// Each call site owns its table for one concrete compiled function.
template<class Kernel>
cudaError_t route_shape(Kernel kernel, EndpointResources& table,
                        uint32_t work, EndpointLaunchV1& result,
                        bool wide = false, const EndpointScheduleV1* schedule = nullptr) {
    int device;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    status = kernel_resources(device, table, kernel);
    if (status != cudaSuccess) return status;
    result = {table.sm, table.warp, table.max_grid, table.max_threads,
              table.regs, table.shared_bytes, table.local_bytes};
    mgbfs::launch::resident_shapes(table, work, result, true, table.max_threads / table.warp);
    if (!result.compact) return cudaErrorInvalidConfiguration;
    result.threads = wide ? result.wide : result.compact;
    if (schedule) {
        const uint32_t requested = schedule->threads;
        if (requested) {
            if (requested > table.max_threads || requested % table.warp != 0 ||
                !table.active[requested / table.warp - 1])
                return cudaErrorInvalidConfiguration;
            result.threads = requested;
        }
        if (schedule->active) {
            const uint32_t count = table.max_threads / table.warp;
            if (schedule->capacity < count) return cudaErrorInvalidValue;
            std::copy_n(table.active.get(), count, schedule->active);
        }
    }
    result.blocks = std::min(1 + (work - 1) / result.threads, table.max_grid);
    return cudaSuccess;
}

// One cache per concrete launch expression, including each degree and
// multiset specialization. These grid-stride preparers have no block-wide
// scan contract. Their geometry comes from that kernel on this device.
template<class Kernel, class Launch>
cudaError_t launch_preparer(Kernel kernel, uint32_t parents, Launch launch) {
    static thread_local EndpointResources table;
    EndpointLaunchV1 shape{};
    auto status = route_shape(kernel, table, parents, shape);
    if (status != cudaSuccess) return status;
    launch(shape);
    return cudaGetLastError();
}

template<uint32_t Degree, bool Relative, bool Weighted = false>
cudaError_t launch_adjacent_prepare(DenseAdjacentRankArgs args, cudaStream_t stream,
                             uint32_t* keys, uint32_t* origins, uint64_t* identities,
                             const uint64_t* owner_ends = nullptr) {
    if (args.degree == Degree) {
        return launch_preparer(dense_prepare_adjacent_ranks<Degree, Relative, Weighted>, args.parents, [&](const EndpointLaunchV1& shape) {
            dense_prepare_adjacent_ranks<Degree, Relative, Weighted><<<shape.blocks, shape.threads, 0, stream>>>(
                args, keys, origins, identities, owner_ends);
        });
    } else if constexpr (Degree < 16) {
        return launch_adjacent_prepare<Degree + 1, Relative, Weighted>(
            args, stream, keys, origins, identities, owner_ends);
    }
    return cudaErrorInvalidValue;
}

}  // namespace

namespace {

// If all N labelled outputs survive, their array has two known endpoints.
// The first bucket can reserve forwards, the last backwards. With no
// interior buckets this fills the compact concatenation without a sort.
// With one bucket the original ordinal is already its output position.
// The radix of the graph does not enter this argument.
// Cached: one lane keeps the decoded parent live across all labels.
// Split: one output per lane. Label and parent come directly from the
// original ordinal. No cached digit or generator-loop state survives to
// the next output. Adjacent lanes may straddle a generator boundary.
template<bool Mixed, bool Interval, bool Weighted, bool Claim, bool Split>
__global__ void dense_endpoint_product_ranks(DenseProductRankArgs product, const uint64_t* ends,
                                             EndpointClaimV1 claim) {
    const auto args = product.base;
    const uint32_t rows = args.parents * product.generators;  // host checked < INT_MAX
    const uint32_t lane = threadIdx.x & 31u;
    const bool single = args.world * args.shards == 1;
    if (single && !threadIdx.x && !blockIdx.x) {
        args.counts[0] = rows;
        if (rows > args.queue_capacity) atomicOr(args.error, 1u);
    }
    uint64_t begin = args.owner;
    bool valid_owner = true;
    if constexpr (Weighted) {
        begin = args.owner ? ends[args.owner - 1] : 0;
        const uint64_t end = ends[args.owner];
        valid_owner = end > begin && end <= args.domain &&
            end - begin == args.owner_rows && ends[args.world - 1] == args.domain;
    } else if constexpr (Interval) {
        if (args.world > 1) begin = mgbfs_interval_owner_begin(args.owner, 2, args.domain);
    }
    const uint32_t jobs = Split ? rows : args.parents;
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u);
         base < jobs; base += uint64_t(blockDim.x) * gridDim.x) {
        const uint32_t index = uint32_t(base) + lane;
        const unsigned active = __ballot_sync(0xffffffffu, index < jobs);
        if (index >= jobs) continue;
        const uint32_t parent = Split ? index % args.parents : index;
        const uint64_t local = args.parent_locals[parent];
        const bool valid = valid_owner && local < args.owner_rows;
        const uint64_t rank = valid ? begin + local * (Interval || Weighted ? 1 : args.world) : 0;
        BitmapAffineParent source{};
        if constexpr (Mixed && !Split) source = bitmap_affine_parent(product.program, rank);
        for (uint32_t j = 0; j < (Split ? 1u : product.generators); ++j) {
            const uint32_t gen = Split ? index / args.parents : j;
            uint64_t id;
            if constexpr (!Mixed) id = rank ^ product.program[gen];
            else if constexpr (Split) id = bitmap_mixed_rank_move(product.program, gen, rank);
            else id = bitmap_mixed_rank_move(product.program, gen, rank, source);
            const bool in_domain = id < args.domain;
            uint32_t target;
            if constexpr (Weighted) {
                // Weighted routing sends the original global ID.
                target = in_domain ? mgbfs_weighted_bitmap_owner(id, ends, args.world) : args.world;
            } else {
                if constexpr (Interval) {
                    if (in_domain && args.world > 1) id = mgbfs_interval_owner_id(id, 2, args.domain);
                }
                // world divides a positive bucket count <= 2. Hence
                // id % world is the low bit or zero, even for odd domains.
                const uint32_t owner = uint32_t(id) & (args.world - 1);
                target = args.owner_map ? args.owner_map[owner] : owner;
            }
            if (!valid || !in_domain || target >= args.world) atomicOr(args.error, 8u);
            if constexpr (Claim) {
                // No queue can overflow: the host admitted all N rows. The
                // local branch consumes its logical span without storing it.
                // The other span is still contiguous at the opposite end.
                const bool local_destination = target == claim.rank;
                const unsigned here = __ballot_sync(active, local_destination);
                if (local_destination) {
                    if (!single && lane == unsigned(__ffs(int(here)) - 1))
                        atomicAdd(args.counts + claim.rank, __popc(here));
                    // For intervals id already contains the logical residue.
                    // Weighted queues carry the unpermuted global rank.
                    const uint64_t mine = Weighted ? id - begin : id / args.world;
                    if (!valid || !in_domain || mine >= args.owner_rows ||
                        (Weighted ? target != args.owner : id % args.world != args.owner)) {
                        atomicOr(args.error, 8u);
                    } else if (mgbfs_dense_try_mark(claim.visited, claim.frontier, claim.banks, mine)) {
                        // At most N < INT_MAX successes per tile, including all labels.
                        const unsigned won = __activemask();
                        if (lane == unsigned(__ffs(int(won)) - 1))
                            atomicAdd(claim.accepted, __popc(won));
                    }
                    continue;
                }
                // One shard and at most two endpoints leave just one peer.
                // Invalid inputs still report a status; no out-of-range access.
                if (single) continue;
                const unsigned other = active ^ here;
                const uint32_t leader = __ffs(int(other)) - 1;
                const uint32_t n = __popc(other);
                const uint32_t peer = 1 - claim.rank;
                uint32_t offset = 0;
                if (lane == leader) offset = atomicAdd(args.counts + peer, n);
                offset = __shfl_sync(other, offset, leader);
                const uint32_t start = peer ? rows - offset - n : offset;
                args.output[start + __popc(other & ((1u << lane) - 1))] = {id, 0, 0, 0, 0, 0};
                continue;
            }
            if (single) {
                args.output[gen * args.parents + parent] = {id, 0, 0, 0, 0, 0};
                continue;
            }
            // One owner with two shards uses the high bit of the same
            // low 32 hash bits as multiply-high shard selection. Two
            // owners with one shard use the mapped physical destination.
            if (args.shards > 1) target = uint32_t(mix64(id)) >> 31;
            // Each active lane always reserves one position, even on a
            // failed wave. Output stays bounded by N. The caller must
            // discard the wave on any queue overflow or invalid input.
            const unsigned right = __ballot_sync(active, target == 1);
            const unsigned group = target == 1 ? right : active ^ right;
            const uint32_t leader = __ffs(group) - 1;
            const uint32_t n = __popc(group);
            uint32_t offset = 0;
            if (lane == leader) {
                offset = atomicAdd(args.counts + (target == 1), n);
                if (offset + n > args.queue_capacity) atomicOr(args.error, 1u);
            }
            offset = __shfl_sync(active, offset, leader);
            const uint32_t start = target == 1 ? rows - offset - n : offset;
            const uint32_t pos = start + __popc(group & ((1u << lane) - 1));
            args.output[pos] = {id, 0, 0, 0, 0, 0};
        }
    }
}

// Keep the input ordinal g * P + p in the ordinary radix path. For
// counting scatter, a warp owns a contiguous run of parents. For every
// (bucket, generator, run) it is the only writer, so the preceding count
// plus the matching lower lanes is an exact, stable row number. All rows
// of a generator read the same immutable parents as the radix control.
template<bool MixedRadix, bool Interval, bool Weighted, bool Partition, bool Split>
__global__ void dense_prepare_product_ranks(DenseProductRankArgs product, uint32_t* keys,
                                           uint32_t* origins, uint64_t* identities,
                                           const uint64_t* owner_ends, uint32_t* histogram,
                                           uint32_t tiles, uint32_t groups) {
    const auto args = product.base;
    uint64_t owner_begin = args.owner;
    bool valid_owner = true;
    if constexpr (Weighted) {
        owner_begin = args.owner ? owner_ends[args.owner - 1] : 0;
        const uint64_t end = owner_ends[args.owner];
        valid_owner = end > owner_begin && end <= args.domain &&
            end - owner_begin == args.owner_rows && owner_ends[args.world - 1] == args.domain;
    } else if constexpr (Interval) {
        owner_begin = mgbfs_interval_owner_begin(args.owner, args.world, args.domain);
    }
    const uint32_t owner_stride = Interval || Weighted ? 1 : args.world;
    const uint32_t lane = threadIdx.x % warpSize;
    const uint64_t thread = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x / warpSize;
    // A counting warp owns a complete (label,tile) histogram stripe.
    // Sorting requires only the ordinal and can instead pack label tails
    // into the same warp. Padding of counting stripes is handled by the
    // warp-stride loop, so the launch need only budget productive lanes.
    constexpr bool Flat = Split && !Partition;
    const uint32_t extent = Flat ? args.parents * product.generators : args.parents;
    const uint32_t jobs = Flat ? 1 + (extent - 1) / warpSize
        : (Split ? tiles * product.generators : tiles);
    for (uint64_t job = thread / warpSize; job < jobs; job += stride) {
        const uint32_t tile = Split && Partition ? uint32_t(job) % tiles : uint32_t(job);
        for (uint32_t chunk = 0; chunk < groups; ++chunk) {
            const uint64_t first = (uint64_t(tile) * groups + chunk) * warpSize;
            if (first >= extent) break;
            const uint32_t row = uint32_t(first) + lane;
            unsigned active = 0;
            if constexpr (Partition) active = __ballot_sync(0xffffffffu, row < extent);
            if (row < extent) {
                const uint32_t parent = Flat ? row % args.parents : row;
                const uint64_t local = args.parent_locals[parent];
                const bool valid_parent = valid_owner && local < args.owner_rows;
                const uint64_t rank = valid_parent ? owner_begin + local * owner_stride : 0;
                BitmapAffineParent source{};
                if constexpr (MixedRadix && !Split) source = bitmap_affine_parent(product.program, rank);
                for (uint32_t j = 0; j < (Split ? 1u : product.generators); ++j) {
                    const uint32_t gen = Flat ? row / args.parents
                        : (Split ? uint32_t(job) / tiles : j);
                    const uint32_t index = gen * args.parents + parent;
                    uint64_t id;
                    if constexpr (!MixedRadix) id = rank ^ product.program[gen];
                    else if constexpr (Split) id = bitmap_mixed_rank_move(product.program, gen, rank);
                    else id = bitmap_mixed_rank_move(product.program, gen, rank, source);
                    const bool valid_rank = id < args.domain;
                    if constexpr (Interval) {
                        if (valid_rank) id = mgbfs_interval_owner_id(id, args.world, args.domain);
                    }
                    uint32_t target;
                    if constexpr (Weighted) {
                        target = valid_rank ? mgbfs_weighted_bitmap_owner(id, owner_ends, args.world) : args.world;
                    } else {
                        const uint32_t owner = uint32_t(id % args.world);
                        target = args.owner_map ? args.owner_map[owner] : owner;
                    }
                    const bool valid = valid_parent && valid_rank && target < args.world;
                    if (!valid) atomicOr(args.error, 8u);
                    const uint32_t shard = uint32_t((uint64_t(uint32_t(mix64(id))) * args.shards) >> 32);
                    const uint32_t key = valid ? target * args.shards + shard : 0;
                    if constexpr (Partition) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        const unsigned peers = __match_any_sync(active, key);
#else
                        unsigned peers = active;
                        for (unsigned bit = 1; bit < args.world * args.shards; bit <<= 1) {
                            const unsigned ones = __ballot_sync(active, key & bit);
                            peers &= (key & bit) ? ones : ~ones;
                        }
#endif
                        const unsigned leader = __ffs(int(peers)) - 1;
                        const uint32_t cell = (key * product.generators + gen) * tiles + uint32_t(tile);
                        uint32_t before = 0;
                        if (lane == leader) {
                            if (chunk) before = histogram[cell];
                            histogram[cell] = before + __popc(peers);
                        }
                        before = __shfl_sync(active, before, leader);
                        keys[index] = cell;
                        origins[index] = before + __popc(peers & ((1u << lane) - 1));
                    } else {
                        keys[index] = key;
                        origins[index] = index;
                    }
                    identities[index] = valid ? id : UINT64_MAX;
                }
            }
            // The next chunk can elect a different lane for the same cell.
            // Tail lanes still participate, even when they have no parent.
            if constexpr (Partition) __syncwarp();
        }
    }
}

__global__ void dense_partition_counts(const uint32_t* prefix, uint32_t cells_per_bucket,
                                       uint32_t buckets, uint32_t rows, uint32_t capacity,
                                       uint32_t* counts, uint32_t* error) {
    for (uint64_t b = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; b < buckets;
         b += uint64_t(blockDim.x) * gridDim.x) {
        const uint32_t first = prefix[b * cells_per_bucket];
        const uint32_t last = b + 1 == buckets ? rows : prefix[(b + 1) * cells_per_bucket];
        const uint32_t count = last - first;
        counts[b] = count;
        if (count > capacity) atomicOr(error, 1u);
    }
}

__global__ void dense_partition_scatter(const uint32_t* cells, const uint32_t* offsets,
                                        const uint32_t* prefix, const uint64_t* identities,
                                        uint32_t rows, GenericRouteRecord* output,
                                        const uint32_t* error) {
    if (*error) return;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows;
         i += uint64_t(blockDim.x) * gridDim.x) {
        // The exclusive prefix partitions [0, rows) into disjoint
        // (bucket, generator, tile) intervals. Offsets cover each interval.
        output[prefix[cells[i]] + offsets[i]] = {identities[i], 0, 0, 0, 0, 0};
    }
}

template<uint32_t Remaining>
__device__ __forceinline__ uint64_t unpack_ordinal_rank(uint64_t rank, uint32_t available,
                                                        uint32_t* parity = nullptr) {
    if constexpr (Remaining == 0) {
        return 0;
    } else {
        constexpr uint64_t weight = dense_adjacent_weight<Remaining - 1>;
        uint32_t digit = uint32_t(rank / weight);
        if (parity) *parity ^= digit & 1u;
        uint32_t choices = available;
        while (digit) {
            choices &= choices - 1;
            --digit;
        }
        const uint32_t value = uint32_t(__ffs(choices) - 1);
        return uint64_t(value) | (unpack_ordinal_rank<Remaining - 1>(
            rank % weight, available ^ (1u << value), parity) << 4);
    }
}

template<uint32_t Degree>
__device__ __forceinline__ uint64_t rank_ordinal_child(uint64_t state, const uint32_t* permutation) {
    uint32_t available = (1u << Degree) - 1;
    uint64_t rank = 0;
#pragma unroll
    for (uint32_t position = 0; position < Degree; ++position) {
        const uint32_t source = permutation[position];
        if (source >= Degree) return UINT64_MAX;
        const uint32_t value = uint32_t(state >> (4 * source)) & 15;
        const uint32_t bit = 1u << value;
        if ((available & bit) == 0) return UINT64_MAX;
        rank = rank * (Degree - position) + __popc(available & (bit - 1));
        available ^= bit;
    }
    return rank;
}

template<uint32_t Degree>
__global__ void dense_prepare_weighted_ordinal_ranks(
    DenseAdjacentRankArgs args, const uint32_t* permutations, uint32_t generators,
    const uint64_t* owner_ends, uint32_t* keys, uint32_t* origins, uint64_t* identities) {
    const uint64_t begin = args.owner ? owner_ends[args.owner - 1] : 0;
    const uint64_t end = owner_ends[args.owner];
    const bool valid_owner = end > begin && end <= args.domain && end - begin == args.owner_rows &&
        owner_ends[args.world - 1] == args.domain;
    for (uint64_t cursor = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; cursor < args.parents;
         cursor += uint64_t(blockDim.x) * gridDim.x) {
        const uint32_t parent = uint32_t(cursor);
        const uint64_t local = args.parent_locals[parent];
        const bool valid_parent = valid_owner && local < args.owner_rows;
        // Decode each parent once. Apply each permutation through its source
        // indices and emit only the child's exact rank.
        const uint64_t state = valid_parent
            ? unpack_ordinal_rank<Degree>(begin + local, (1u << Degree) - 1) : 0;
        for (uint32_t generator = 0; generator < generators; ++generator) {
            const uint32_t index = generator * args.parents + parent;
            const uint64_t rank = valid_parent
                ? rank_ordinal_child<Degree>(state, permutations + uint64_t(generator) * Degree)
                : UINT64_MAX;
            uint32_t target = args.world;
            if (rank < args.domain) {
                target = begin <= rank && rank < end ? args.owner
                    : mgbfs_weighted_bitmap_owner(rank, owner_ends, args.world);
            }
            if (target >= args.world) atomicOr(args.error, 8u);
            keys[index] = target < args.world ? target : 0;
            origins[index] = index;
            identities[index] = rank;
        }
    }
}

template<uint32_t Degree = 2>
cudaError_t launch_ordinal_prepare(DenseAdjacentRankArgs args, const uint32_t* permutations, uint32_t generators,
                            const uint64_t* owner_ends, cudaStream_t stream,
                            uint32_t* keys, uint32_t* origins, uint64_t* identities) {
    if (args.degree == Degree) {
        return launch_preparer(dense_prepare_weighted_ordinal_ranks<Degree>, args.parents, [&](const EndpointLaunchV1& shape) {
            dense_prepare_weighted_ordinal_ranks<Degree><<<shape.blocks, shape.threads, 0, stream>>>(
                args, permutations, generators, owner_ends, keys, origins, identities);
        });
    } else if constexpr (Degree < 16) {
        return launch_ordinal_prepare<Degree + 1>(
            args, permutations, generators, owner_ends, stream, keys, origins, identities);
    }
    return cudaErrorInvalidValue;
}

// The anchored permutation stores one four-bit token per position in a u64.
constexpr uint32_t kRotationRankMaxDegree = 16;
static_assert(4 * kRotationRankMaxDegree <= std::numeric_limits<uint64_t>::digits);
static_assert(kRotationRankMaxDegree < std::numeric_limits<uint32_t>::digits);

template<uint32_t Degree>
__device__ __forceinline__ uint64_t decode_rotation_ring(uint64_t ring, bool even) {
    uint32_t parity = 0;
    uint64_t tokens = unpack_ordinal_rank<Degree - 1>(
        even ? 2 * ring : ring, ((1u << Degree) - 1) & ~1u, &parity) << 4;
    if (even && parity) {
        // Consecutive lex ranks 2r and 2r+1 differ only in the final swap.
        constexpr uint32_t penultimate = 4 * (Degree - 2);
        const uint64_t swap = (tokens ^ (tokens >> 4)) & (15ull << penultimate);
        tokens ^= swap | (swap << 4);
    }
    return tokens;
}

template<uint32_t Degree>
__device__ __forceinline__ uint64_t rank_rotation_child(
    uint64_t tokens, uint32_t phase, const uint32_t* sources, const uint32_t* inverse, bool even) {
    const uint32_t next_phase = inverse[phase];
    if (next_phase >= Degree || sources[next_phase] != phase) return UINT64_MAX;
    uint32_t available = ((1u << Degree) - 1) & ~1u;
    uint32_t parity = 0;
    uint64_t lex = 0;
#pragma unroll
    for (uint32_t i = 1; i < Degree; ++i) {
        const uint32_t source = sources[(i + next_phase) % Degree];
        if (source >= Degree) return UINT64_MAX;
        const uint32_t canonical = (Degree + source - phase) % Degree;
        const uint32_t value = uint32_t(tokens >> (4 * canonical)) & 15u;
        const uint32_t bit = 1u << value;
        if (!(available & bit)) return UINT64_MAX;
        const uint32_t digit = __popc(available & (bit - 1));
        parity ^= digit & 1u;
        lex = lex * (Degree - i) + digit;
        available ^= bit;
    }
    if (even && parity) return UINT64_MAX;
    return (even ? lex / 2 : lex) * Degree + next_phase;
}

template<uint32_t Degree>
__device__ __forceinline__ uint64_t rotation_pack_tail_counts(
    const uint32_t* tail_counts, uint32_t tail_symbols, uint64_t domain) {
    uint32_t total = 0;
    uint64_t packed = 0, denominator = 1;
    for (uint32_t token = 0; token < tail_symbols; ++token) {
        const uint32_t count = tail_counts[token];
        if (!count || count > Degree - 1 - total) return 0;
        total += count;
        packed |= uint64_t(count) << (4 * token);
        // The product is bounded by total!, because the quotient counts permutations.
        denominator *= mgbfs_bitmap_factorials[count];
    }
    constexpr uint64_t tail_factorial = mgbfs_bitmap_order_domain(Degree - 1);
    return total == Degree - 1 && tail_factorial / denominator * Degree == domain ? packed : 0;
}

template<uint32_t Degree>
__device__ __forceinline__ uint64_t decode_rotation_multiset_ring(
    uint64_t rank, uint64_t counts, uint64_t ways, uint32_t tail_symbols) {
    uint64_t tokens = 0;
    for (uint32_t position = 1; position < Degree; ++position) {
        const uint32_t remaining = Degree - position;
        // Each symbol's block has ways * count / remaining completions.
        // Search by its cumulative count with one division for the whole position.
        const uint32_t slot = uint32_t(rank * remaining / ways);
        uint32_t before = 0, count = 0, token = 1;
        for (; token <= tail_symbols; ++token) {
            count = uint32_t(counts >> (4 * (token - 1))) & 15u;
            if (slot < before + count) break;
            before += count;
        }
        if (token > tail_symbols) return 0;
        rank -= ways * before / remaining;
        ways = ways * count / remaining;
        counts -= 1ull << (4 * (token - 1));
        tokens |= uint64_t(token) << (4 * position);
    }
    return tokens;
}

template<uint32_t Degree>
__device__ __forceinline__ uint64_t rank_rotation_multiset_child(
    uint64_t tokens, uint32_t phase, const uint32_t* sources, const uint32_t* inverse,
    uint64_t counts, uint64_t ways) {
    const uint32_t next_phase = inverse[phase];
    if (next_phase >= Degree || sources[next_phase] != phase) return UINT64_MAX;
    uint64_t lex = 0;
    for (uint32_t i = 1; i < Degree; ++i) {
        const uint32_t source = sources[(i + next_phase) % Degree];
        if (source >= Degree) return UINT64_MAX;
        const uint32_t canonical = (Degree + source - phase) % Degree;
        const uint32_t token = uint32_t(tokens >> (4 * canonical)) & 15u;
        if (!token) return UINT64_MAX;
        const uint32_t shift = 4 * (token - 1);
        const uint32_t count = uint32_t(counts >> shift) & 15u;
        if (!count) return UINT64_MAX;
        uint32_t before = 0;
        for (uint32_t nibble = 0; nibble < shift; nibble += 4)
            before += uint32_t(counts >> nibble) & 15u;
        const uint32_t remaining = Degree - i;
        lex += ways * before / remaining;
        ways = ways * count / remaining;
        counts -= 1ull << shift;
    }
    return lex * Degree + next_phase;
}

template<uint32_t Degree, bool Multiset = false>
__device__ __forceinline__ void prepare_weighted_rotation_ranks(
    DenseAdjacentRankArgs args, const uint32_t* program, uint32_t generators, bool even,
    const uint64_t* owner_ends, uint32_t* keys, uint32_t* origins, uint64_t* identities,
    uint64_t tail_counts = 0, uint32_t tail_symbols = 0) {
    const uint64_t begin = args.owner ? owner_ends[args.owner - 1] : 0;
    const uint64_t end = owner_ends[args.owner];
    const bool valid_owner = end > begin && end <= args.domain && end - begin == args.owner_rows &&
        begin % Degree == 0 && end % Degree == 0 && owner_ends[args.world - 1] == args.domain &&
        (!Multiset || tail_counts != 0);
    for (uint64_t cursor = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; cursor < args.parents;
         cursor += uint64_t(blockDim.x) * gridDim.x) {
        const uint32_t parent = uint32_t(cursor);
        const uint64_t local = args.parent_locals[parent];
        const bool valid_parent = valid_owner && local < args.owner_rows;
        const uint64_t id = valid_parent ? begin + local : 0;
        const uint64_t ring = id / Degree;
        const uint32_t phase = uint32_t(id % Degree);
        uint64_t tokens = 0;
        for (uint32_t generator = 0; generator < generators; ++generator) {
            const uint32_t index = generator * args.parents + parent;
            // One tag and the original action in both directions, in cycle coordinates.
            const uint32_t* move = program + uint64_t(generator) * (2 * Degree + 1);
            uint64_t rank = UINT64_MAX;
            if (valid_parent) {
                const uint32_t shift = move[0];
                if (shift) {
                    if (shift <= Degree)
                        rank = id - phase + (Degree + phase - (shift - 1)) % Degree;
                } else if constexpr (Multiset) {
                    const uint64_t ways = args.domain / Degree;
                    if (!tokens)
                        tokens = decode_rotation_multiset_ring<Degree>(ring, tail_counts, ways, tail_symbols);
                    if (tokens)
                        rank = rank_rotation_multiset_child<Degree>(
                            tokens, phase, move + 1, move + 1 + Degree, tail_counts, ways);
                } else {
                    if (!tokens) tokens = decode_rotation_ring<Degree>(ring, even);
                    rank = rank_rotation_child<Degree>(tokens, phase, move + 1, move + 1 + Degree, even);
                }
            }
            uint32_t target = args.world;
            if (rank < args.domain) {
                target = begin <= rank && rank < end ? args.owner
                    : mgbfs_weighted_bitmap_owner(rank, owner_ends, args.world);
            }
            if (target >= args.world) atomicOr(args.error, 8u);
            keys[index] = target < args.world ? target : 0;
            origins[index] = index;
            identities[index] = rank;
        }
    }
}

template<uint32_t Degree>
__global__ void dense_prepare_weighted_rotation_ranks(
    DenseAdjacentRankArgs args, const uint32_t* program, uint32_t generators, bool even,
    const uint64_t* owner_ends, uint32_t* keys, uint32_t* origins, uint64_t* identities) {
    prepare_weighted_rotation_ranks<Degree>(args, program, generators, even, owner_ends, keys, origins, identities);
}

template<uint32_t Degree>
__global__ void dense_prepare_weighted_rotation_multiset_ranks(
    DenseAdjacentRankArgs args, const uint32_t* program, uint32_t generators,
    const uint32_t* tail_counts, uint32_t tail_symbols, const uint64_t* owner_ends,
    uint32_t* keys, uint32_t* origins, uint64_t* identities) {
    __shared__ uint64_t packed;
    if (threadIdx.x == 0) {
        packed = rotation_pack_tail_counts<Degree>(tail_counts, tail_symbols, args.domain);
        if (!packed) atomicOr(args.error, 8u);
    }
    __syncthreads();
    // An invalid table is empty. The shared producer still initializes every
    // key and origin before the compact route retires this failed wave.
    prepare_weighted_rotation_ranks<Degree, true>(
        args, program, generators, false, owner_ends, keys, origins, identities, packed, tail_symbols);
}

template<uint32_t Degree = 3, bool Multiset = false>
cudaError_t launch_rotation_prepare(DenseAdjacentRankArgs args, const uint32_t* program, uint32_t generators,
                             bool even, const uint64_t* owner_ends, cudaStream_t stream,
                             uint32_t* keys, uint32_t* origins, uint64_t* identities,
                             const uint32_t* tail_counts = nullptr, uint32_t tail_symbols = 0) {
    if (args.degree == Degree) {
        if constexpr (Multiset) {
            return launch_preparer(dense_prepare_weighted_rotation_multiset_ranks<Degree>, args.parents, [&](const EndpointLaunchV1& shape) {
                dense_prepare_weighted_rotation_multiset_ranks<Degree><<<shape.blocks, shape.threads, 0, stream>>>(
                    args, program, generators, tail_counts, tail_symbols, owner_ends, keys, origins, identities);
            });
        } else {
            return launch_preparer(dense_prepare_weighted_rotation_ranks<Degree>, args.parents, [&](const EndpointLaunchV1& shape) {
                dense_prepare_weighted_rotation_ranks<Degree><<<shape.blocks, shape.threads, 0, stream>>>(
                    args, program, generators, even, owner_ends, keys, origins, identities);
            });
        }
    } else if constexpr (Degree < kRotationRankMaxDegree) {
        return launch_rotation_prepare<Degree + 1, Multiset>(
            args, program, generators, even, owner_ends, stream, keys, origins, identities,
            tail_counts, tail_symbols);
    }
    return cudaErrorInvalidValue;
}

// Productive lanes are counted independently of padding and the grid cap.
// For counting, one warp can traverse several consecutive parent warps.
// Multiplying by G cannot overflow: the caller proved parents*G < INT_MAX.
template<bool Endpoint, bool Alternate, bool Split>
uint32_t product_workers(const DenseProductRankArgs& product, const ProductPartitionV1* info) {
    uint32_t workers = product.base.parents;
    if constexpr (!Endpoint && Alternate)
        workers = std::min(workers, info->tiles * std::numeric_limits<uint32_t>::digits);
    return Split ? workers * product.generators : workers;
}

template<bool Endpoint, bool Mixed, bool Interval, bool Weighted, bool Alternate, bool Split>
cudaError_t product_shape(const DenseProductRankArgs& product, const ProductPartitionV1* info,
                          EndpointLaunchV1& shape, bool wide = false,
                          const EndpointScheduleV1* schedule = nullptr) {
    // The function specialization binds a cache to exactly one compiled
    // kernel. A register count or residency never crosses a specialization.
    static thread_local EndpointResources table;
    const uint32_t work = product_workers<Endpoint, Alternate, Split>(product, info);
    if constexpr (Endpoint)
        return route_shape(dense_endpoint_product_ranks<Mixed, Interval, Weighted, Alternate, Split>,
                           table, work, shape, wide, schedule);
    else
        return route_shape(dense_prepare_product_ranks<Mixed, Interval, Weighted, Alternate, Split>,
                           table, work, shape, wide, schedule);
}

template<bool Endpoint, bool Mixed, bool Interval, bool Weighted, bool Alternate, bool Split>
cudaError_t describe_product(const DenseProductRankArgs& product, const ProductPartitionV1* info,
                             ProductProfilesV1& profiles, uint32_t mask) {
    constexpr uint32_t columns = std::extent_v<decltype(ProductProfilesV1::mode), 1>;
    constexpr uint32_t bit = 1u << (columns * Alternate + Split);
    if ((Alternate || Split) && mask && !(mask & bit)) return cudaSuccess;
    auto& shape = profiles.mode[Alternate][Split];
    auto status = product_shape<Endpoint, Mixed, Interval, Weighted, Alternate, Split>(product, info, shape);
    if (status == cudaErrorInvalidConfiguration) {
        // No legal resident width on this concrete device.
        shape = {};
        return cudaSuccess;
    }
    return status;
}

template<bool Endpoint, bool Mixed, bool Interval, bool Weighted>
cudaError_t inspect_product(const DenseProductRankArgs& product, const ProductPartitionV1* info,
                            ProductRegisterV1* policy, bool allow_alternate) {
    if (!policy || !policy->inspect) return cudaSuccess;
    auto& profiles = *policy->inspect;
    profiles = {};
    auto status = describe_product<Endpoint, Mixed, Interval, Weighted, false, false>(product, info, profiles, policy->inspect_mask);
    if (status != cudaSuccess) return status;
    status = describe_product<Endpoint, Mixed, Interval, Weighted, false, true>(product, info, profiles, policy->inspect_mask);
    if (status != cudaSuccess || !allow_alternate) return status;
    status = describe_product<Endpoint, Mixed, Interval, Weighted, true, false>(product, info, profiles, policy->inspect_mask);
    if (status != cudaSuccess) return status;
    return describe_product<Endpoint, Mixed, Interval, Weighted, true, true>(product, info, profiles, policy->inspect_mask);
}

template<bool Mixed, bool Interval, bool Weighted, bool Claim, bool Split>
int launch_endpoint(const DenseProductRankArgs& product, const uint64_t* ends,
                    cudaStream_t stream, bool wide, EndpointLaunchV1* receipt,
                    EndpointClaimV1 claim, const EndpointScheduleV1* schedule,
                    ProductRegisterV1* policy) {
    EndpointLaunchV1 result{};
    auto status = product_shape<true, Mixed, Interval, Weighted, Claim, Split>(
        product, nullptr, result, wide, schedule);
    if (status != cudaSuccess) return int(status);
    dense_endpoint_product_ranks<Mixed, Interval, Weighted, Claim, Split>
        <<<result.blocks, result.threads, 0, stream>>>(product, ends, claim);
    status = cudaGetLastError();
    if (status == cudaSuccess && receipt) *receipt = result;
    if (status == cudaSuccess && policy) {
        policy->workers = product_workers<true, Claim, Split>(product, nullptr);
        policy->active = Split;
    }
    return int(status);
}

// Volta and newer implement the peer ballot directly. On other targets
// equal-key lanes are the intersection of the ballots of the key bits.
// Both are uint32 masks and route_shape verifies the hardware contract.
constexpr uint32_t kRankMaskWidth = std::numeric_limits<uint32_t>::digits;

// Compute a stable partition using only arrays already admitted for radix.
// For P parents and G labels we have P*G cells per scratch array. Let T be
// the number of contiguous parent tiles per label and B the bucket count.
// B*G*T <= P*G iff T <= P/B. Group complete parent warps just enough to fit
// this inequality. The last tile and its last warp can both be partial.
cudaError_t product_partition_layout(const DenseProductRankArgs& product, uint32_t buckets,
                                     const BatchWorkspace& workspace, bool requested,
                                     ProductPartitionV1& info, cudaStream_t stream) {
    const uint32_t parents = product.base.parents;
    const uint32_t limit = parents / buckets;
    info = {};
    info.available_bytes = workspace.temp_bytes;
    if (!limit) return cudaSuccess;
    const uint32_t warps = 1 + (parents - 1) / kRankMaskWidth;
    const uint32_t groups = 1 + (warps - 1) / limit;
    info.tiles = 1 + (warps - 1) / groups;
    info.cells = buckets * product.generators * info.tiles;
    size_t scratch = 0;
    const auto status = cub::DeviceScan::ExclusiveSum(
        nullptr, scratch, static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
        int(info.cells), stream);
    if (status != cudaSuccess) return status;
    info.scan_bytes = scratch;
    info.eligible = scratch <= workspace.temp_bytes;
    info.active = info.eligible && requested;
    return cudaSuccess;
}

template<bool Mixed, bool Interval, bool Weighted, bool Partition, bool Split>
cudaError_t launch_product_prepare(const DenseProductRankArgs& product, const uint64_t* ends,
                            uint32_t* keys, uint32_t* origins, uint64_t* identities,
                            uint32_t* histogram, cudaStream_t stream,
                            const EndpointScheduleV1* schedule, EndpointLaunchV1* receipt,
                            const ProductPartitionV1* info, ProductRegisterV1* policy) {
    EndpointLaunchV1 shape{};
    const uint32_t parents = product.base.parents;
    const uint32_t warps = 1 + (parents - 1) / kRankMaskWidth;
    const uint32_t tiles = Partition ? info->tiles : warps;
    const uint32_t groups = 1 + (warps - 1) / tiles;
    auto status = product_shape<false, Mixed, Interval, Weighted, Partition, Split>(
        product, info, shape, false, schedule);
    if (status != cudaSuccess) return status;
    dense_prepare_product_ranks<Mixed, Interval, Weighted, Partition, Split>
        <<<shape.blocks, shape.threads, 0, stream>>>(
            product, keys, origins, identities, ends, histogram, tiles, groups);
    status = cudaGetLastError();
    if (status == cudaSuccess && receipt) *receipt = shape;
    if (status == cudaSuccess && policy) {
        policy->workers = product_workers<false, Partition, Split>(product, info);
        policy->active = Split;
    }
    return status;
}

template<bool Mixed, bool Interval, bool Weighted, bool Partition>
cudaError_t prepare_product(const DenseProductRankArgs& product, const uint64_t* ends,
                            uint32_t* keys, uint32_t* origins, uint64_t* identities,
                            uint32_t* histogram, cudaStream_t stream,
                            const EndpointScheduleV1* schedule, EndpointLaunchV1* receipt,
                            const ProductPartitionV1* info, ProductRegisterV1* policy) {
    const auto status = inspect_product<false, Mixed, Interval, Weighted>(
        product, info, policy, info && info->eligible);
    if (status != cudaSuccess) return status;
    if (policy && policy->split)
        return launch_product_prepare<Mixed, Interval, Weighted, Partition, true>(
            product, ends, keys, origins, identities, histogram, stream, schedule, receipt, info, policy);
    return launch_product_prepare<Mixed, Interval, Weighted, Partition, false>(
        product, ends, keys, origins, identities, histogram, stream, schedule, receipt, info, policy);
}

template<bool Partition>
cudaError_t prepare_product_dispatch(const DenseProductRankArgs& product, bool mixed,
                                     const uint64_t* ends, uint32_t* keys, uint32_t* origins,
                                     uint64_t* identities, uint32_t* histogram, cudaStream_t stream,
                                     const EndpointScheduleV1* schedule, EndpointLaunchV1* receipt,
                                     const ProductPartitionV1* info, ProductRegisterV1* policy) {
    if (ends)
        return prepare_product<true, false, true, Partition>(product, ends, keys, origins, identities,
            histogram, stream, schedule, receipt, info, policy);
    if (!mixed)
        return prepare_product<false, false, false, Partition>(product, nullptr, keys, origins, identities,
            histogram, stream, schedule, receipt, info, policy);
    if (product.base.rank_layout == mgbfs_bitmap_mixed_rank_interval)
        return prepare_product<true, true, false, Partition>(product, nullptr, keys, origins, identities,
            histogram, stream, schedule, receipt, info, policy);
    return prepare_product<true, false, false, Partition>(product, nullptr, keys, origins, identities,
        histogram, stream, schedule, receipt, info, policy);
}

cudaError_t finish_product_partition(DenseAdjacentRankArgs args, uint32_t rows, uint32_t buckets,
                                     const ProductPartitionV1& info, uint32_t* histogram,
                                     uint32_t* prefix, const uint32_t* cells, const uint32_t* offsets,
                                     const uint64_t* identities, void* scratch, size_t bytes,
                                     cudaStream_t stream) {
    auto status = cub::DeviceScan::ExclusiveSum(scratch, bytes, histogram, prefix, int(info.cells), stream);
    if (status != cudaSuccess) return status;
    // Never publish or consume a partial span. The count check is ordered
    // before scatter, and no visited bits or peer buffers have been touched.
    static thread_local EndpointResources count_table, scatter_table;
    EndpointLaunchV1 shape{};
    status = route_shape(dense_partition_counts, count_table, buckets, shape);
    if (status != cudaSuccess) return status;
    dense_partition_counts<<<shape.blocks, shape.threads, 0, stream>>>(
        prefix, info.cells / buckets, buckets, rows, args.queue_capacity, args.counts, args.error);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    status = route_shape(dense_partition_scatter, scatter_table, rows, shape);
    if (status != cudaSuccess) return status;
    dense_partition_scatter<<<shape.blocks, shape.threads, 0, stream>>>(
        cells, offsets, prefix, identities, rows, args.output, args.error);
    return cudaGetLastError();
}

template<bool Filtered>
cudaError_t finish_sorted_ranks(DenseAdjacentRankArgs args, const uint32_t* keys,
                               const uint32_t* origins, const uint64_t* identities, uint32_t rows,
                               uint32_t buckets, uint32_t* first, uint32_t* last, cudaStream_t stream) {
    static thread_local EndpointResources bounds_table, count_table, scatter_table;
    EndpointLaunchV1 shape{};
    auto status = route_shape(mark_bounds, bounds_table, rows, shape);
    if (status != cudaSuccess) return status;
    mark_bounds<<<shape.blocks, shape.threads, 0, stream>>>(keys, rows, buckets, first, last, args.error);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    status = route_shape(finish_counts, count_table, buckets, shape);
    if (status != cudaSuccess) return status;
    finish_counts<<<shape.blocks, shape.threads, 0, stream>>>(
        first, last, buckets, args.queue_capacity, args.counts, args.error);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    status = route_shape(scatter_dense_rank_records<Filtered>, scatter_table, rows, shape);
    if (status != cudaSuccess) return status;
    scatter_dense_rank_records<Filtered><<<shape.blocks, shape.threads, 0, stream>>>(
        Filtered ? keys : nullptr, origins, identities, rows, buckets, args.output, args.error);
    return cudaGetLastError();
}

template<bool Mixed, bool Interval, bool Weighted = false>
int endpoint_dispatch(const DenseProductRankArgs& product, const uint64_t* ends,
                      cudaStream_t stream, bool wide, EndpointLaunchV1* receipt,
                      const EndpointClaimV1* claim, const EndpointScheduleV1* schedule,
                      ProductRegisterV1* policy, bool claimable) {
    const auto status = inspect_product<true, Mixed, Interval, Weighted>(
        product, nullptr, policy, claimable);
    if (status != cudaSuccess) return int(status);
    if (policy && policy->split) {
        if (claim)
            return launch_endpoint<Mixed, Interval, Weighted, true, true>(
                product, ends, stream, wide, receipt, *claim, schedule, policy);
        return launch_endpoint<Mixed, Interval, Weighted, false, true>(
            product, ends, stream, wide, receipt, {}, schedule, policy);
    }
    if (claim)
        return launch_endpoint<Mixed, Interval, Weighted, true, false>(
            product, ends, stream, wide, receipt, *claim, schedule, policy);
    return launch_endpoint<Mixed, Interval, Weighted, false, false>(
        product, ends, stream, wide, receipt, {}, schedule, policy);
}

template<bool Weighted = false, class Prepare>
int launch_dense_rank_route(DenseAdjacentRankArgs args, uint32_t generators, void* scratch,
                            size_t scratch_bytes, uint32_t max_output_rows, void* opaque_stream,
                            Prepare prepare, DenseRoutePrefilter prefilter = {},
                            const DenseProductRankArgs* product = nullptr,
                            bool mixed_product = false,
                            const uint64_t* product_ends = nullptr,
                            bool wide = false, EndpointLaunchV1* receipt = nullptr,
                            const EndpointClaimV1* claim = nullptr,
                            const EndpointScheduleV1* schedule = nullptr,
                            ProductPartitionV1* partition = nullptr, bool requested = false,
                            ProductRegisterV1* policy = nullptr, bool claimable = false) {
    if (!generators || !args.world || args.world > 128 ||
        args.owner >= args.world || !args.shards || args.shards > 4096 || !args.queue_capacity ||
        !args.counts || !args.error)
        return int(cudaErrorInvalidValue);
    if constexpr (Weighted) {
        if (args.rank_layout != mgbfs_bitmap_weighted_rank_interval || args.world < 2 ||
            args.owner_map || args.shards != 1 || !args.owner_rows || args.owner_rows > args.domain)
            return int(cudaErrorInvalidValue);
    } else {
        if (args.rank_layout && args.rank_layout != mgbfs_bitmap_rank_interval &&
            args.rank_layout != mgbfs_bitmap_mixed_rank_interval &&
            args.rank_layout != mgbfs_bitmap_relative_order)
            return int(cudaErrorInvalidValue);
        const uint64_t owner_rows = args.owner < args.domain
            ? 1 + (args.domain - 1 - args.owner) / args.world : 0;
        if (args.owner_rows != owner_rows || (!owner_rows && args.parents))
            return int(cudaErrorInvalidValue);
    }
    const uint64_t children = uint64_t(args.parents) * generators;
    if (children > max_output_rows || children >= 0x7fffffffULL ||
        (children && (!args.parent_locals || !args.output)))
        return int(cudaErrorInvalidValue);
    const uint32_t buckets = args.world * args.shards;
    const auto stream = static_cast<cudaStream_t>(opaque_stream);
    const bool filtered = prefilter.removed != nullptr || prefilter.premarked;
    BatchWorkspace workspace{};
    auto status = layout(uint32_t(children), buckets, &workspace, false, filtered);
    if (status != cudaSuccess) return int(status);
    if (children && (!scratch || uintptr_t(scratch) % kAlignment || scratch_bytes < workspace.total))
        return int(cudaErrorInvalidValue);
    status = cudaMemsetAsync(args.counts, 0, buckets * sizeof(uint32_t), stream);
    if (status != cudaSuccess || !children) return int(status);
    if (product && !filtered && buckets <= 2) {
        if constexpr (Weighted) {
            if (!product_ends) return int(cudaErrorInvalidValue);
            return endpoint_dispatch<true, false, true>(*product, product_ends, stream, wide, receipt, claim, schedule, policy, claimable);
        }
        if (!mixed_product)
            return endpoint_dispatch<false, false>(*product, nullptr, stream, wide, receipt, claim, schedule, policy, claimable);
        if (args.rank_layout == mgbfs_bitmap_mixed_rank_interval)
            return endpoint_dispatch<true, true>(*product, nullptr, stream, wide, receipt, claim, schedule, policy, claimable);
        return endpoint_dispatch<true, false>(*product, nullptr, stream, wide, receipt, claim, schedule, policy, claimable);
    }
    auto* base = static_cast<char*>(scratch);
    auto* keys = reinterpret_cast<uint32_t*>(base + workspace.keys_in);
    auto* sorted_keys = reinterpret_cast<uint32_t*>(base + workspace.keys_out);
    auto* origins = reinterpret_cast<uint32_t*>(base + workspace.origins_in);
    auto* sorted_origins = reinterpret_cast<uint32_t*>(base + workspace.origins_out);
    auto* identities = reinterpret_cast<uint64_t*>(base + workspace.identity);
    auto* first = reinterpret_cast<uint32_t*>(base + workspace.bounds);
    auto* last = first + buckets;
    if constexpr (std::is_same_v<Prepare, std::nullptr_t>) {
        if (!product || (Weighted && !product_ends) || (partition && filtered))
            return int(cudaErrorInvalidValue);
        if (partition) {
            status = product_partition_layout(*product, buckets, workspace, requested, *partition, stream);
            if (status != cudaSuccess) return int(status);
            if (partition->active) {
                // The two arrays normally holding sorted keys and origins
                // become histogram and prefix, with no additional VRAM.
                status = cudaMemsetAsync(sorted_keys, 0, size_t(partition->cells) * sizeof(uint32_t), stream);
                if (status != cudaSuccess) return int(status);
                status = prepare_product_dispatch<true>(*product, mixed_product, product_ends,
                    keys, origins, identities, sorted_keys, stream, schedule, receipt, partition, policy);
                if (status != cudaSuccess) return int(status);
                return int(finish_product_partition(args, uint32_t(children), buckets, *partition,
                    sorted_keys, sorted_origins, keys, origins, identities,
                    base + workspace.temp, workspace.temp_bytes, stream));
            }
        }
        status = prepare_product_dispatch<false>(*product, mixed_product, product_ends, keys,
            origins, identities, nullptr, stream, schedule, receipt, partition, policy);
        if (status != cudaSuccess) return int(status);
    } else {
        status = prepare(stream, keys, origins, identities);
        if (status != cudaSuccess) return int(status);
    }
    status = cudaMemsetAsync(first, 0, 2 * buckets * sizeof(uint32_t), stream);
    if (status != cudaSuccess) return int(status);
    if (prefilter.removed && children >= 2) {
        const uint32_t usable = std::min(uint32_t(children) / 2, kDensePrefilterSlots);
        const uint32_t slots = 1u << (bits_needed(usable + 1) - 1);
        auto* cache = reinterpret_cast<unsigned long long*>(sorted_keys);
        status = cudaMemsetAsync(cache, 0xff, slots * sizeof(*cache), stream);
        if (status != cudaSuccess) return int(status);
        EndpointLaunchV1 filter_shape{};
        if (prefilter.removed_by_peer) {
            static thread_local EndpointResources peer_table;
            status = route_shape(prefilter_dense_remote_ranks<true>, peer_table, uint32_t(children), filter_shape);
            if (status != cudaSuccess) return int(status);
            prefilter_dense_remote_ranks<true><<<filter_shape.blocks, filter_shape.threads, 0, stream>>>(
                uint32_t(children), args.shards, buckets, prefilter.source, slots - 1,
                cache, keys, identities, prefilter.removed, prefilter.removed_by_peer, args.error);
        } else {
            static thread_local EndpointResources filter_table;
            status = route_shape(prefilter_dense_remote_ranks<false>, filter_table, uint32_t(children), filter_shape);
            if (status != cudaSuccess) return int(status);
            prefilter_dense_remote_ranks<false><<<filter_shape.blocks, filter_shape.threads, 0, stream>>>(
                uint32_t(children), args.shards, buckets, prefilter.source, slots - 1,
                cache, keys, identities, prefilter.removed, nullptr, args.error);
        }
        if ((status = cudaGetLastError()) != cudaSuccess) return int(status);
    }
    status = cub::DeviceRadixSort::SortPairs(base + workspace.temp, workspace.temp_bytes,
        keys, sorted_keys, origins, sorted_origins, int(children), 0,
        bits_needed(buckets + uint32_t(filtered)), stream);
    if (status != cudaSuccess) return int(status);
    if (filtered)
        return int(finish_sorted_ranks<true>(args, sorted_keys, sorted_origins, identities, uint32_t(children),
                                             buckets, first, last, stream));
    return int(finish_sorted_ranks<false>(args, sorted_keys, sorted_origins, identities, uint32_t(children),
                                          buckets, first, last, stream));
}

template<bool Relative>
int route_dense_adjacent(
    const DenseAdjacentRankArgs* input, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream, DenseRoutePrefilter prefilter = {}) {
    if (!input || input->degree < 2 || input->degree > 16 ||
        input->domain != mgbfs_bitmap_order_domain(input->degree))
        return int(cudaErrorInvalidValue);
    if constexpr (Relative) {
        if (input->world != 2 || input->owner >= 2 || input->owner_rows != input->domain / 2 ||
            input->rank_layout != mgbfs_bitmap_relative_order)
            return int(cudaErrorInvalidValue);
    } else if (input->rank_layout != 0 && input->rank_layout != mgbfs_bitmap_rank_interval) {
        return int(cudaErrorInvalidValue);
    }
    return launch_dense_rank_route(*input, input->degree - 1, scratch, scratch_bytes,
        max_output_rows, stream, [&](cudaStream_t route_stream,
                                    uint32_t* keys, uint32_t* origins, uint64_t* ids) {
            return launch_adjacent_prepare<2, Relative>(*input, route_stream, keys, origins, ids);
        }, prefilter);
}

template<bool Mixed>
int route_dense_product(
    const DenseProductRankArgs* input, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream, DenseRoutePrefilter prefilter = {},
    bool wide = false, EndpointLaunchV1* receipt = nullptr,
    const EndpointClaimV1* claim = nullptr, const EndpointScheduleV1* schedule = nullptr,
    ProductPartitionV1* partition = nullptr, bool requested = false,
                            ProductRegisterV1* policy = nullptr, bool claimable = false) {
    if (!input || !input->program || !input->base.domain ||
        (!Mixed && (input->base.domain & (input->base.domain - 1))))
        return int(cudaErrorInvalidValue);
    const bool interval = input->base.rank_layout == mgbfs_bitmap_mixed_rank_interval;
    if (input->base.rank_layout && (!Mixed || !interval)) return int(cudaErrorInvalidValue);
    return launch_dense_rank_route(input->base, input->generators, scratch, scratch_bytes,
        max_output_rows, stream, nullptr, prefilter, input, Mixed, nullptr, wide, receipt, claim,
        schedule, partition, requested, policy, claimable);
}

}  // namespace

extern "C" int mgbfs_segmented_compact_adjacent_rank_v1(
    const DenseAdjacentRankArgs* input, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream) {
    return route_dense_adjacent<false>(input, scratch, scratch_bytes, max_output_rows, stream);
}

extern "C" int mgbfs_segmented_compact_relative_adjacent_rank_v1(
    const DenseAdjacentRankArgs* input, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream) {
    return route_dense_adjacent<true>(input, scratch, scratch_bytes, max_output_rows, stream);
}

extern "C" int mgbfs_segmented_compact_product_rank_v1(
    const DenseProductRankArgs* input, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream) {
    return route_dense_product<false>(input, scratch, scratch_bytes, max_output_rows, stream);
}

extern "C" int mgbfs_segmented_compact_mixed_rank_v1(
    const DenseProductRankArgs* input, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream) {
    return route_dense_product<true>(input, scratch, scratch_bytes, max_output_rows, stream);
}

static int route_weighted_product(
    const DenseProductRankArgs* input, const uint64_t* owner_ends, void* scratch,
    size_t scratch_bytes, uint32_t max_output_rows, void* stream, bool wide, EndpointLaunchV1* receipt,
    const EndpointClaimV1* claim = nullptr, const EndpointScheduleV1* schedule = nullptr,
    ProductPartitionV1* partition = nullptr, bool requested = false,
                            ProductRegisterV1* policy = nullptr, bool claimable = false) {
    if (!input || !input->program || !owner_ends) return int(cudaErrorInvalidValue);
    return launch_dense_rank_route<true>(input->base, input->generators, scratch, scratch_bytes,
        max_output_rows, stream, nullptr, {}, input, true, owner_ends, wide, receipt, claim,
        schedule, partition, requested, policy, claimable);
}

extern "C" int mgbfs_segmented_compact_mixed_weighted_rank_v1(
    const DenseProductRankArgs* input, const uint64_t* owner_ends, void* scratch,
    size_t scratch_bytes, uint32_t max_output_rows, void* stream) {
    return route_weighted_product(input, owner_ends, scratch, scratch_bytes,
                                  max_output_rows, stream, false, nullptr);
}

extern "C" int mgbfs_segmented_endpoint_launch_v1(
    const DenseProductRankArgs* input, const uint64_t* owner_ends, uint32_t mixed,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream,
    uint32_t wide, EndpointLaunchV1* receipt) {
    if (!input || !receipt || mixed > 1 || wide > 1 || (owner_ends && !mixed) ||
        uint64_t(input->base.world) * input->base.shards > 2)
        return int(cudaErrorInvalidValue);
    *receipt = {};
    if (owner_ends)
        return route_weighted_product(input, owner_ends, scratch, scratch_bytes,
                                      max_output_rows, stream, wide, receipt);
    if (mixed)
        return route_dense_product<true>(input, scratch, scratch_bytes, max_output_rows,
                                         stream, {}, wide, receipt);
    return route_dense_product<false>(input, scratch, scratch_bytes, max_output_rows,
                                      stream, {}, wide, receipt);
}

extern "C" int mgbfs_segmented_endpoint_claim_v1(
    const DenseProductRankArgs* input, const uint64_t* owner_ends, uint32_t mixed,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream,
    uint32_t wide, EndpointLaunchV1* receipt, const EndpointClaimV1* claim) {
    // No partial side effects are permitted on capacity retry. Disallow
    // filtered emissions, multiple shards or borrowed logical owners here.
    if (!claim || !input || !claim->visited || !claim->frontier || !claim->accepted ||
        !mgbfs_dense_banks(claim->banks) || claim->rank >= input->base.world ||
        input->base.shards != 1 || uint64_t(input->base.parents) * input->generators >
            input->base.queue_capacity)
        return int(cudaErrorInvalidValue);
    if (!input || !receipt || mixed > 1 || wide > 1 || (owner_ends && !mixed) ||
        uint64_t(input->base.world) * input->base.shards > 2)
        return int(cudaErrorInvalidValue);
    *receipt = {};
    if (owner_ends)
        return route_weighted_product(input, owner_ends, scratch, scratch_bytes,
                                      max_output_rows, stream, wide, receipt, claim);
    if (mixed)
        return route_dense_product<true>(input, scratch, scratch_bytes, max_output_rows,
                                         stream, {}, wide, receipt, claim);
    return route_dense_product<false>(input, scratch, scratch_bytes, max_output_rows,
                                      stream, {}, wide, receipt, claim);
}

extern "C" int mgbfs_segmented_endpoint_schedule_v1(
    const DenseProductRankArgs* input, const uint64_t* owner_ends, uint32_t mixed,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream,
    const EndpointScheduleV1* schedule, EndpointLaunchV1* receipt, const EndpointClaimV1* claim) {
    if (!schedule || !input || !receipt || mixed > 1 || (owner_ends && !mixed) ||
        uint64_t(input->base.world) * input->base.shards > 2)
        return int(cudaErrorInvalidValue);
    if (claim && (!claim->visited || !claim->frontier || !claim->accepted ||
        !mgbfs_dense_banks(claim->banks) || claim->rank >= input->base.world ||
        input->base.shards != 1 || uint64_t(input->base.parents) * input->generators >
            input->base.queue_capacity))
        return int(cudaErrorInvalidValue);
    *receipt = {};
    if (owner_ends)
        return route_weighted_product(input, owner_ends, scratch, scratch_bytes,
                                      max_output_rows, stream, false, receipt, claim, schedule);
    if (mixed)
        return route_dense_product<true>(input, scratch, scratch_bytes, max_output_rows,
                                         stream, {}, false, receipt, claim, schedule);
    return route_dense_product<false>(input, scratch, scratch_bytes, max_output_rows,
                                      stream, {}, false, receipt, claim, schedule);
}

// Optional ABI for the general compact product path. A request for
// counting scatter is a proposal. The receipt records whether both the
// histogram and scan actually fit in the current radix reservation.
extern "C" int mgbfs_segmented_product_partition_v1(
    const DenseProductRankArgs* input, const uint64_t* owner_ends, uint32_t mixed,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream,
    const EndpointScheduleV1* schedule, EndpointLaunchV1* receipt, uint32_t requested,
    ProductPartitionV1* info) {
    if (!schedule || !input || !receipt || !info || mixed > 1 || requested > 1 ||
        (owner_ends && !mixed) || uint64_t(input->base.world) * input->base.shards <= 2)
        return int(cudaErrorInvalidValue);
    *receipt = {};
    *info = {};
    if (owner_ends)
        return route_weighted_product(input, owner_ends, scratch, scratch_bytes,
                                      max_output_rows, stream, false, receipt, nullptr, schedule,
                                      info, requested != 0);
    if (mixed)
        return route_dense_product<true>(input, scratch, scratch_bytes, max_output_rows,
                                         stream, {}, false, receipt, nullptr, schedule, info, requested != 0);
    return route_dense_product<false>(input, scratch, scratch_bytes, max_output_rows,
                                      stream, {}, false, receipt, nullptr, schedule, info, requested != 0);
}

// Optional V1 extension. The admissible claim descriptor is an offer:
// pass it through only on the selected endpoint-claim route. No alternate
// reads or writes memory while its kernel resources are being inspected.
extern "C" int mgbfs_segmented_product_register_v1(
    const DenseProductRankArgs* input, const uint64_t* owner_ends, uint32_t mixed,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream,
    const EndpointScheduleV1* schedule, EndpointLaunchV1* receipt,
    const EndpointClaimV1* admissible_claim, uint32_t alternate,
    ProductPartitionV1* partition, ProductRegisterV1* policy) {
    constexpr auto modes = sizeof(ProductProfilesV1) / sizeof(EndpointLaunchV1);
    if (!input || !schedule || !receipt || !partition || !policy || (policy->inspect_mask >> modes) ||
        policy->split > 1 || mixed > 1 || alternate > 1 || (owner_ends && !mixed))
        return int(cudaErrorInvalidValue);
    const auto& args = input->base;
    const bool interior = uint64_t(args.world) * args.shards > 2;
    if (admissible_claim && (interior || !admissible_claim->visited || !admissible_claim->frontier ||
        !admissible_claim->accepted || !mgbfs_dense_banks(admissible_claim->banks) ||
        admissible_claim->rank >= args.world || args.shards != 1 ||
        uint64_t(args.parents) * input->generators > args.queue_capacity))
        return int(cudaErrorInvalidValue);
    if (!interior && alternate && !admissible_claim) return int(cudaErrorInvalidValue);
    *receipt = {};
    *partition = {};
    policy->active = 0;
    policy->workers = 0;
    const auto* claim = alternate ? admissible_claim : nullptr;
    auto* bins = interior ? partition : nullptr;
    const bool claimable = admissible_claim != nullptr;
    if (owner_ends)
        return route_weighted_product(input, owner_ends, scratch, scratch_bytes, max_output_rows,
            stream, false, receipt, claim, schedule, bins, alternate != 0, policy, claimable);
    if (mixed)
        return route_dense_product<true>(input, scratch, scratch_bytes, max_output_rows,
            stream, {}, false, receipt, claim, schedule, bins, alternate != 0, policy, claimable);
    return route_dense_product<false>(input, scratch, scratch_bytes, max_output_rows,
        stream, {}, false, receipt, claim, schedule, bins, alternate != 0, policy, claimable);
}

// For this entrypoint only, parent_locals holds pre-expanded global u64
// destination ranks and parents is their row count. Degree is reserved as
// zero. Owner geometry uses the agreed weighted intervals; outgoing rows
// carry only destination ranks, with no source or generator identity.
extern "C" int mgbfs_segmented_compact_preexpanded_weighted_rank_v1(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends, void* scratch,
    size_t scratch_bytes, uint32_t max_output_rows, void* stream) {
    if (!input || !owner_ends || input->degree) return int(cudaErrorInvalidValue);
    return launch_dense_rank_route<true>(*input, 1, scratch, scratch_bytes, max_output_rows,
        stream, [&](cudaStream_t route_stream, uint32_t* keys,
                    uint32_t* origins, uint64_t* ids) {
            return launch_preparer(dense_prepare_preexpanded_ranks<false>, input->parents, [&](const EndpointLaunchV1& shape) {
                dense_prepare_preexpanded_ranks<false><<<shape.blocks, shape.threads, 0, route_stream>>>(
                    *input, owner_ends, keys, origins, ids, nullptr, 0);
            });
        });
}

extern "C" int mgbfs_segmented_compact_csr_fused_fill_v1(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends, const CsrGatherView* view,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream) {
    // Rust bounds the exact window against a checked slab prefix. Both route
    // producers publish the same fully checked owner runs and record layout.
    if (!input || !owner_ends || !view || input->degree || view->reserved ||
        !view->parents || !view->offsets || !view->destinations || !view->prefix ||
        !view->parent_rows || view->parent_rows > mgbfs_csr::max_parent_rows ||
        input->parent_locals != view->parents || view->edge_begin > UINT64_MAX - input->parents)
        return int(cudaErrorInvalidValue);
    return launch_dense_rank_route<true>(*input, 1, scratch, scratch_bytes, max_output_rows,
        stream, [&](cudaStream_t route_stream, uint32_t* keys,
                    uint32_t* origins, uint64_t* ids) {
            return launch_preparer(csr_prepare_rank_routes, input->parents, [&](const EndpointLaunchV1& shape) {
                csr_prepare_rank_routes<<<shape.blocks, shape.threads, 0, route_stream>>>(
                    *input, *view, owner_ends, keys, origins, ids);
            });
        });
}

template<bool Compact, bool DegreeBound = false>
static int launch_csr_split_local(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends, const CsrGatherView* view,
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t* accepted,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream) {
    if (!input || !owner_ends || !view || input->degree ||
        (!DegreeBound && (view->reserved || input->parents > input->queue_capacity)) ||
        !view->parents || !view->offsets || !view->destinations || !view->prefix ||
        !view->parent_rows || view->parent_rows > mgbfs_csr::max_parent_rows ||
        input->parent_locals != view->parents || view->edge_begin > UINT64_MAX - input->parents ||
        !visited || !frontier || !accepted || !mgbfs_dense_banks(banks))
        return int(cudaErrorInvalidValue);
    if constexpr (Compact) {
        const auto& args = *input;
        // v1 admits the worst case of one remote record per edge. v2
        // independently guards the exact count, queue and total edge work.
        if constexpr (DegreeBound) {
            static_assert(kCsrSinglePeerWindow < UINT16_MAX);
            if (args.world != 2 || view->edge_begin != 0 || !view->reserved ||
                max_output_rows > kCsrSinglePeerWindow || max_output_rows > args.queue_capacity ||
                view->reserved > max_output_rows || args.parents <= max_output_rows ||
                args.parents > 16u * max_output_rows || args.parents > (1u << 18))
                return int(cudaErrorInvalidValue);
        } else if (args.parents > max_output_rows ||
                   args.parents > (args.world == 2 ? kCsrSinglePeerWindow : kCsrPartitionTileRows)) {
            return int(cudaErrorInvalidValue);
        }
        if (args.world < 2 || args.world > kCsrPeerLimit || args.owner >= args.world ||
            args.shards != 1 || args.rank_layout != mgbfs_bitmap_weighted_rank_interval ||
            !args.owner_rows || args.owner_rows >= args.domain || args.owner_map ||
            !args.parents ||
            !args.counts || !args.error || !args.output)
            return int(cudaErrorInvalidValue);
        if (args.world > 2 && (!scratch || uintptr_t(scratch) % alignof(CsrRemoteRow) ||
                               scratch_bytes < size_t(args.parents) * sizeof(CsrRemoteRow)))
            return int(cudaErrorInvalidValue);
        const auto route_stream = static_cast<cudaStream_t>(stream);
        auto status = cudaMemsetAsync(args.counts, 0, args.world * sizeof(uint32_t), route_stream);
        if (status != cudaSuccess) return int(status);
        if (args.world == 2) {
            return int(launch_preparer(csr_prepare_split_rank_routes<CsrSplit::SinglePeer, DegreeBound>,
                args.parents, [&](const EndpointLaunchV1& shape) {
                    csr_prepare_split_rank_routes<CsrSplit::SinglePeer, DegreeBound>
                        <<<shape.blocks, shape.threads, 0, route_stream>>>(
                            args, *view, owner_ends, visited, frontier, banks, accepted,
                            nullptr, nullptr, nullptr, nullptr);
                }));
        }
        auto* remote = static_cast<CsrRemoteRow*>(scratch);
        status = launch_preparer(csr_prepare_split_rank_routes<CsrSplit::MultiplePeers>,
            args.parents, [&](const EndpointLaunchV1& shape) {
                csr_prepare_split_rank_routes<CsrSplit::MultiplePeers>
                    <<<shape.blocks, shape.threads, 0, route_stream>>>(
                        args, *view, owner_ends, visited, frontier, banks, accepted,
                        nullptr, nullptr, nullptr, remote);
            });
        if (status != cudaSuccess) return int(status);
        // This consumer is a CUB block scan over the fixed peer directory.
        csr_scatter_remote_only<<<1, kCsrPeerLimit, 0, route_stream>>>(args, remote);
        return int(cudaGetLastError());
    }
    // Retain the original radix contract for explicit mixed and older CLIs.
    return launch_dense_rank_route<true>(*input, 1, scratch, scratch_bytes, max_output_rows,
        stream, [&](cudaStream_t route_stream, uint32_t* keys,
                    uint32_t* origins, uint64_t* ids) {
            return launch_preparer(csr_prepare_split_rank_routes<CsrSplit::Radix>, input->parents, [&](const EndpointLaunchV1& shape) {
                csr_prepare_split_rank_routes<CsrSplit::Radix><<<shape.blocks, shape.threads, 0, route_stream>>>(
                    *input, *view, owner_ends, visited, frontier, banks, accepted, keys, origins, ids, nullptr);
            });
        }, {0, nullptr, true});
}

extern "C" int mgbfs_segmented_compact_csr_split_local_v1(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends, const CsrGatherView* view,
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t* accepted,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream) {
    return launch_csr_split_local<false>(input, owner_ends, view, visited, frontier, banks,
                                         accepted, scratch, scratch_bytes, max_output_rows, stream);
}

extern "C" uint32_t mgbfs_csr_single_peer_window_v1() {
    return kCsrSinglePeerWindow;
}

extern "C" int mgbfs_segmented_compact_csr_remote_only_v1(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends, const CsrGatherView* view,
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t* accepted,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream) {
    return launch_csr_split_local<true>(input, owner_ends, view, visited, frontier, banks,
                                        accepted, scratch, scratch_bytes, max_output_rows, stream);
}

// v2 consumes only whole slabs prepared by mgbfs_csr_frontier_locality_v2.
// view.reserved carries the expected remote count. V1 still requires zero.
extern "C" int mgbfs_segmented_compact_csr_remote_only_v2(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends, const CsrGatherView* view,
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t* accepted,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream) {
    return launch_csr_split_local<true, true>(input, owner_ends, view, visited, frontier, banks,
                                              accepted, scratch, scratch_bytes, max_output_rows, stream);
}

// Reuse the stock route's scratch for at most 16 block counters. The two
// stable ranges use the existing global-rank record and counts contracts.
extern "C" int mgbfs_segmented_compact_csr_binary_partition_v1(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends, void* scratch,
    size_t scratch_bytes, uint32_t max_output_rows, void* stream) {
    if (!input || !owner_ends || !scratch || uintptr_t(scratch) % alignof(uint32_t)) {
        return int(cudaErrorInvalidValue);
    }
    const auto& args = *input;
    if (args.world != 2 || args.owner >= args.world || args.shards != 1 || args.degree ||
        args.rank_layout != mgbfs_bitmap_weighted_rank_interval || args.domain < 2 ||
        !args.owner_rows || args.owner_rows >= args.domain || args.owner_map || !args.parents ||
        args.parents > args.queue_capacity || args.parents > max_output_rows ||
        args.parents > kCsrPartitionTileRows || !args.parent_locals || !args.counts ||
        !args.error || !args.output) {
        return int(cudaErrorInvalidValue);
    }
    const uint32_t blocks = (args.parents + kCsrPartitionThreads - 1) / kCsrPartitionThreads;
    if (scratch_bytes < size_t(blocks) * sizeof(uint32_t)) return int(cudaErrorInvalidValue);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    auto* zero_offsets = static_cast<uint32_t*>(scratch);
    csr_binary_histogram<<<blocks, kCsrPartitionThreads, 0, cuda_stream>>>(args, owner_ends, zero_offsets);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return int(status);
    csr_binary_scan<<<1, kCsrPartitionScanThreads, 0, cuda_stream>>>(args, blocks, zero_offsets);
    status = cudaGetLastError();
    if (status != cudaSuccess) return int(status);
    csr_binary_scatter<<<blocks, kCsrPartitionThreads, 0, cuda_stream>>>(args, owner_ends, zero_offsets);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_segmented_compact_csr_layer_prefilter_v1(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends,
    unsigned long long* cache, uint32_t cache_slots, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream) {
    if (!input || !owner_ends || input->degree || !cache || uintptr_t(cache) % alignof(uint64_t) ||
        cache_slots < 4 || (cache_slots & (cache_slots - 1)))
        return int(cudaErrorInvalidValue);
    return launch_dense_rank_route<true>(*input, 1, scratch, scratch_bytes, max_output_rows,
        stream, [&](cudaStream_t route_stream, uint32_t* keys,
                    uint32_t* origins, uint64_t* ids) {
            return launch_preparer(dense_prepare_preexpanded_ranks<true>, input->parents, [&](const EndpointLaunchV1& shape) {
                dense_prepare_preexpanded_ranks<true><<<shape.blocks, shape.threads, 0, route_stream>>>(
                    *input, owner_ends, keys, origins, ids, cache, cache_slots - 1);
            });
        }, {0, nullptr, true});
}

extern "C" int mgbfs_segmented_compact_csr_filtered_partition_v1(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends,
    unsigned long long* cache, uint32_t cache_slots, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream) {
    if (!input || !owner_ends || !cache || uintptr_t(cache) % alignof(uint64_t) ||
        cache_slots < 4 || (cache_slots & (cache_slots - 1)) ||
        !scratch || uintptr_t(scratch) % alignof(uint64_t))
        return int(cudaErrorInvalidValue);
    const auto& args = *input;
    if (args.world != 2 || args.owner >= args.world || args.shards != 1 || args.degree ||
        args.rank_layout != mgbfs_bitmap_weighted_rank_interval || args.domain < 2 ||
        !args.owner_rows || args.owner_rows >= args.domain || args.owner_map || !args.parents ||
        args.parents > args.queue_capacity || args.parents > max_output_rows ||
        args.parents > kCsrPartitionTileRows || !args.parent_locals || !args.counts ||
        !args.error || !args.output)
        return int(cudaErrorInvalidValue);
    const uint32_t blocks = (args.parents + kCsrPartitionThreads - 1) / kCsrPartitionThreads;
    // The existing prefiltered radix workspace admits these block counts and classes.
    const size_t count_bytes = size_t(blocks) * sizeof(uint64_t);
    if (scratch_bytes < count_bytes + args.parents) return int(cudaErrorInvalidValue);
    auto* offsets = static_cast<uint64_t*>(scratch);
    auto* classes = reinterpret_cast<uint8_t*>(offsets + blocks);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    csr_filtered_bin_histogram<<<blocks, kCsrPartitionThreads, 0, cuda_stream>>>(
        args, owner_ends, cache, cache_slots - 1, classes, offsets);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return int(status);
    csr_filtered_bin_scan<<<1, kCsrPartitionScanThreads, 0, cuda_stream>>>(args, blocks, offsets);
    status = cudaGetLastError();
    if (status != cudaSuccess) return int(status);
    csr_filtered_bin_scatter<<<blocks, kCsrPartitionThreads, 0, cuda_stream>>>(
        args, classes, offsets);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_segmented_compact_preexpanded_local_rank_v1(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends, void*, size_t,
    uint32_t max_output_rows, void* stream) {
    if (!input || !owner_ends) return int(cudaErrorInvalidValue);
    const auto& args = *input;
    if (args.world != 1 || args.owner != 0 || args.shards != 1 || args.degree ||
        args.rank_layout != mgbfs_bitmap_weighted_rank_interval || !args.domain ||
        args.domain != args.owner_rows || args.owner_map || !args.parents ||
        args.parents > args.queue_capacity || args.parents > max_output_rows ||
        args.parents >= 0x80000000u || !args.parent_locals || !args.counts || !args.error ||
        !args.output)
        return int(cudaErrorInvalidValue);
    return int(launch_preparer(dense_stage_local_preexpanded_ranks, args.parents,
        [&](const EndpointLaunchV1& shape) {
            dense_stage_local_preexpanded_ranks<<<shape.blocks, shape.threads, 0, static_cast<cudaStream_t>(stream)>>>(
                args, owner_ends);
        }));
}

extern "C" int mgbfs_segmented_compact_adjacent_weighted_rank_v1(
    const DenseAdjacentRankArgs* input, const uint64_t* owner_ends, void* scratch,
    size_t scratch_bytes, uint32_t max_output_rows, void* stream) {
    if (!input || !owner_ends || input->degree < 2 || input->degree > 16 ||
        input->domain != mgbfs_bitmap_order_domain(input->degree))
        return int(cudaErrorInvalidValue);
    return launch_dense_rank_route<true>(*input, input->degree - 1, scratch, scratch_bytes,
        max_output_rows, stream, [&](cudaStream_t route_stream,
                                    uint32_t* keys, uint32_t* origins, uint64_t* ids) {
            return launch_adjacent_prepare<2, false, true>(
                *input, route_stream, keys, origins, ids, owner_ends);
        });
}

extern "C" int mgbfs_segmented_compact_ordinal_weighted_rank_v1(
    const DenseAdjacentRankArgs* input, const uint32_t* permutations, uint32_t generators,
    const uint64_t* owner_ends, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream) {
    if (!input || !permutations || !owner_ends || input->degree < 2 || input->degree > 16 ||
        input->domain != mgbfs_bitmap_order_domain(input->degree))
        return int(cudaErrorInvalidValue);
    return launch_dense_rank_route<true>(*input, generators, scratch, scratch_bytes,
        max_output_rows, stream, [&](cudaStream_t route_stream,
                                    uint32_t* keys, uint32_t* origins, uint64_t* ids) {
            return launch_ordinal_prepare(
                *input, permutations, generators, owner_ends, route_stream, keys, origins, ids);
        });
}

extern "C" int mgbfs_segmented_compact_rotation_weighted_rank_v1(
    const DenseAdjacentRankArgs* input, const uint32_t* program, uint32_t generators,
    uint32_t even_domain, const uint64_t* owner_ends, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream) {
    if (!input || !program || !owner_ends || input->degree < 3 || input->degree > kRotationRankMaxDegree ||
        even_domain > 1 || (even_domain && input->degree % 2 == 0) ||
        input->domain != (mgbfs_bitmap_order_domain(input->degree) >> even_domain))
        return int(cudaErrorInvalidValue);
    return launch_dense_rank_route<true>(*input, generators, scratch, scratch_bytes,
        max_output_rows, stream, [&](cudaStream_t route_stream,
                                    uint32_t* keys, uint32_t* origins, uint64_t* ids) {
            return launch_rotation_prepare(
                *input, program, generators, even_domain != 0, owner_ends, route_stream, keys, origins, ids);
        });
}

extern "C" int mgbfs_segmented_compact_rotation_rank_max_degree_v1() {
    return kRotationRankMaxDegree;
}

extern "C" int mgbfs_segmented_compact_rotation_multiset_rank_route_v1(
    const DenseAdjacentRankArgs* input, const uint32_t* program, uint32_t generators,
    const uint32_t* tail_counts, uint32_t tail_symbols, const uint64_t* owner_ends,
    void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream) {
    if (!input || !program || !tail_counts || !owner_ends || input->degree < 3 ||
        input->degree > kRotationRankMaxDegree || !tail_symbols || tail_symbols >= input->degree - 1 ||
        input->domain < input->degree || input->domain % input->degree ||
        input->domain > mgbfs_bitmap_order_domain(input->degree) / 2)
        return int(cudaErrorInvalidValue);
    return launch_dense_rank_route<true>(*input, generators, scratch, scratch_bytes,
        max_output_rows, stream, [&](cudaStream_t route_stream,
                                    uint32_t* keys, uint32_t* origins, uint64_t* ids) {
            return launch_rotation_prepare<3, true>(
                *input, program, generators, false, owner_ends, route_stream, keys, origins, ids,
                tail_counts, tail_symbols);
        });
}

extern "C" int mgbfs_segmented_compact_rotation_multiset_rank_max_degree_v1() {
    return kRotationRankMaxDegree;
}

extern "C" int mgbfs_dense_bitmap_mixed_rank_interval_abi_v1() { return 1; }

extern "C" int mgbfs_segmented_dense_prefilter_scratch_v1(uint32_t children, uint32_t buckets,
                                                        size_t* bytes) {
    if (!bytes) return int(cudaErrorInvalidValue);
    BatchWorkspace workspace{};
    const auto status = layout(children, buckets, &workspace, false, true);
    if (status == cudaSuccess) *bytes = workspace.total;
    return int(status);
}

extern "C" int mgbfs_segmented_dense_prefilter_scratch_v2(uint32_t children, uint32_t buckets,
                                                        size_t* bytes) {
    const int status = mgbfs_segmented_dense_prefilter_scratch_v1(children, buckets, bytes);
    if (status != int(cudaSuccess)) return status;
    BatchWorkspace workspace{};
    const auto unfiltered = layout(children, buckets, &workspace, false, false);
    if (unfiltered == cudaSuccess && workspace.total > *bytes) *bytes = workspace.total;
    return int(unfiltered);
}

struct DenseRankPrefilterArgs {
    DenseProductRankArgs route;
    uint32_t action, source;
    uint32_t* removed;
};
static_assert(sizeof(DenseRankPrefilterArgs) == 120);

static int dispatch_rank_prefilter(
    const DenseRankPrefilterArgs* input, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream, uint32_t* removed_by_peer) {
    if (!input || !input->removed || input->source >= input->route.base.world)
        return int(cudaErrorInvalidValue);
    if (removed_by_peer) {
        auto status = cudaMemsetAsync(removed_by_peer, 0,
            size_t(input->route.base.world)*sizeof(uint32_t), static_cast<cudaStream_t>(stream));
        if (status != cudaSuccess) return int(status);
    }
    const DenseRoutePrefilter prefilter{input->source, input->removed, false, removed_by_peer};
    const auto& route = input->route;
    switch (input->action) {
        case 0: return route_dense_adjacent<false>(&route.base, scratch, scratch_bytes, max_output_rows, stream, prefilter);
        case 1: return route_dense_adjacent<true>(&route.base, scratch, scratch_bytes, max_output_rows, stream, prefilter);
        case 2: return route_dense_product<false>(&route, scratch, scratch_bytes, max_output_rows, stream, prefilter);
        case 3: return route_dense_product<true>(&route, scratch, scratch_bytes, max_output_rows, stream, prefilter);
        default: return int(cudaErrorInvalidValue);
    }
}

extern "C" int mgbfs_segmented_compact_rank_prefilter_v1(
    const DenseRankPrefilterArgs* input, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream) {
    return dispatch_rank_prefilter(input,scratch,scratch_bytes,max_output_rows,stream,nullptr);
}

struct DenseRankPrefilterArgsV2 {
    DenseRankPrefilterArgs base;
    uint32_t* removed_by_peer;
};
static_assert(sizeof(DenseRankPrefilterArgsV2) == 128);

extern "C" int mgbfs_segmented_compact_rank_prefilter_v2(
    const DenseRankPrefilterArgsV2* input, void* scratch, size_t scratch_bytes,
    uint32_t max_output_rows, void* stream) {
    if (!input || !input->removed_by_peer || input->base.route.base.world < 3 ||
        input->base.route.base.world > 128)
        return int(cudaErrorInvalidValue);
    return dispatch_rank_prefilter(&input->base,scratch,scratch_bytes,
        max_output_rows,stream,input->removed_by_peer);
}

namespace {

template<class Wire, bool Decode>
__global__ void dense_rank_packet(uint32_t rows, uint32_t world, uint32_t owner,
                                  uint64_t owner_rows, GenericRouteRecord* records, Wire* wire) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        if constexpr (Decode) {
            const uint64_t local = wire[row];
            const uint64_t id = local < owner_rows ? local * world + owner : UINT64_MAX;
            records[row] = {id, 0, 0, 0, 0, 0};
        } else {
            wire[row] = Wire(records[row].hash / world);
        }
    }
}

template<bool Decode>
__global__ void dense_global_rank_packet(uint32_t rows, uint64_t domain,
                                         GenericRouteRecord* records, uint64_t* wire) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        if constexpr (Decode) {
            const uint64_t rank = wire[row];
            records[row] = {rank < domain ? rank : UINT64_MAX, 0, 0, 0, 0, 0};
        } else {
            wire[row] = records[row].hash;
        }
    }
}

template<class Wire, bool Decode>
cudaError_t launch_local_codec(uint32_t rows, uint32_t world, uint32_t owner,
                               uint64_t owner_rows, GenericRouteRecord* records,
                               void* payload, cudaStream_t stream) {
    return launch_preparer(dense_rank_packet<Wire, Decode>, rows, [&](const EndpointLaunchV1& shape) {
        dense_rank_packet<Wire, Decode><<<shape.blocks, shape.threads, 0, stream>>>(
            rows, world, owner, owner_rows, records, static_cast<Wire*>(payload));
    });
}

template<bool Decode>
cudaError_t launch_global_codec(uint32_t rows, uint64_t domain, GenericRouteRecord* records,
                                void* payload, cudaStream_t stream) {
    return launch_preparer(dense_global_rank_packet<Decode>, rows, [&](const EndpointLaunchV1& shape) {
        dense_global_rank_packet<Decode><<<shape.blocks, shape.threads, 0, stream>>>(
            rows, domain, records, static_cast<uint64_t*>(payload));
    });
}

}  // namespace

extern "C" int mgbfs_segmented_dense_rank_packet_v1(
    uint64_t domain, uint32_t world, uint32_t owner, uint32_t id_bytes, uint32_t rows,
    GenericRouteRecord* records, void* payload, uint32_t decode, void* opaque_stream) {
    if (!domain || !world || world > 128 || owner >= world || !records || !payload ||
        rows >= 0x7fffffffU || decode > 1 || (id_bytes != 4 && id_bytes != 8) ||
        (id_bytes == 4 && (domain - 1) / world > UINT32_MAX))
        return int(cudaErrorInvalidValue);
    if (!rows) return 0;
    const uint64_t owner_rows = owner < domain ? 1 + (domain - 1 - owner) / world : 0;
    const auto stream = static_cast<cudaStream_t>(opaque_stream);
    const auto launch = id_bytes == 4
        ? (decode ? launch_local_codec<uint32_t, true> : launch_local_codec<uint32_t, false>)
        : (decode ? launch_local_codec<uint64_t, true> : launch_local_codec<uint64_t, false>);
    return int(launch(rows, world, owner, owner_rows, records, payload, stream));
}

extern "C" int mgbfs_segmented_dense_global_rank_packet_v1(
    uint64_t domain, uint32_t world, uint32_t owner, uint32_t id_bytes, uint32_t rows,
    GenericRouteRecord* records, void* payload, uint32_t decode, void* opaque_stream) {
    if (!domain || world < 2 || world > 128 || owner >= world || id_bytes != 8 ||
        rows >= 0x7fffffffU || decode > 1 || !records || !payload)
        return int(cudaErrorInvalidValue);
    if (!rows) return 0;
    const auto stream = static_cast<cudaStream_t>(opaque_stream);
    const auto launch = decode ? launch_global_codec<true> : launch_global_codec<false>;
    return int(launch(rows, domain, records, payload, stream));
}

namespace {
/* Packed affine keys remain ordinary complete byte rows to all exact owners.
 * Only generation and extraction know this descriptor. Program publication is
 * stream ordered: validation -> ready -> immutable consumers -> retire. */
bool affine_packed_bytes(uint64_t count,size_t width){
 return count<=std::numeric_limits<size_t>::max()/width;
}
bool affine_packed_prime(uint32_t p){
 if(p<2)return false;
 if(!(p&1))return p==2;
 for(uint32_t divisor=3;uint64_t(divisor)*divisor<=p;divisor+=2)
  if(p%divisor==0)return false;
 return true;
}
bool affine_packed_shape(const MgbfsAffinePackedProgramV1& p){
 const bool sparse=mgbfs_affine_packed_sparse(&p),ideal=mgbfs_affine_packed_ideal(&p);
 const uint64_t uniform_bytes=mgbfs_affine_packed_key_bytes(p.rank,p.digit_bits);
 if((!sparse&&!ideal&&p.abi_version!=MGBFS_AFFINE_PACKED_ABI_V1)||p.struct_bytes!=sizeof(p)||p.prime<2||
    !p.generators||p.generators>=0x7fffffffU||!p.output_elements||p.rank>256||
    p.digit_bits!=mgbfs_affine_packed_digit_bits(p.prime)||
    (ideal?(!p.packed_bytes||p.packed_bytes>=uniform_bytes):uniform_bytes!=p.packed_bytes)||
    (sparse?p.transition_rows>uint64_t(p.generators)*p.rank:p.transition_rows!=uint64_t(p.generators)*p.rank)||
    p.transition_rows==UINT64_MAX||!p.transition_row_offsets||
    (p.transition_rows&&!p.transition_bias)||
    ((p.transition_nnz||sparse&&p.transition_rows)&&!p.transition_columns)||
    (p.transition_nnz&&!p.transition_coefficients)||
    (sparse&&p.transition_nnz>UINT64_MAX-p.transition_rows)||
    !p.decode_row_offsets||!p.decode_bias||!p.decode_table_offsets||!p.decode_table_lengths||
    (p.decode_nnz&&(!p.decode_columns||!p.decode_coefficients))||
    (p.decode_table_values&&!p.decode_tables))return false;
 return affine_packed_bytes(p.transition_rows+1+(sparse?uint64_t(p.generators)+1:0)+(ideal?uint64_t(p.rank)+1:0),sizeof(uint64_t))&&
  affine_packed_bytes(p.transition_rows,sizeof(uint32_t))&&
  affine_packed_bytes(p.transition_nnz+(sparse?p.transition_rows:0),sizeof(uint32_t))&&
  affine_packed_bytes(p.transition_nnz,sizeof(uint32_t))&&
  affine_packed_bytes(uint64_t(p.output_elements)+1,sizeof(uint64_t))&&
  affine_packed_bytes(p.decode_nnz,sizeof(uint32_t))&&
  affine_packed_bytes(p.decode_table_values,sizeof(int64_t));
}
uint32_t affine_packed_blocks(uint64_t count){
 return uint32_t(std::min((count+255)/256,UINT64_C(65535)));
}
__global__ void affine_packed_validate_program(MgbfsAffinePackedProgramV1 p,uint32_t* status){
 const uint64_t first=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
 const uint64_t step=uint64_t(blockDim.x)*gridDim.x;
 const bool sparse=mgbfs_affine_packed_sparse(&p),ideal=mgbfs_affine_packed_ideal(&p);
 const uint64_t* directory=mgbfs_affine_packed_offsets(&p);
 const uint64_t* offsets=directory+(sparse?uint64_t(p.generators)+1:0);
 const uint32_t* columns=(sparse&&p.transition_rows?p.transition_columns+p.transition_rows:p.transition_columns);
 if(ideal){
  for(uint64_t i=first;i<p.rank;i+=step){
   const uint32_t mod=mgbfs_affine_packed_digit_modulus(&p,uint32_t(i));
   const uint64_t a=mgbfs_affine_packed_bit_offset(&p,uint32_t(i)),b=mgbfs_affine_packed_bit_offset(&p,uint32_t(i+1));
   if(!mod||p.prime%mod||(!i&&a)||b!=a+mgbfs_affine_packed_digit_bits(mod))
    atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));
  }
  if(!first){
   const uint64_t b=mgbfs_affine_packed_bit_offset(&p,p.rank);
   if(uint32_t(p.transition_row_offsets[p.rank])||p.packed_bytes!=(b?(b+7)/8:1))
    atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));
  }
 }
 if(sparse)for(uint64_t g=first;g<p.generators;g+=step){
  const uint64_t lo=directory[g],hi=directory[g+1];
  if(lo>hi||hi>p.transition_rows||(!g&&lo)||(g+1==p.generators&&hi!=p.transition_rows)){
   atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));continue;
  }
  for(uint64_t j=lo;j<hi;++j)
   if(p.transition_columns[j]>=p.rank||(j>lo&&p.transition_columns[j-1]>=p.transition_columns[j]))
    atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));
 }
 for(uint64_t row=first;row<=p.transition_rows;row+=step){
  const uint64_t offset=offsets[row];
  if(offset>p.transition_nnz||(!row&&offset)||
     (row==p.transition_rows&&offset!=p.transition_nnz)||
     (row<p.transition_rows&&(offset>offsets[row+1]||p.transition_bias[row]>=p.prime||
        (sparse&&offset==offsets[row+1]&&!p.transition_bias[row])))){
   atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));continue;
  }
  if(ideal&&row<p.transition_rows){
   const uint32_t digit=sparse?p.transition_columns[row]:uint32_t(row%p.rank);
   if(digit>=p.rank||offsets[row+1]>p.transition_nnz){
    atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));continue;
   }
   const uint32_t mod=mgbfs_affine_packed_digit_modulus(&p,digit);
   if(!mod||p.transition_bias[row]>=mod)
    atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));
   else for(uint64_t j=offset;j<offsets[row+1];++j)
    if(p.transition_coefficients[j]>=mod)atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));
  }
 }
 for(uint64_t j=first;j<p.transition_nnz;j+=step)
  if(columns[j]>=p.rank||p.transition_coefficients[j]>=p.prime)
   atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));
 for(uint64_t row=first;row<=p.output_elements;row+=step){
  const uint64_t offset=p.decode_row_offsets[row];
  if(offset>p.decode_nnz||(!row&&offset)||(row==p.output_elements&&offset!=p.decode_nnz)||
     (row<p.output_elements&&(offset>p.decode_row_offsets[row+1]||p.decode_bias[row]>=p.prime)))
   atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));
  if(row<p.output_elements){
   const uint64_t table=p.decode_table_offsets[row];
   const uint32_t length=p.decode_table_lengths[row];
   if(table==UINT64_MAX?length!=0:(!length||length>p.prime||table>p.decode_table_values||uint64_t(length)>p.decode_table_values-table))
    atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));
  }
 }
 for(uint64_t j=first;j<p.decode_nnz;j+=step)
  if(p.decode_columns[j]>=p.rank||p.decode_coefficients[j]>=p.prime)
   atomicOr(status,uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));
}
__global__ void affine_packed_publish_program(uint32_t* status){
 if(!status[0])status[1]=MGBFS_AFFINE_PACKED_READY_V1;
}
__global__ void affine_packed_validate_keys(MgbfsAffinePackedProgramV1 program,
 const uint32_t* program_status,const uint8_t* input,uint64_t stride,uint64_t begin,
 uint32_t count,uint32_t* error){
 if(program_status[0]||program_status[1]!=MGBFS_AFFINE_PACKED_READY_V1){
  if(!blockIdx.x&&!threadIdx.x)atomicOr(error,uint32_t(MGBFS_AFFINE_PACKED_NOT_READY));
  return;
 }
 if(*error)return;
 for(uint64_t row=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;row<count;row+=uint64_t(blockDim.x)*gridDim.x)
  if(!mgbfs_affine_packed_program_key_is_canonical(&program,input,stride,begin+row))
   atomicOr(error,uint32_t(MGBFS_AFFINE_PACKED_BAD_KEY));
}
/* Fused existing canonical-key validation and exact parent-prefix
 * production. One thread owns one parent; every written prefix belongs
 * to that parent's pre-sort scratch column, and no final hash is stored
 * there. Prefix bytes are SoA across parents for coalesced stores. The ordinary same-stream prepare/read/sort lifetime is enough. */
__global__ void affine_packed_validate_prefix(MgbfsAffinePackedProgramV1 program,
 const uint32_t* program_status,const uint8_t* input,uint64_t stride,uint32_t count,
 uint32_t prefix_bytes,uint64_t seed,uint32_t* lo,uint32_t* hi,uint32_t* error){
 if(program_status[0]||program_status[1]!=MGBFS_AFFINE_PACKED_READY_V1){
  if(!blockIdx.x&&!threadIdx.x)atomicOr(error,uint32_t(MGBFS_AFFINE_PACKED_NOT_READY));
  return;
 }
 if(*error)return;
 for(uint64_t row=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;row<count;row+=uint64_t(blockDim.x)*gridDim.x){
  if(!mgbfs_affine_packed_program_key_is_canonical(&program,input,stride,row)){
   atomicOr(error,uint32_t(MGBFS_AFFINE_PACKED_BAD_KEY));continue;
  }
  uint64_t h=seed;
  for(uint32_t e=0;e<prefix_bytes;++e){
   h=mix64(h^uint64_t(input[uint64_t(e)*stride+row])^uint64_t(e));
   const uint64_t at=uint64_t(e)*count+row;
   lo[at]=uint32_t(h);hi[at]=uint32_t(h>>32);
  }
 }
}
__global__ void affine_packed_decode(MgbfsAffinePackedDecodeArgsV1 args){
 if(*args.error)return;
 const uint64_t total=uint64_t(args.count)*args.program.output_elements;
 for(uint64_t slot=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;slot<total;slot+=uint64_t(blockDim.x)*gridDim.x){
  const uint32_t element=uint32_t(slot/args.count),row=uint32_t(slot%args.count);
  int64_t value=0;
  if(!mgbfs_affine_packed_decode_element(&args.program,args.input,args.input_stride,
       args.input_begin+row,element,&value)){
   atomicOr(args.error,uint32_t(MGBFS_AFFINE_PACKED_BAD_OUTPUT));
  }else args.output[uint64_t(element)*args.output_stride+row]=value;
 }
}
bool affine_packed_span(uint64_t stride,uint32_t elements,size_t width){
 return !elements||stride<=std::numeric_limits<size_t>::max()/width/elements;
}
bool affine_packed_overlap(const void* a,size_t a_bytes,const void* b,size_t b_bytes){
 const auto x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
 if(x>UINTPTR_MAX-a_bytes||y>UINTPTR_MAX-b_bytes)return true;
 return x<y+b_bytes&&y<x+a_bytes;
}
}

extern "C" int mgbfs_segmented_affine_packed_abi_v1(void){return MGBFS_AFFINE_PACKED_ABI_V1;}
extern "C" int mgbfs_segmented_affine_packed_output_abi_v1(void){return MGBFS_AFFINE_PACKED_ABI_V1;}
extern "C" int mgbfs_segmented_affine_packed_sparse_rows_v2(void){return MGBFS_AFFINE_PACKED_SPARSE_ROWS_V2;}
extern "C" int mgbfs_segmented_affine_packed_ideal_v1(void){return 1;}

extern "C" int mgbfs_segmented_affine_packed_validate_v1(MgbfsAffinePackedProgramV1 program,
 uint32_t* status,void* opaque_stream){
 if(!affine_packed_prime(program.prime))return int(cudaErrorInvalidValue);
 return mgbfs_segmented_affine_packed_validate_residue_v1(program,status,opaque_stream);
}

// Row updates and decoding use modular sums/products only. The coordinate
// compiler proves closure before upload. Shape and device checks still apply.
extern "C" int mgbfs_segmented_affine_packed_validate_residue_v1(MgbfsAffinePackedProgramV1 program,
 uint32_t* status,void* opaque_stream){
 if(!status||!affine_packed_shape(program))return int(cudaErrorInvalidValue);
 const auto stream=static_cast<cudaStream_t>(opaque_stream);
 cudaError_t rc=cudaMemsetAsync(status,0,2*sizeof(uint32_t),stream);
 if(rc!=cudaSuccess)return int(rc);
 const uint64_t entries=std::max(std::max(program.transition_rows+1,program.transition_nnz),
  std::max(std::max(uint64_t(program.output_elements)+1,program.decode_nnz),
    std::max(mgbfs_affine_packed_sparse(&program)?uint64_t(program.generators):0,
      mgbfs_affine_packed_ideal(&program)?uint64_t(program.rank)+1:0)));
 affine_packed_validate_program<<<affine_packed_blocks(entries),256,0,stream>>>(program,status);
 if((rc=cudaGetLastError())!=cudaSuccess)return int(rc);
 affine_packed_publish_program<<<1,1,0,stream>>>(status);
 return int(cudaGetLastError());
}

template<bool Compact,bool Prefix=false>
static int affine_packed_route_v1(MgbfsAffinePackedRouteArgsV1 args,
 void* scratch,size_t scratch_bytes,uint32_t max_output_rows,void* opaque_stream,uint32_t prefix_bytes=0){
 const auto& p=args.program;
 const uint64_t children=uint64_t(args.count)*p.generators;
 const uint64_t output_rows=Compact?children:uint64_t(args.world)*args.shards*args.queue_capacity;
 if(!affine_packed_shape(p)||!args.program_status||!args.parents||!args.records||!args.counts||!args.error||
    args.reserved||args.inline_payload>1||(args.inline_payload&&p.packed_bytes>packed_route_max_elements)||
    (!args.inline_payload&&!args.payload)||!args.world||args.world>128||args.source>=args.world||
    !args.shards||args.shards>4096||!args.queue_capacity||args.hash_bits>64||
    args.count>args.parent_stride||args.parent_begin>UINT64_MAX-args.count||
    children>=0x7fffffffULL||children>max_output_rows||output_rows>max_output_rows||
    !affine_packed_span(args.parent_stride,p.packed_bytes,1)||
    !affine_packed_bytes(output_rows,sizeof(GenericRouteRecord))||
    !affine_packed_span(output_rows,p.packed_bytes,1))return int(cudaErrorInvalidValue);
 BatchWorkspace workspace{};
 cudaError_t rc=layout(uint32_t(children),args.world*args.shards,&workspace);
 if(rc!=cudaSuccess)return int(rc);
 if(children&&(!scratch||uintptr_t(scratch)%kAlignment||scratch_bytes<workspace.total))return int(cudaErrorInvalidValue);
 const auto stream=static_cast<cudaStream_t>(opaque_stream);
 uint32_t* lo=nullptr;uint32_t* hi=nullptr;
 if constexpr(Prefix){
  if(!prefix_bytes||prefix_bytes>p.packed_bytes||prefix_bytes>p.generators||
     !mgbfs_affine_packed_overlay_preferred(&p))return int(cudaErrorInvalidValue);
  if(children){
   auto* base=static_cast<char*>(scratch);
   lo=reinterpret_cast<uint32_t*>(base+workspace.keys_out);
   hi=reinterpret_cast<uint32_t*>(base+workspace.origins_out);
  }
 }
 if(args.count){
  if constexpr(Prefix)
   affine_packed_validate_prefix<<<affine_packed_blocks(args.count),256,0,stream>>>(
    p,args.program_status,args.parents,args.parent_stride,args.count,prefix_bytes,args.seed,lo,hi,args.error);
  else
   affine_packed_validate_keys<<<affine_packed_blocks(args.count),256,0,stream>>>(p,args.program_status,
    args.parents,args.parent_stride,0,args.count,args.error);
  if((rc=cudaGetLastError())!=cudaSuccess)return int(rc);
 }
 // The dense/uncertain path retains its original kernel and register
 // allocation. Both alternatives use the same identity, exact scatter,
 // scratch geometry and complete original label enumeration.
 const auto route=[&](auto action){
  if(args.inline_payload)return launch<uint8_t,false,true,true,Compact>(action,{},0,args.seed,args.hash_bits,
   args.world,args.source,args.shards,args.queue_capacity,args.parent_begin,args.owner_to_rank,args.owner_cuts,
   args.records,args.counts,args.error,args.payload,scratch,workspace,stream,0,0);
  return launch<uint8_t,false,false,true,Compact>(action,{},0,args.seed,args.hash_bits,
   args.world,args.source,args.shards,args.queue_capacity,args.parent_begin,args.owner_to_rank,args.owner_cuts,
   args.records,args.counts,args.error,args.payload,scratch,workspace,stream,0,0);
 };
 if constexpr(Prefix)
  return route(AffinePackedPrefixAction{{p.packed_bytes,p.generators,args.count,args.parent_stride,args.parents,p,args.error},lo,hi,prefix_bytes});
 else{
  if(mgbfs_affine_packed_overlay_preferred(&p))
   return route(AffinePackedOverlayAction{p.packed_bytes,p.generators,args.count,args.parent_stride,args.parents,p,args.error});
  return route(AffinePackedAction{p.packed_bytes,p.generators,args.count,args.parent_stride,args.parents,p,args.error});
 }
}

extern "C" int mgbfs_segmented_compact_affine_packed_route_v1(MgbfsAffinePackedRouteArgsV1 args,
 void* scratch,size_t scratch_bytes,uint32_t max_output_rows,void* opaque_stream){
 return affine_packed_route_v1<true>(args,scratch,scratch_bytes,max_output_rows,opaque_stream);
}
// Rectangular owner input uses queue_capacity as the byte-SoA stride.
// It is distinct from compact packets whose payload is strided by live rows.
extern "C" int mgbfs_segmented_padded_affine_packed_route_v1(MgbfsAffinePackedRouteArgsV1 args,
 void* scratch,size_t scratch_bytes,uint32_t max_output_rows,void* opaque_stream){
 return affine_packed_route_v1<false>(args,scratch,scratch_bytes,max_output_rows,opaque_stream);
}

extern "C" int mgbfs_segmented_compact_affine_packed_prefix_route_v1(MgbfsAffinePackedRouteArgsV1 args,
 void* scratch,size_t scratch_bytes,uint32_t max_output_rows,uint32_t prefix_bytes,void* opaque_stream){
 return affine_packed_route_v1<true,true>(args,scratch,scratch_bytes,max_output_rows,opaque_stream,prefix_bytes);
}
extern "C" int mgbfs_segmented_padded_affine_packed_prefix_route_v1(MgbfsAffinePackedRouteArgsV1 args,
 void* scratch,size_t scratch_bytes,uint32_t max_output_rows,uint32_t prefix_bytes,void* opaque_stream){
 return affine_packed_route_v1<false,true>(args,scratch,scratch_bytes,max_output_rows,opaque_stream,prefix_bytes);
}

extern "C" int mgbfs_segmented_affine_packed_decode_v1(MgbfsAffinePackedDecodeArgsV1 args,
 uint32_t max_output_rows,void* opaque_stream){
 const auto& p=args.program;
 if(!affine_packed_shape(p)||!args.program_status||!args.input||!args.output||!args.error||args.reserved||
    args.count>max_output_rows||args.input_begin>args.input_stride||args.count>args.input_stride-args.input_begin||
    args.count>args.output_stride||!affine_packed_span(args.input_stride,p.packed_bytes,1)||
    !affine_packed_span(args.output_stride,p.output_elements,sizeof(int64_t)))return int(cudaErrorInvalidValue);
 const size_t input_bytes=size_t(args.input_stride)*p.packed_bytes;
 const size_t output_bytes=size_t(args.output_stride)*p.output_elements*sizeof(int64_t);
 if(affine_packed_overlap(args.input,input_bytes,args.output,output_bytes))return int(cudaErrorInvalidValue);
 if(!args.count)return int(cudaSuccess);
 const auto stream=static_cast<cudaStream_t>(opaque_stream);
 affine_packed_validate_keys<<<affine_packed_blocks(args.count),256,0,stream>>>(p,args.program_status,
  args.input,args.input_stride,args.input_begin,args.count,args.error);
 cudaError_t rc=cudaGetLastError();if(rc!=cudaSuccess)return int(rc);
 affine_packed_decode<<<affine_packed_blocks(uint64_t(args.count)*p.output_elements),256,0,stream>>>(args);
 return int(cudaGetLastError());
}

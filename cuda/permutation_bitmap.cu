#include <cuda/atomic>
#include <cuda_runtime.h>
#include <cstdint>
#include "generic_route.h"
#include "generic_action.cuh"
#include "packed_route_record.cuh"
#include "segmented_incoming.cuh"
#include "permutation_bitmap.cuh"
#include "bitmap_owner_page.cuh"
#include "dense_bitmap_active.cuh"
#include "segmented_history.cuh"
#include "segmented_warp_route.cuh"
#include "segmented_packet_owner.cuh"

extern "C" uint32_t mgbfs_bitmap_orbit_domain_abi_version(){return 1;}

// Config is set once per GPU job (including reset to zero for cyclic jobs).
// Jobs in a native graph-session are serialized; no CUDA-state migration.
static __device__ __constant__ uint32_t bitmap_owner_page=0;
static __device__ __constant__ uint64_t bitmap_owner_boundary=0;
extern "C" int mgbfs_bitmap_batch_set_owner_page(uint32_t,uint64_t);
extern "C" int mgbfs_bitmap_set_owner_page(uint32_t page,uint64_t boundary){
 cudaError_t code=cudaMemcpyToSymbol(bitmap_owner_page,&page,sizeof(page));if(code!=cudaSuccess)return int(code);
 code=cudaMemcpyToSymbol(bitmap_owner_boundary,&boundary,sizeof(boundary));if(code!=cudaSuccess)return int(code);
 return mgbfs_bitmap_batch_set_owner_page(page,boundary);
}

// Rank is the exact state identifier; ownership is rank % world, and the
// bitmap index on that owner is rank / world. The map is a rank bijection.
template<class T,bool Packed,bool Grouped=false,bool Immutable=false>
__global__ void bitmap_route(ActionT<T> action,BitmapDeviceDomain domain,uint32_t world,uint32_t source,
 uint32_t shards,uint32_t capacity,uint64_t begin,const uint32_t* map,
 GenericRouteRecord* output,uint32_t* counts,uint32_t* error,uint32_t layout_page,uint64_t layout_boundary){
 uint32_t children=action.count*action.generators;
 for(uint32_t child=blockIdx.x*blockDim.x+threadIdx.x;child<children;child+=blockDim.x*gridDim.x){
  uint64_t id=0;if(!bitmap_rank(domain,action,child,&id)){atomicOr(error,8u);continue;}
  if constexpr(Immutable)id=mgbfs_bitmap_permute_owner_id(id,world,layout_page,layout_boundary);
  else id=mgbfs_bitmap_permute_owner_id(id,world,bitmap_owner_page,bitmap_owner_boundary);
  uint32_t owner=uint32_t(id%world),target=map?map[owner]:owner;
  if(target>=world){atomicOr(error,2u);continue;}
  uint32_t shard=(uint64_t(uint32_t(mix64(id)))*shards)>>32;
  uint32_t queue=target*shards+shard,row;
  if constexpr(Grouped)row=mgbfs_warp_route_reserve(counts,queue);else row=atomicAdd(counts+queue,1u);
  if(row>=capacity){atomicOr(error,1u);continue;}
  if constexpr(Packed){
   output[uint64_t(queue)*capacity+row]=pack_route_state(action,child,id);
  }else output[uint64_t(queue)*capacity+row]={id,begin+child/action.generators,source,child%action.generators,shard,0};
 }
}
template<class T,bool Packed,bool Grouped=false,bool Immutable=false>
int launch_route(BitmapDeviceDomain domain,uint32_t elements,uint32_t generators,const T* parents,uint32_t count,uint64_t stride,
 const uint32_t* permutations,uint32_t world,uint32_t source,uint32_t shards,uint32_t capacity,uint64_t begin,
 const uint32_t* map,GenericRouteRecord* output,uint32_t* counts,uint32_t* error,void* stream,uint32_t layout_page,uint64_t layout_boundary){
 if constexpr(Immutable){
  if((!layout_page&&layout_boundary)||(layout_page&&((layout_page&(layout_page-1))||layout_page>(1u<<20)||!world||layout_boundary!=domain.total-domain.total%(uint64_t(layout_page)*world))))return int(cudaErrorInvalidValue);
 }
 if(!elements||elements!=domain.elements||!generators||!parents||count>stride||!permutations||
  !world||world>128||source>=world||!shards||shards>4096||!capacity||!output||!counts||!error||
  uint64_t(count)*generators>=0x7fffffffULL||begin>UINT64_MAX-count||(Packed&&elements>packed_route_max_elements))return int(cudaErrorInvalidValue);
 if(!count)return 0;
 ActionT<T> action{0,elements,elements,1,generators,count,stride,parents,permutations,nullptr,nullptr};
 uint64_t blocks=(uint64_t(count)*generators+255)/256;
 bitmap_route<T,Packed,Grouped,Immutable><<<uint32_t(blocks>65535?65535:blocks),256,0,static_cast<cudaStream_t>(stream)>>>(action,domain,world,source,shards,capacity,begin,map,output,counts,error,layout_page,layout_boundary);
 return int(cudaGetLastError());
}
extern "C" int mgbfs_bitmap_route(uint32_t state_bytes,BitmapDeviceDomain domain,uint32_t elements,uint32_t generators,const void* parents,
 uint32_t count,uint64_t stride,const uint32_t* permutations,uint32_t world,uint32_t source,uint32_t shards,uint32_t capacity,uint64_t begin,
 const uint32_t* map,GenericRouteRecord* output,uint32_t* counts,uint32_t* error,void* stream){
 if(state_bytes==1){
  if(elements<=packed_route_max_elements)return launch_route<uint8_t,true>(domain,elements,generators,static_cast<const uint8_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,0,0);
  return launch_route<uint8_t,false>(domain,elements,generators,static_cast<const uint8_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,0,0);
 }
 if(state_bytes==8)return launch_route<int64_t,false>(domain,elements,generators,static_cast<const int64_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,0,0);
 return int(cudaErrorInvalidValue);
}

extern "C" int mgbfs_bitmap_route_v2(uint32_t state_bytes,BitmapDeviceDomain domain,uint32_t elements,uint32_t generators,const void* parents,
 uint32_t count,uint64_t stride,const uint32_t* permutations,uint32_t world,uint32_t source,uint32_t shards,uint32_t capacity,uint64_t begin,
 const uint32_t* map,GenericRouteRecord* output,uint32_t* counts,uint32_t* error,void* stream,uint32_t layout_page,uint64_t layout_boundary){
 if(state_bytes==1){
  if(elements<=packed_route_max_elements)return launch_route<uint8_t,true,false,true>(domain,elements,generators,static_cast<const uint8_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,layout_page,layout_boundary);
  return launch_route<uint8_t,false,false,true>(domain,elements,generators,static_cast<const uint8_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,layout_page,layout_boundary);
 }
 if(state_bytes==8)return launch_route<int64_t,false,false,true>(domain,elements,generators,static_cast<const int64_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,layout_page,layout_boundary);
 return int(cudaErrorInvalidValue);
}

template<class T>
__global__ void bitmap_seed(const T* input,uint32_t elements,MgbfsSegment active,uint64_t* bits,uint64_t local,uint64_t* accepted){
 if(blockIdx.x||threadIdx.x)return;
 for(uint32_t e=0;e<elements;e++)static_cast<T*>(active.states)[uint64_t(e)*active.capacity*active.banks]=input[e];
 bits[local/64]|=1ull<<(local%64);*accepted=1;
}
extern "C" int mgbfs_bitmap_seed(uint32_t state_bytes,const void* input,uint32_t elements,MgbfsSegment active,uint64_t* bits,uint64_t local,uint64_t* accepted,void* stream){
 if(!input||!elements||!active.states||!(active.banks==2||active.banks==3)||!bits||!accepted)return int(cudaErrorInvalidValue);
 if(state_bytes==1)bitmap_seed<uint8_t><<<1,1,0,static_cast<cudaStream_t>(stream)>>>(static_cast<const uint8_t*>(input),elements,active,bits,local,accepted);
 else if(state_bytes==8)bitmap_seed<int64_t><<<1,1,0,static_cast<cudaStream_t>(stream)>>>(static_cast<const int64_t*>(input),elements,active,bits,local,accepted);
 else return int(cudaErrorInvalidValue);
 return int(cudaGetLastError());
}

// Winners keep their bit only after acquiring a state row. If no row exists,
// release the bit and put the original input in the bounded spill queue.
// All same-id inputs route to the same owner/shard, so one owner lane controls
// their spill lifetime. A fatal/capacity failure terminates the partial layer.
template<class T,class Input>
__global__ void bitmap_accept(Input in,uint32_t world,uint32_t owner,uint64_t total,uint64_t owner_len,
 uint64_t* bits,MgbfsSegment active,uint32_t bank,uint64_t* accepted,const uint32_t* selection,uint32_t selected,
 uint32_t* spill,uint32_t* spill_count,uint32_t* error,uint64_t* global_count,uint64_t global_limit){
 for(uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;i<selected;i+=blockDim.x*gridDim.x){
  uint32_t child=selection?selection[i]:in.child(i);if(!in.valid(child,error))continue;
  if(cuda::atomic_ref<uint32_t,cuda::thread_scope_device>(*error).load(cuda::memory_order_relaxed))return;
  uint64_t id=in.hash(child,0,64),local=id/world;
  if(id>=total||id%world!=owner||local>=owner_len){atomicOr(error,uint32_t(MGBFS_SEGMENTED_BAD_REFERENCE));continue;}
  if(mgbfs_dense_banks(active.banks) && !global_count){
   mgbfs_dense_monotone_claim(bits,static_cast<uint64_t*>(active.states),active.banks,local,accepted);
   continue;
  }
  auto* word=reinterpret_cast<unsigned long long*>(&bits[local/64]);unsigned long long mask=1ull<<(local%64);
  if(atomicOr(word,mask)&mask)continue;
  bool reserved=false;
  if(global_count){
   cuda::atomic_ref<uint64_t,cuda::thread_scope_device> n(*global_count);uint64_t v=n.load(cuda::memory_order_relaxed);
   while(v<global_limit)if(n.compare_exchange_weak(v,v+1,cuda::memory_order_acq_rel,cuda::memory_order_relaxed)){reserved=true;break;}
   if(!reserved){atomicAnd(word,~mask);atomicOr(error,uint32_t(MGBFS_SEGMENTED_CAPACITY_LIMIT));continue;}
  }
  if(mgbfs_dense_banks(active.banks)){
   mgbfs_dense_mark(static_cast<uint64_t*>(active.states),active.banks,local);
   const unsigned claimed=__activemask();
   if((threadIdx.x&31u)==unsigned(__ffs(int(claimed))-1))
    atomicAdd(reinterpret_cast<unsigned long long*>(accepted),__popc(claimed));
   continue;
  }
  cuda::atomic_ref<uint64_t,cuda::thread_scope_device> accepted_counter(*accepted);
  uint64_t row=accepted_counter.load(cuda::memory_order_relaxed);
  while(row<active.capacity&&!accepted_counter.compare_exchange_weak(row,row+1,cuda::memory_order_relaxed,cuda::memory_order_relaxed)){}
  if(row>=active.capacity){
   if(reserved){cuda::atomic_ref<uint64_t,cuda::thread_scope_device> n(*global_count);n.fetch_sub(1,cuda::memory_order_acq_rel);}
   spill[atomicAdd(spill_count,1u)]=child;atomicAnd(word,~mask);continue;
  }
  uint64_t stride=uint64_t(active.capacity)*active.banks,offset=uint64_t(bank)*active.capacity+row;
  auto* out=static_cast<T*>(active.states);
  for(uint32_t e=0;e<in.elements;e++)out[uint64_t(e)*stride+offset]=static_cast<T>(in.value(child,e));
 }
}

// One owner lane processes this shard. Within that lane, a warp combines
// claims to each bitmap word, reserves rows once, and keeps every unadmitted
// winning origin in spill until the caller has drained/retried the wave.
__device__ inline uint32_t mgbfs_bitmap_group_reserve(uint64_t* counter,uint64_t limit,uint32_t wanted,uint64_t* base){
 cuda::atomic_ref<uint64_t,cuda::thread_scope_device> total(*counter);
 uint64_t old=total.load(cuda::memory_order_relaxed);
 for(;;){
  if(old>=limit||wanted==0){*base=old;return 0;}
  uint64_t available=limit-old;
  uint32_t grant=available<uint64_t(wanted)?uint32_t(available):wanted;
  if(total.compare_exchange_weak(old,old+grant,cuda::memory_order_acq_rel,cuda::memory_order_relaxed)){*base=old;return grant;}
 }
}
template<class T,class Input>
__global__ void bitmap_accept_grouped(Input in,uint32_t world,uint32_t owner,uint64_t total,uint64_t owner_len,
 uint64_t* bits,MgbfsSegment active,uint32_t bank,uint64_t* accepted,const uint32_t* selection,uint32_t selected,
 uint32_t* spill,uint32_t* spill_count,uint32_t* error,uint64_t* global_count,uint64_t global_limit){
 for(uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;i<selected;i+=blockDim.x*gridDim.x){
  uint32_t child=selection?selection[i]:in.child(i);if(!in.valid(child,error))continue;
  if(cuda::atomic_ref<uint32_t,cuda::thread_scope_device>(*error).load(cuda::memory_order_relaxed)&~uint32_t(MGBFS_SEGMENTED_CAP_RETRY))return;
  uint64_t id=in.hash(child,0,64),local=id/world;
  if(id>=total||id%world!=owner||local>=owner_len){atomicOr(error,uint32_t(MGBFS_SEGMENTED_BAD_REFERENCE));continue;}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
  // Pascal lacks match_any. Claim one exact ID, then reserve its bounded
  // rank and frontier slots using the same retry semantics as the warp path.
  auto* word=reinterpret_cast<unsigned long long*>(&bits[local>>6]);
  const unsigned long long mask=1ull<<(local&63u);
  if(atomicOr(word,mask)&mask)continue;
  uint32_t rank_grant=1;
  if(global_count){
   uint64_t ignored=0;
   rank_grant=mgbfs_bitmap_group_reserve(global_count,global_limit,1,&ignored);
   if(!rank_grant)atomicOr(error,uint32_t(MGBFS_SEGMENTED_CAP_RETRY));
  }
  uint64_t row=0;
  const uint32_t grant=mgbfs_bitmap_group_reserve(accepted,active.capacity,rank_grant,&row);
  if(!grant){
   if(global_count&&rank_grant){
    cuda::atomic_ref<uint64_t,cuda::thread_scope_device> rank_count(*global_count);
    rank_count.fetch_sub(1,cuda::memory_order_acq_rel);
   }
   spill[atomicAdd(spill_count,1u)]=child;
   atomicAnd(word,~mask);
   continue;
  }
  const uint64_t stride=uint64_t(active.capacity)*active.banks,offset=uint64_t(bank)*active.capacity+row;
  auto* out=static_cast<T*>(active.states);
  for(uint32_t e=0;e<in.elements;e++)out[uint64_t(e)*stride+offset]=static_cast<T>(in.value(child,e));
#else
  const unsigned live=__activemask(),lane=threadIdx.x&31u;
  const unsigned same_word=__match_any_sync(live,local>>6);
  const unsigned same_id=__match_any_sync(live,local);
  const bool representative=lane==unsigned(__ffs(int(same_id))-1);
  unsigned long long mask=1ull<<(local&63u),merged=0;
  for(unsigned pending=same_word;pending;pending&=pending-1){
   int source=__ffs(int(pending))-1;
   merged|=__shfl_sync(same_word,mask,source);
  }
  const int leader=__ffs(int(same_word))-1;
  auto* word=reinterpret_cast<unsigned long long*>(&bits[local>>6]);
  unsigned long long old_word=0;
  if(int(lane)==leader)old_word=atomicOr(word,merged);
  old_word=__shfl_sync(same_word,old_word,leader);
  const bool winner=representative&&!(old_word&mask);
  const unsigned winners=__ballot_sync(live,winner);
  if(!winners)continue;
  const int winner_leader=__ffs(int(winners))-1;
  const unsigned before=(uint32_t(1)<<lane)-1u;
  const uint32_t ordinal=uint32_t(__popc(winners&before)),wanted=uint32_t(__popc(winners));
  uint64_t base=0;uint32_t grant=0;
  if(int(lane)==winner_leader){
   uint32_t rank_grant=wanted;
   if(global_count){uint64_t ignored=0;rank_grant=mgbfs_bitmap_group_reserve(global_count,global_limit,wanted,&ignored);if(rank_grant<wanted)atomicOr(error,uint32_t(MGBFS_SEGMENTED_CAP_RETRY));}
   grant=mgbfs_bitmap_group_reserve(accepted,active.capacity,rank_grant,&base);
   if(global_count&&rank_grant>grant){
    cuda::atomic_ref<uint64_t,cuda::thread_scope_device> rank_count(*global_count);
    rank_count.fetch_sub(uint64_t(rank_grant-grant),cuda::memory_order_acq_rel);
   }
  }
  base=__shfl_sync(live,base,winner_leader);grant=__shfl_sync(live,grant,winner_leader);
  const bool deferred=winner&&ordinal>=grant;
  const unsigned deferred_lanes=__ballot_sync(live,deferred);
  uint32_t spill_base=0;
  if(deferred_lanes){
   const int spill_leader=__ffs(int(deferred_lanes))-1;
   if(int(lane)==spill_leader)spill_base=atomicAdd(spill_count,uint32_t(__popc(deferred_lanes)));
   spill_base=__shfl_sync(live,spill_base,spill_leader);
  }
  if(deferred){
   spill[spill_base+uint32_t(__popc(deferred_lanes&before))]=child;
   atomicAnd(word,~mask);
  }else if(winner){
   uint64_t row=base+ordinal,stride=uint64_t(active.capacity)*active.banks,offset=uint64_t(bank)*active.capacity+row;
   auto* out=static_cast<T*>(active.states);
   for(uint32_t e=0;e<in.elements;e++)out[uint64_t(e)*stride+offset]=static_cast<T>(in.value(child,e));
  }
#endif
 }
}

template<class T,bool Packed,bool Grouped=false>
int launch_accept(uint32_t elements,const T* local,const T* remote,const GenericRouteRecord* lm,const GenericRouteRecord* rm,
 const uint32_t* lc,const uint32_t* rc,uint32_t rank,uint32_t world,uint32_t owner,uint64_t total,uint64_t owner_len,uint64_t* bits,
 uint32_t shard,uint32_t shards,uint32_t q,uint32_t visible,const uint32_t* selection,uint32_t selected,MgbfsSegment active,uint32_t bank,
 uint64_t* accepted,uint32_t* spill,uint32_t* spill_count,uint32_t* error,uint64_t* global_count,uint64_t limit,void* stream,
 uint32_t logical_world=0){
 if(!logical_world)logical_world=world;
 uint64_t bound=uint64_t(world)*q;
 if(!elements||(Packed&&elements>packed_route_max_elements)||!world||world>128||rank>=world||logical_world>128||owner>=logical_world||!total||!bits||!shards||shard>=shards||!q||
  bound>=0x80000000ULL||visible>q||selected>bound||(!selection&&selected!=uint64_t(world)*visible)||!lm||!rm||!lc||!rc||(!Packed&&(!local||!remote))||
  !active.states||!active.capacity||!accepted||!spill||!spill_count||!error)return int(cudaErrorInvalidValue);
 if(mgbfs_dense_banks(active.banks)){
  if(Grouped||bank>1)return int(cudaErrorInvalidValue);
 }else if(!(active.banks==2||active.banks==3)||active.capacity>(uint64_t(1)<<32)||bank>=active.banks){
  return int(cudaErrorInvalidValue);
 }
 if(!selected)return 0;
 MgbfsBoundedIncomingAction<T,Packed> in{{elements,uint32_t(bound),q,1,rank,world,shard,shards,local,remote,lm,rm,lc,rc,nullptr},visible};
 uint32_t blocks=(selected+255)/256;if(blocks>65535)blocks=65535;
 if constexpr(Grouped)bitmap_accept_grouped<T><<<blocks,256,0,static_cast<cudaStream_t>(stream)>>>(in,logical_world,owner,total,owner_len,bits,active,bank,accepted,selection,selected,spill,spill_count,error,global_count,limit);
 else bitmap_accept<T><<<blocks,256,0,static_cast<cudaStream_t>(stream)>>>(in,logical_world,owner,total,owner_len,bits,active,bank,accepted,selection,selected,spill,spill_count,error,global_count,limit);
 return int(cudaGetLastError());
}

template<class T,bool Packed,bool Grouped>
int launch_packet_owner(const MgbfsBitmapPacketOwnerArgs& a,void* stream){
 const auto* states=static_cast<const T*>(a.states);
 return launch_accept<T,Packed,Grouped>(a.elements,states,states,a.records,a.records,a.counts,a.counts,
  0,1,a.owner,a.total,a.owner_len,a.bits,0,1,a.capacity,a.visible,a.selection,a.selected,a.active,
  a.bank,a.accepted,a.spill,a.spill_count,a.error,a.global_count,a.limit,stream,a.world);
}
extern "C" int mgbfs_bitmap_accept_packet_v1(const MgbfsBitmapPacketOwnerArgs* args,uint32_t grouped,void* stream){
 if(!args||grouped>1)return int(cudaErrorInvalidValue);
 const auto& a=*args;
 if(!a.world||!a.shards||a.shard>=a.shards||a.raw_begin||a.packed>1)return int(cudaErrorInvalidValue);
 if(a.state_bytes==1&&a.packed)return grouped?launch_packet_owner<uint8_t,true,true>(a,stream):launch_packet_owner<uint8_t,true,false>(a,stream);
 if(a.state_bytes==1)return grouped?launch_packet_owner<uint8_t,false,true>(a,stream):launch_packet_owner<uint8_t,false,false>(a,stream);
 if(a.state_bytes==8&&!a.packed)return grouped?launch_packet_owner<int64_t,false,true>(a,stream):launch_packet_owner<int64_t,false,false>(a,stream);
 return int(cudaErrorInvalidValue);
}

namespace {

using WeightedBitmapInput = MgbfsBoundedIncomingAction<uint8_t, false>;

// Weighted and color kernels consume route IDs only. The original physical
// width can be a wide i64 affine/matrix state, as in dense_bitmap extraction.
inline bool valid_rank_packet_shape(const MgbfsBitmapPacketOwnerArgs& a) {
    return a.elements && ((a.state_bytes == 8 && a.elements <= 256) ||
                          (a.state_bytes == 1 && a.elements <= 64));
}

__global__ void accept_weighted_bitmap_packet(
    WeightedBitmapInput input, uint64_t owner_begin, uint64_t owner_len,
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t* accepted,
    const uint32_t* selection, uint32_t selected, uint32_t* error) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < selected;
         i += blockDim.x * gridDim.x) {
        const uint32_t child = selection ? selection[i] : i;
        if (!input.valid(child, error)) continue;
        if (cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*error).load(cuda::memory_order_relaxed))
            return;
        const uint64_t rank = input.route(child).hash;
        if (rank < owner_begin || rank - owner_begin >= owner_len) {
            atomicOr(error, uint32_t(MGBFS_SEGMENTED_BAD_REFERENCE));
            continue;
        }
        mgbfs_dense_monotone_claim(visited, frontier, banks, rank - owner_begin, accepted);
    }
}

}  // namespace

extern "C" int mgbfs_bitmap_accept_weighted_packet_v1(
    const MgbfsBitmapPacketOwnerArgs* args, uint32_t grouped, uint64_t owner_begin, void* stream) {
    if (!args || grouped) return int(cudaErrorInvalidValue);
    const auto& a = *args;
    if (!valid_rank_packet_shape(a) || a.packed ||
        a.world < 2 || a.world > 128 || a.owner >= a.world ||
        a.shards != 1 || a.shard || a.raw_begin || a.bank > 1 || a.global_count || a.limit ||
        !a.owner_len || owner_begin >= a.total || a.owner_len > a.total - owner_begin ||
        (a.owner == 0) != (owner_begin == 0) ||
        (a.owner == a.world - 1) != (a.owner_len == a.total - owner_begin) ||
        !a.capacity || a.capacity >= 0x80000000u || a.visible > a.capacity || a.selected > a.capacity ||
        (!a.selection && a.selected != a.visible) || !a.records || !a.counts ||
        !a.bits || !a.active.states || !mgbfs_dense_banks(a.active.banks) ||
        a.active.capacity != a.owner_len || !a.accepted || !a.error)
        return int(cudaErrorInvalidValue);
    if (!a.selected) return 0;
    const WeightedBitmapInput input{{
        a.elements, a.capacity, a.capacity, 1, 0, 1, 0, 1,
        nullptr, nullptr, a.records, a.records, a.counts, a.counts, nullptr,
    }, a.visible};
    uint32_t blocks = (a.selected + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    accept_weighted_bitmap_packet<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        input, owner_begin, a.owner_len, a.bits, static_cast<uint64_t*>(a.active.states),
        a.active.banks, a.accepted, a.selection, a.selected, a.error);
    return int(cudaGetLastError());
}

namespace {

using ColorPacketInput = MgbfsBoundedIncomingAction<uint8_t, false>;

__global__ void accept_color_packet(ColorPacketInput input, uint32_t world, uint32_t owner,
                                    uint64_t total, uint64_t owner_len, uint64_t* colors,
                                    uint32_t bank, uint64_t* accepted, const uint32_t* selection,
                                    uint32_t selected, uint32_t* error) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < selected;
         i += blockDim.x * gridDim.x) {
        const uint32_t child = selection ? selection[i] : i;
        if (!input.valid(child, error)) continue;
        if (cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*error).load(cuda::memory_order_relaxed))
            return;

        const uint64_t id = input.route(child).hash;
        const uint64_t local = id / world;
        if (id >= total || id % world != owner || local >= owner_len) {
            atomicOr(error, uint32_t(MGBFS_SEGMENTED_BAD_REFERENCE));
            continue;
        }

        const uint32_t shift = 2 * (local % 32);
        const uint64_t pair = uint64_t{3} << shift;
        const uint64_t color = uint64_t{1} << (shift + bank);
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device> word(colors[local / 32]);
        uint64_t previous = word.load(cuda::memory_order_relaxed);
        bool claimed = false;
        // A failed CAS can reflect a different position in this word. Retry
        // only while this position itself is still unseen.
        while (!(previous & pair)) {
            if (word.compare_exchange_weak(previous, previous | color, cuda::memory_order_relaxed)) {
                claimed = true;
                break;
            }
        }
        if (!claimed) continue;

        const unsigned winners = __activemask();
        if ((threadIdx.x & 31u) == unsigned(__ffs(int(winners)) - 1))
            atomicAdd(reinterpret_cast<unsigned long long*>(accepted), __popc(winners));
    }
}

}  // namespace

extern "C" int mgbfs_bitmap_accept_color_packet_v1(const MgbfsBitmapPacketOwnerArgs* args,
                                                  uint32_t grouped, void* stream) {
    if (!args || grouped) return int(cudaErrorInvalidValue);
    const auto& a = *args;
    if (!valid_rank_packet_shape(a)
        || a.packed > 1 || (a.packed && (a.state_bytes != 1 || a.elements > packed_route_max_elements))
        || !a.world || a.world > 128 || a.owner >= a.world || !a.total
        || a.shards != 1 || a.shard || a.raw_begin || a.bank > 1 || a.global_count || a.limit
        || !a.capacity || a.capacity >= 0x80000000u || a.visible > a.capacity || a.selected > a.capacity
        || (!a.selection && a.selected != a.visible) || !a.records || !a.counts
        || !a.active.states || a.active.banks || !a.active.capacity || a.active.capacity < a.owner_len
        || !a.accepted || !a.error)
        return int(cudaErrorInvalidValue);
    const uint64_t owner_len = a.owner < a.total ? 1 + (a.total - 1 - a.owner) / a.world : 0;
    if (a.owner_len != owner_len) return int(cudaErrorInvalidValue);
    if (!a.selected) return 0;

    // Both local and received packets have already been rebased to one
    // queue. The original owner is used only to validate the decoded rank.
    const ColorPacketInput input{{
        a.elements, a.capacity, a.capacity, 1, 0, 1, 0, 1,
        nullptr, nullptr, a.records, a.records, a.counts, a.counts, nullptr,
    }, a.visible};
    uint32_t blocks = (a.selected + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    accept_color_packet<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        input, a.world, a.owner, a.total, owner_len, static_cast<uint64_t*>(a.active.states),
        a.bank, a.accepted, a.selection, a.selected, a.error);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_bitmap_accept(uint32_t state_bytes,uint32_t packed,uint32_t elements,const void* local,const void* remote,
 const GenericRouteRecord* lm,const GenericRouteRecord* rm,const uint32_t* lc,const uint32_t* rc,uint32_t rank,uint32_t world,
 uint32_t owner,uint64_t total,uint64_t owner_len,uint64_t* bits,uint32_t shard,uint32_t shards,uint32_t q,uint32_t visible,
 const uint32_t* selection,uint32_t selected,MgbfsSegment active,uint32_t bank,uint64_t* accepted,uint32_t* spill,
 uint32_t* spill_count,uint32_t* error,uint64_t* global_count,uint64_t limit,void* stream){
 if(state_bytes==1&&packed)return launch_accept<uint8_t,true>(elements,static_cast<const uint8_t*>(local),static_cast<const uint8_t*>(remote),lm,rm,lc,rc,rank,world,owner,total,owner_len,bits,shard,shards,q,visible,selection,selected,active,bank,accepted,spill,spill_count,error,global_count,limit,stream);
 if(state_bytes==1)return launch_accept<uint8_t,false>(elements,static_cast<const uint8_t*>(local),static_cast<const uint8_t*>(remote),lm,rm,lc,rc,rank,world,owner,total,owner_len,bits,shard,shards,q,visible,selection,selected,active,bank,accepted,spill,spill_count,error,global_count,limit,stream);
 if(state_bytes==8&&!packed)return launch_accept<int64_t,false>(elements,static_cast<const int64_t*>(local),static_cast<const int64_t*>(remote),lm,rm,lc,rc,rank,world,owner,total,owner_len,bits,shard,shards,q,visible,selection,selected,active,bank,accepted,spill,spill_count,error,global_count,limit,stream);
 return int(cudaErrorInvalidValue);
}

extern "C" int mgbfs_bitmap_accept_grouped(uint32_t state_bytes,uint32_t packed,uint32_t elements,const void* local,const void* remote,
 const GenericRouteRecord* lm,const GenericRouteRecord* rm,const uint32_t* lc,const uint32_t* rc,uint32_t rank,uint32_t world,
 uint32_t owner,uint64_t total,uint64_t owner_len,uint64_t* bits,uint32_t shard,uint32_t shards,uint32_t q,uint32_t visible,
 const uint32_t* selection,uint32_t selected,MgbfsSegment active,uint32_t bank,uint64_t* accepted,uint32_t* spill,
 uint32_t* spill_count,uint32_t* error,uint64_t* global_count,uint64_t limit,void* stream){
 if(state_bytes==1&&packed)return launch_accept<uint8_t,true,true>(elements,static_cast<const uint8_t*>(local),static_cast<const uint8_t*>(remote),lm,rm,lc,rc,rank,world,owner,total,owner_len,bits,shard,shards,q,visible,selection,selected,active,bank,accepted,spill,spill_count,error,global_count,limit,stream);
 if(state_bytes==1)return launch_accept<uint8_t,false,true>(elements,static_cast<const uint8_t*>(local),static_cast<const uint8_t*>(remote),lm,rm,lc,rc,rank,world,owner,total,owner_len,bits,shard,shards,q,visible,selection,selected,active,bank,accepted,spill,spill_count,error,global_count,limit,stream);
 if(state_bytes==8&&!packed)return launch_accept<int64_t,false,true>(elements,static_cast<const int64_t*>(local),static_cast<const int64_t*>(remote),lm,rm,lc,rc,rank,world,owner,total,owner_len,bits,shard,shards,q,visible,selection,selected,active,bank,accepted,spill,spill_count,error,global_count,limit,stream);
 return int(cudaErrorInvalidValue);
}

// Explicit entry for the separately verified warp-grouped bitmap producer.
extern "C" int mgbfs_bitmap_route_grouped(uint32_t state_bytes,BitmapDeviceDomain domain,uint32_t elements,uint32_t generators,const void* parents,
 uint32_t count,uint64_t stride,const uint32_t* permutations,uint32_t world,uint32_t source,uint32_t shards,uint32_t capacity,uint64_t begin,
 const uint32_t* map,GenericRouteRecord* output,uint32_t* counts,uint32_t* error,void* stream){
 if(state_bytes==1){
  if(elements<=packed_route_max_elements)return launch_route<uint8_t,true,true>(domain,elements,generators,static_cast<const uint8_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,0,0);
  return launch_route<uint8_t,false,true>(domain,elements,generators,static_cast<const uint8_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,0,0);
 }
 if(state_bytes==8)return launch_route<int64_t,false,true>(domain,elements,generators,static_cast<const int64_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,0,0);
 return int(cudaErrorInvalidValue);
}

extern "C" int mgbfs_bitmap_route_grouped_v2(uint32_t state_bytes,BitmapDeviceDomain domain,uint32_t elements,uint32_t generators,const void* parents,
 uint32_t count,uint64_t stride,const uint32_t* permutations,uint32_t world,uint32_t source,uint32_t shards,uint32_t capacity,uint64_t begin,
 const uint32_t* map,GenericRouteRecord* output,uint32_t* counts,uint32_t* error,void* stream,uint32_t layout_page,uint64_t layout_boundary){
 if(state_bytes==1){
  if(elements<=packed_route_max_elements)return launch_route<uint8_t,true,true,true>(domain,elements,generators,static_cast<const uint8_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,layout_page,layout_boundary);
  return launch_route<uint8_t,false,true,true>(domain,elements,generators,static_cast<const uint8_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,layout_page,layout_boundary);
 }
 if(state_bytes==8)return launch_route<int64_t,false,true,true>(domain,elements,generators,static_cast<const int64_t*>(parents),count,stride,permutations,world,source,shards,capacity,begin,map,output,counts,error,stream,layout_page,layout_boundary);
 return int(cudaErrorInvalidValue);
}

// Strategy ABI covers grouped route and grouped owner symbols together.
extern "C" uint32_t mgbfs_segmented_strategy_abi_version(){return 1;}

extern "C" uint32_t mgbfs_bitmap_immutable_layout_abi_version(){return 1;}

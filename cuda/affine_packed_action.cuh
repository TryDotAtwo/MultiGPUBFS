#pragma once
#include "affine_packed.h"
#include "generic_action.cuh"
#include "packed_route_record.cuh"
#include <type_traits>

/* Lane -> one candidate, byte -> exact resident key. The existing bounded
 * Batch route owns sort/scatter and queue lifetimes; no new shared state or
 * queue is introduced. Each hash/scatter pass streams a canonical key,
 * evaluating each sparse digit row once when a byte boundary crosses it.
 * No materialized child vector or expanded scratch is needed. The bytewise
 * path is retained for geometries where digits never cross byte boundaries. */
template<bool Overlay>
struct AffinePackedActionT {
 uint32_t elements,generators,count;
 uint64_t stride;
 const uint8_t* parents;
 MgbfsAffinePackedProgramV1 program;
 const uint32_t* error;
 __device__ uint8_t value(uint32_t child,uint32_t element)const {
  if(*error)return 0;
  return mgbfs_affine_packed_transition_byte(&program,parents,stride,
   child/generators,child%generators,element);
 }
 __device__ MgbfsAffinePackedCursor cursor(uint32_t child)const {
  return mgbfs_affine_packed_cursor(&program,parents,stride,child/generators,child%generators);
 }
 __device__ MgbfsAffinePackedSparseCursor overlay(uint32_t child)const {
  return mgbfs_affine_packed_sparse_cursor(&program,parents,stride,child/generators,child%generators);
 }
 __device__ bool stream_preferred()const {
  return mgbfs_affine_packed_ideal(&program) || mgbfs_affine_packed_sparse(&program) || mgbfs_affine_packed_has_repeated_digits(&program);
 }
 __device__ uint64_t hash(uint32_t child,uint64_t seed,uint32_t bits)const {
  if(*error)return 0;
  uint64_t h=seed;
  if constexpr(Overlay){
   auto next=overlay(child);
   for(uint32_t e=0;e<elements;++e)h=mix64(h^uint64_t(mgbfs_affine_packed_sparse_cursor_next(&next))^uint64_t(e));
  }else if(stream_preferred()){
   auto next=cursor(child);
   for(uint32_t e=0;e<elements;++e)h=mix64(h^uint64_t(mgbfs_affine_packed_cursor_next(&next))^uint64_t(e));
  }else{
   for(uint32_t e=0;e<elements;++e)h=mix64(h^uint64_t(value(child,e))^uint64_t(e));
  }
  return finish_hash(h,bits);
 }
 __device__ GenericRouteRecord inline_record(uint32_t child,uint64_t identity)const {
  if(!stream_preferred())return pack_route_state(*this,child,identity);
  PackedRouteState packed;
  if constexpr(Overlay){
   auto next=overlay(child);
   for(uint32_t e=0;e<elements;++e)packed.append(e,mgbfs_affine_packed_sparse_cursor_next(&next));
  }else{
   auto next=cursor(child);
   for(uint32_t e=0;e<elements;++e)packed.append(e,mgbfs_affine_packed_cursor_next(&next));
  }
  return packed.record(identity);
 }
 __device__ void write_payload(uint32_t child,uint8_t* output,uint64_t output_stride)const {
  if constexpr(Overlay){
   auto next=overlay(child);
   for(uint32_t e=0;e<elements;++e)
    output[uint64_t(e)*output_stride]=mgbfs_affine_packed_sparse_cursor_next(&next);
  }else if(stream_preferred()){
   auto next=cursor(child);
   for(uint32_t e=0;e<elements;++e)
    output[uint64_t(e)*output_stride]=mgbfs_affine_packed_cursor_next(&next);
  }else{
   for(uint32_t e=0;e<elements;++e)output[uint64_t(e)*output_stride]=value(child,e);
  }
 }
};
using AffinePackedAction=AffinePackedActionT<false>;
using AffinePackedOverlayAction=AffinePackedActionT<true>;
/* Prefixes are written by the existing parent validation phase, then
 * consumed only by prepare before CUB overwrites the two output arrays.
 * Scatter deliberately inherits the full exact overlay, not hash state. */
struct AffinePackedPrefixAction : AffinePackedOverlayAction {
 const uint32_t* prefix_lo;
 const uint32_t* prefix_hi;
 uint32_t prefix_limit;
 __device__ uint64_t hash(uint32_t child,uint64_t seed,uint32_t bits)const {
  if(*error)return 0;
  const uint32_t parent=child/generators;
  auto next=overlay(child);
  // The existing overlay cursor already loaded the sparse directory and
  // first offset. Reuse it rather than reading the same program twice.
  const uint32_t byte=next.bit/8;
  const uint32_t first=byte<elements?byte:elements;
  if(first>prefix_limit){
   atomicOr(const_cast<uint32_t*>(error),uint32_t(MGBFS_AFFINE_PACKED_BAD_PROGRAM));
   return 0;
  }
  uint64_t h=seed;
  if(first){
   const uint64_t at=uint64_t(first-1)*count+parent;
   h=uint64_t(prefix_lo[at])|(uint64_t(prefix_hi[at])<<32);
  }
  if(first<elements){
   next.next_byte=first;
   for(uint32_t e=first;e<elements;++e)
    h=mix64(h^uint64_t(mgbfs_affine_packed_sparse_cursor_next(&next))^uint64_t(e));
  }
  return finish_hash(h,bits);
 }
};
template<class Action>
constexpr bool is_affine_packed_action=std::is_same_v<Action,AffinePackedAction>||
 std::is_same_v<Action,AffinePackedOverlayAction>||
 std::is_same_v<Action,AffinePackedPrefixAction>;

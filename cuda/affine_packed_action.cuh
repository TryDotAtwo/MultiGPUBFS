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
template<class Action>
constexpr bool is_affine_packed_action=std::is_same_v<Action,AffinePackedAction>||
 std::is_same_v<Action,AffinePackedOverlayAction>;

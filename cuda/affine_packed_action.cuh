#pragma once
#include "affine_packed.h"
#include "generic_action.cuh"

/* Lane -> one candidate, byte -> exact resident key. The existing bounded
 * Batch route owns sort/scatter and queue lifetimes; no new shared state or
 * queue is introduced. This minimal producer intentionally recomputes sparse
 * digit rows at hash/scatter rather than materializing an unbounded child
 * vector. A faster layout needs a matched measurement before promotion. */
struct AffinePackedAction {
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
 __device__ uint64_t hash(uint32_t child,uint64_t seed,uint32_t bits)const {
  if(*error)return 0;
  uint64_t h=seed;
  for(uint32_t e=0;e<elements;++e)h=mix64(h^uint64_t(value(child,e))^uint64_t(e));
  return finish_hash(h,bits);
 }
};

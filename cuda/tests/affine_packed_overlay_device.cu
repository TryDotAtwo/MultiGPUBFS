#include <cuda_runtime.h>
#include "affine_packed_action.cuh"
__global__ void current_hash(AffinePackedOverlayAction a,uint64_t* out,uint64_t seed){
 uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<a.count*a.generators)out[i]=a.hash(i,seed,64);
}
__global__ void previous_hash(AffinePackedAction a,uint64_t* out,uint64_t seed){
 uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=a.count*a.generators)return;
 uint64_t h=seed;
 if(*a.error){out[i]=0;return;}
 if(a.stream_preferred()){
   auto next=a.cursor(i);
   for(uint32_t e=0;e<a.elements;++e)h=mix64(h^uint64_t(mgbfs_affine_packed_cursor_next(&next))^uint64_t(e));
 }else{
   for(uint32_t e=0;e<a.elements;++e)h=mix64(h^uint64_t(a.value(i,e))^uint64_t(e));
 }
 out[i]=finish_hash(h,64);
}
__global__ void current_write(AffinePackedOverlayAction a,uint8_t* out,uint64_t stride){
 uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<a.count*a.generators)a.write_payload(i,out+i,stride);
}

#include <cuda_runtime.h>
#include "affine_packed_action.cuh"
__global__ void prefix_hash(AffinePackedPrefixAction a,uint64_t* out,uint64_t seed){
 uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<a.count*a.generators)out[i]=a.hash(i,seed,64);
}
__global__ void overlay_hash(AffinePackedOverlayAction a,uint64_t* out,uint64_t seed){
 uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<a.count*a.generators)out[i]=a.hash(i,seed,64);
}

#pragma once
// Included after the common affine coordinate decoder. Adapter3 stores exact
// sparse maps x=E*X and X=h+D*x, proved against GX by the host compiler.
// Aux: [version=1,physical_width,Ennz,Dnnz], h[width], E offsets[m+1],
// E pairs[index,value], D offsets[width+1], D pairs[index,value].
constexpr uint32_t bitmap_matrix_structural_aux_words = 4;
static_assert(sizeof(uint32_t) == 4, "Structural matrix metadata uses u32 words");
__device__ inline bool bitmap_matrix_structural_shape(const BitmapDeviceDomain& domain) {
 const uint32_t m=domain.counts[1],width=domain.elements;
 const uint32_t* aux=domain.counts+domain.counts[5];
 if(aux[0]!=1||aux[1]!=width||domain.counts[4]!=width||aux[2]>uint64_t(m)*width||aux[3]>uint64_t(m)*width)return false;
 const uint64_t words=bitmap_matrix_structural_aux_words+uint64_t(width)+(m+1)+2*uint64_t(aux[2])+(width+1)+2*uint64_t(aux[3]);
 if(words>65536)return false;
 const uint32_t* encode_offsets=aux+bitmap_matrix_structural_aux_words+width;
 const uint32_t* decode_offsets=encode_offsets+m+1+2*aux[2];
 return encode_offsets[0]==0&&encode_offsets[m]==aux[2]&&decode_offsets[0]==0&&decode_offsets[width]==aux[3];
}
template<class A>
__device__ inline bool bitmap_matrix_structural_coordinate(const BitmapDeviceDomain& domain,const A& a,uint32_t row,uint32_t column,uint32_t* value) {
 const uint32_t p=domain.counts[0],m=domain.counts[1],width=domain.elements;
 if(column>=m)return false;
 const uint32_t* aux=domain.counts+domain.counts[5];
 const uint32_t* offsets=aux+bitmap_matrix_structural_aux_words+width;
 const uint32_t* pairs=offsets+m+1;
 const uint32_t begin=offsets[column],end=offsets[column+1];
 if(begin>end||end>aux[2])return false;
 *value=0;
 for(uint32_t at=begin;at<end;++at){const uint32_t index=pairs[2*at],coefficient=pairs[2*at+1];if(index>=width||coefficient>=p)return false;const int64_t actual=a.value(row,index);if(actual<0||uint64_t(actual)>=p)return false;*value=bitmap_affine_addmul(*value,coefficient,uint32_t(actual),p);}
 return true;
}
__device__ inline bool bitmap_matrix_structural_physical_value(const BitmapDeviceDomain& domain,const uint32_t* digits,uint32_t column,uint32_t* value) {
 const uint32_t p=domain.counts[0],m=domain.counts[1],width=domain.elements;
 if(column>=width)return false;
 const uint32_t* aux=domain.counts+domain.counts[5];
 const uint32_t* constants=aux+bitmap_matrix_structural_aux_words;
 const uint32_t* offsets=constants+width+m+1+2*aux[2];
 const uint32_t* pairs=offsets+width+1;
 const uint32_t begin=offsets[column],end=offsets[column+1];
 if(begin>end||end>aux[3]||constants[column]>=p)return false;
 *value=constants[column];
 for(uint32_t at=begin;at<end;++at){const uint32_t index=pairs[2*at],coefficient=pairs[2*at+1];uint32_t ambient=0;if(index>=m||coefficient>=p||!bitmap_affine_coordinate(domain,digits,index,&ambient))return false;*value=bitmap_affine_addmul(*value,coefficient,ambient,p);}
 return true;
}

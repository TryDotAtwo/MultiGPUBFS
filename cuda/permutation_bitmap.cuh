#pragma once
#include <stdint.h>

// A descriptor is built from the validated host multiset. Symbols are sorted,
// counts are positive and sum to elements, and total is the exact multinomial.
struct BitmapDeviceDomain {
 const int64_t* symbols;
 const uint32_t* counts;
 uint32_t distinct;
 uint32_t elements;
 uint64_t total;
};

// Keep the new reduced affine scratch out of historical mixed-route inlining.
static __device__ __noinline__ uint64_t bitmap_affine_rank_move(
    const uint64_t* program, uint32_t move, uint64_t rank) {
    // Tagged exact affine program: [UINT64_MAX,p,r,G], then each original
    // generator's c[r], M[r*r]. Every output digit reads the original input;
    // integer carries must never couple field coordinates.
        const uint32_t p = uint32_t(program[1]), r = uint32_t(program[2]);
        if (p < 2 || p >= (1u << 31) || r > 64 || move >= program[3]) return UINT64_MAX;
        uint32_t digits[64];
        for (uint32_t i = 0; i < r; ++i) { digits[i] = uint32_t(rank % p); rank /= p; }
        if (rank) return UINT64_MAX;
        const uint64_t* delta = program + 4 + uint64_t(move) * (r + uint64_t(r) * r);
        const uint64_t* matrix = delta + r;
        uint64_t target = 0, stride = 1;
        for (uint32_t i = 0; i < r; ++i) {
            uint64_t value = delta[i];
            for (uint32_t j = 0; j < r; ++j) value = (value + matrix[uint64_t(i) * r + j] * digits[j]) % p;
            target += value * stride;
            if (i + 1 < r) stride *= p;
        }
        return target;
}
// Historical programs replace independent mixed-radix digits. A tagged affine
// program is evaluated separately and retains every original generator label.
static __device__ __noinline__ uint64_t bitmap_affine_binary_rank_move(
    const uint64_t* program, uint32_t move, uint64_t rank) {
    // [UINT64_MAX-1,r,G,absolute offsets[G+1]], then per original label
    // [bias,n,(dst,mask(M-I))*n]. Every parity reads the original source.
    const uint32_t r = uint32_t(program[1]), g = uint32_t(program[2]);
    if (r > 63 || move >= g || (rank >> r)) return UINT64_MAX;
    const uint64_t begin = program[3 + move], end = program[4 + move];
    if (begin < uint64_t(g) + 4 || end < begin + 2 || end > 8192) return UINT64_MAX;
    const uint64_t bias = program[begin], rows = program[begin + 1];
    if ((bias >> r) || rows > r || end - begin != 2 + rows * 2) return UINT64_MAX;
    uint64_t target = rank ^ bias;
    for (uint32_t i = 0; i < rows; ++i) {
        const uint64_t dst = program[begin + 2 + 2*i], mask = program[begin + 3 + 2*i];
        if (dst >= r || (mask >> r)) return UINT64_MAX;
        target ^= uint64_t(__popcll(rank & mask) & 1) << dst;
    }
    return target;
}
// Sparse GF(p) correction of the identity. The physical codec, rank digits,
// original label order and route/receive/archive paths are unchanged.
static __device__ __noinline__ uint64_t bitmap_affine_sparse_rank_move(
    const uint64_t* program, uint32_t move, uint64_t rank) {
    // [UINT64_MAX-2,p,r,G,offsets[G+1]], each absolute action span:
    // [nbias,(digit,c)*nbias,nrows,(dst,nnz,(src,(M-I)[dst,src])*nnz)*nrows].
    if (program[1] < 2 || program[1] >= (1ull << 31) || program[2] > 63
        || program[3] > 8187 || move >= program[3]) return UINT64_MAX;
    const uint32_t p = uint32_t(program[1]), r = uint32_t(program[2]);
    const uint64_t begin = program[4 + move], end = program[5 + move];
    if (begin < program[3] + 5 || end < begin + 2 || end > 8192) return UINT64_MAX;
    const uint64_t nbias = program[begin];
    if (nbias > r || end - begin < 2 + 2*nbias) return UINT64_MAX;
    const uint64_t bias_begin = begin + 1;
    uint64_t at = bias_begin + 2*nbias;
    const uint64_t nrows = program[at++];
    if (nrows > r) return UINT64_MAX;
    // One bounded source-digit array, as in the historical tagged helper.
    // No target vector, allocations, CPU readback, or new synchronization.
    uint32_t original[64];
    for (uint32_t i = 0; i < r; ++i) { original[i] = uint32_t(rank % p); rank /= p; }
    if (rank) return UINT64_MAX;
    uint64_t target = 0, stride = 1, bias = 0, row = 0;
    for (uint32_t i = 0; i < r; ++i) {
        uint64_t value = original[i];
        if (bias < nbias) {
            const uint64_t dst = program[bias_begin + 2*bias];
            const uint64_t delta = program[bias_begin + 2*bias + 1];
            if (dst < i || dst >= r || !delta || delta >= p) return UINT64_MAX;
            if (dst == i) { value = (value + delta) % p; ++bias; }
        }
        if (row < nrows) {
            if (end - at < 2) return UINT64_MAX;
            const uint64_t dst = program[at], count = program[at + 1];
            if (dst < i || dst >= r || !count || count > r
                || end - at - 2 < 2*count) return UINT64_MAX;
            if (dst == i) {
                at += 2;
                uint64_t previous = 0;
                for (uint64_t j = 0; j < count; ++j) {
                    const uint64_t src = program[at++], coefficient = program[at++];
                    if (src >= r || (j && src <= previous) || !coefficient || coefficient >= p)
                        return UINT64_MAX;
                    previous = src;
                    // Each product is <2^62 and value<p. Reduce every term;
                    // accumulating a long unbounded sum would overflow u64.
                    value = (value + coefficient * uint64_t(original[src])) % p;
                }
                ++row;
            }
        }
        // Host compilation proved p^r fits u64; every value is a field digit.
        target += value * stride;
        if (i + 1 < r) stride *= p;
    }
    return bias == nbias && row == nrows && at == end ? target : UINT64_MAX;
}
__device__ __forceinline__ uint64_t bitmap_mixed_rank_move(
    const uint64_t* program, uint32_t move, uint64_t rank) {
    if(program[0]==UINT64_MAX)return bitmap_affine_rank_move(program,move,rank);
    if(program[0]==UINT64_MAX-1)return bitmap_affine_binary_rank_move(program,move,rank);
    if(program[0]==UINT64_MAX-2)return bitmap_affine_sparse_rank_move(program,move,rank);
    uint64_t target = rank;
    for (uint64_t at = program[move]; at < program[move + 1]; at += 3) {
        const uint64_t stride = program[at];
        const uint64_t digit = (rank / stride) % program[at + 1];
        target = target - digit * stride + program[program[at + 2] + digit] * stride;
    }
    return target;
}

// Computes floor(ways * fraction / remaining) without overflowing uint64_t.
// The required fraction is <= remaining; the result is therefore <= ways.
__device__ __forceinline__ uint64_t bitmap_scale(uint64_t ways,uint32_t fraction,uint32_t remaining){
 return (ways/remaining)*fraction+((ways%remaining)*fraction)/remaining;
}

__device__ __forceinline__ uint32_t bitmap_symbol_ordinal(const BitmapDeviceDomain& domain,int64_t value){
 uint32_t low=0,high=domain.distinct;
 while(low<high){
  uint32_t mid=low+(high-low)/2;
  if(domain.symbols[mid]<value)low=mid+1;else high=mid;
 }
 return low<domain.distinct&&domain.symbols[low]==value?low:domain.distinct;
}

// With unique symbols the rank is a Lehmer code. A register bitmask counts
// lower unused symbols without the multiset scan or per-symbol division.
template<class A>
__device__ __forceinline__ bool bitmap_rank_distinct(const BitmapDeviceDomain& domain,const A& a,uint32_t row,uint64_t* out){
 uint32_t used=0;
 uint64_t rank=0,total=1;
 for(uint32_t e=0;e<domain.elements;e++){
  if(domain.counts[e]!=1)return false;
  const uint32_t ordinal=bitmap_symbol_ordinal(domain,a.value(row,e));
  if(ordinal==domain.distinct)return false;
  const uint32_t bit=uint32_t{1}<<ordinal;
  if(used&bit)return false;
  const uint32_t remaining=domain.elements-e;
  rank=rank*remaining+ordinal-uint32_t(__popc(used&(bit-1)));
  total*=remaining;
  used|=bit;
 }
 if(total!=domain.total)return false;
 *out=rank;
 return true;
}

// The accessor supplies a.value(row, element) in the original state order.
// Exactly one bijective 64-bit rank for each distinct multiset permutation.
// No hash identity assumption is used; invalid inputs return false.
template<class A>
__device__ bool bitmap_rank_component(const BitmapDeviceDomain& domain,const A& a,uint32_t row,uint64_t* out){
 if(!out||!domain.symbols||!domain.counts||!domain.distinct||domain.distinct>64||
    !domain.elements||domain.elements>64||!domain.total)return false;
 // A two-position orbit with distinct symbols contributes one exact bit.
 // Verify both symbols so malformed rows cannot alias a valid rank.
 if(domain.elements==2&&domain.distinct==2&&domain.total==2){
  const int64_t low=domain.symbols[0],high=domain.symbols[1];
  if(low>=high||domain.counts[0]!=1||domain.counts[1]!=1)return false;
  const int64_t first=a.value(row,0),second=a.value(row,1);
  if(first==low&&second==high){*out=0;return true;}
  if(first==high&&second==low){*out=1;return true;}
  return false;
 }
 // 20! is the largest distinct permutation domain representable in u64.
 if(domain.distinct==domain.elements&&domain.elements<=20)
  return bitmap_rank_distinct(domain,a,row,out);
 uint8_t counts[64];
 uint32_t sum=0;
 for(uint32_t i=0;i<domain.distinct;i++){
  uint32_t c=domain.counts[i];if(!c||c>64)return false;counts[i]=uint8_t(c);sum+=c;
 }
 if(sum!=domain.elements)return false;
 uint64_t ways=domain.total,rank=0;
 for(uint32_t e=0;e<domain.elements;e++){
  uint32_t low=bitmap_symbol_ordinal(domain,a.value(row,e));
  if(low==domain.distinct||counts[low]==0)return false;
  uint32_t less=0;for(uint32_t j=0;j<low;j++)less+=counts[j];
  uint32_t remaining=domain.elements-e;
  uint64_t delta=bitmap_scale(ways,less,remaining);
  if(delta>=domain.total||rank>domain.total-1-delta)return false;
  rank+=delta;
  ways=bitmap_scale(ways,counts[low],remaining);
  counts[low]--;
 }
 if(rank>=domain.total||ways!=1)return false;
 *out=rank;return true;
}


// Product-domain metadata is immutable for one BFS job. Components are
// positional orbits. The ordinary kind describes an exact multiset; the
// tagged kind describes certified cyclic phases of an original signed seed.
// Full-domain and ordinary product descriptors retain their binary layout.
struct BitmapComponentMetadata {
 uint32_t elements;
 uint32_t kind;
 uint32_t positions_offset;
 uint32_t symbols_offset;
 uint32_t counts_offset;
 uint32_t radix_low;
 uint32_t radix_high;
};
static_assert(sizeof(BitmapComponentMetadata)==7*sizeof(uint32_t),
              "Bitmap component metadata is exactly seven u32 words");
constexpr uint32_t bitmap_component_words=7;
constexpr uint32_t bitmap_cyclic_component_flag=0x80000000u;

// For the tagged kind, kind's low bits are the exact least seed period p.
// counts_offset is zero, radix is p, and symbols stores one physical-width
// seed in cyclic order rather than a sorted alphabet. Rust certifies the
// least period and that every original action is a shift in these coordinates.
__device__ __forceinline__ bool bitmap_cyclic_component_shape(
    uint32_t elements,uint32_t kind,uint64_t radix) {
 const uint32_t period=kind&~bitmap_cyclic_component_flag;
 return (kind&bitmap_cyclic_component_flag)&&elements&&elements<=64&&
        period&&period<=elements&&elements%period==0&&radix==period;
}

template<class A>
__device__ bool bitmap_rank_cyclic_component(const BitmapDeviceDomain& domain,
                                             const A& a,uint32_t row,uint64_t* out) {
 if(!out||!domain.symbols||!bitmap_cyclic_component_shape(domain.elements,domain.distinct,domain.total))
  return false;
 const uint32_t period=domain.distinct&~bitmap_cyclic_component_flag;
 for(uint32_t phase=0;phase<period;++phase){
  bool equal=true;
  for(uint32_t i=0;i<domain.elements;++i){
   const uint32_t shifted=i+phase;
   const uint32_t source=shifted<domain.elements?shifted:shifted-domain.elements;
   if(a.value(row,i)!=domain.symbols[source]){equal=false;break;}
  }
  if(equal){*out=phase;return true;}
 }
 return false;
}
template<class A> struct BitmapComponentAccessor {
 const A& source;
 const uint32_t* positions;
 __device__ __forceinline__ int64_t value(uint32_t row,uint32_t element) const {
  return source.value(row,positions[element]);
 }
};
// Header: original rank of the root, original domain, basis size, and
// descending GF(2) basis rows. The original codec metadata follows it.
constexpr uint32_t bitmap_xor_span_flag = 0x40000000u;
constexpr uint32_t bitmap_binary_matrix_flag = 0x20000000u;
constexpr uint32_t bitmap_prime_phase_span_flag = 0x08000000u;
constexpr uint32_t bitmap_affine_coordinates_flag = 0x04000000u;
constexpr uint32_t bitmap_affine_layout_flag = 0x02000000u;
__host__ __device__ inline bool bitmap_affine_domain(const BitmapDeviceDomain& domain) {
 return domain.distinct==bitmap_affine_coordinates_flag||domain.distinct==bitmap_affine_layout_flag;
}

__device__ inline uint64_t bitmap_span_word(const uint32_t* words) {
 return uint64_t(words[0]) | (uint64_t(words[1]) << 32);
}

// [p,m,r,adapter,k,aux_offset], origin[m], canonical pivots[r], basis[r*m].
// Layout ABI adds Q[r*r] before aux; basis is B'=B*Qinv and rank digits u=Qz.
// Adapter0: canonical physical residues. Adapter1: injective signed alphabet.
// Adapter2: m cyclic descriptors [length,positions_offset,seed_offset]; the
// first k signed symbols are the fixed physical seed. No quotient vertices.
// Adapter3: versioned sparse physical matrix projection/reconstruction.
__device__ inline bool bitmap_matrix_structural_shape(const BitmapDeviceDomain& domain);
__device__ inline bool bitmap_affine_shape(const BitmapDeviceDomain& domain) {
 if(!domain.counts||!domain.symbols||!domain.elements||domain.elements>256||!domain.total)return false;
 const uint32_t p=domain.counts[0],m=domain.counts[1],r=domain.counts[2],kind=domain.counts[3];
 if(p<2||p>=(1u<<31)||(!m&&kind!=3)||m>256||r>=64||r>m||kind>4||domain.counts[5]!=6+m+r+r*m+(domain.distinct==bitmap_affine_layout_flag?r*r:0))return false;
 if((kind<2&&m!=domain.elements)||(kind==1&&(!domain.counts[4]||domain.counts[4]>p))||(kind==2&&domain.counts[4]!=domain.elements))return false;
 if(kind==4&&(m!=domain.elements||m>64||r!=1||domain.counts[4]!=0||
             domain.distinct!=bitmap_affine_coordinates_flag))return false;
 if(kind==3&&!bitmap_matrix_structural_shape(domain))return false;
 uint64_t size=1;for(uint32_t i=0;i<r;++i){if(size>UINT64_MAX/p)return false;size*=p;}
 return size==domain.total;
}
__device__ inline uint32_t bitmap_affine_addmul(uint32_t sum,uint32_t a,uint32_t b,uint32_t p){return uint32_t((uint64_t(sum)+uint64_t(a)*b)%p);}
__device__ inline bool bitmap_affine_digits(const BitmapDeviceDomain& domain,uint64_t rank,uint32_t* digits){
 if(!bitmap_affine_shape(domain)||rank>=domain.total)return false;
 const uint32_t p=domain.counts[0],r=domain.counts[2];
 for(uint32_t i=0;i<r;++i){digits[i]=uint32_t(rank%p);rank/=p;}
 return rank==0;
}
__device__ inline bool bitmap_affine_coordinate(const BitmapDeviceDomain& domain,const uint32_t* digits,uint32_t column,uint32_t* value){
 const uint32_t p=domain.counts[0],m=domain.counts[1],r=domain.counts[2];
 const uint32_t* origin=domain.counts+6;const uint32_t* basis=origin+m+r;
 if(column>=m||origin[column]>=p)return false;*value=origin[column];
 for(uint32_t i=0;i<r;++i){const uint32_t coefficient=basis[i*m+column];if(coefficient>=p)return false;*value=bitmap_affine_addmul(*value,digits[i],coefficient,p);}
 if(domain.counts[3]==4){
  const uint32_t b=domain.counts[domain.counts[5]+column];
  if(b>=p)return false;
  // Reduce before multiplying by b. Each product is below 2^62.
  const uint64_t z=digits[0];
  *value=bitmap_affine_addmul(*value,b,uint32_t(z*(z+p-1)%p),p);
 }
 return true;
}
#include "bitmap_matrix_structural.cuh"
template<class A>
__device__ inline bool bitmap_affine_physical_coordinate(const BitmapDeviceDomain& domain,const A& a,uint32_t row,uint32_t column,uint32_t* value){
 const uint32_t p=domain.counts[0],kind=domain.counts[3],k=domain.counts[4];
 if(kind==3)return bitmap_matrix_structural_coordinate(domain,a,row,column,value);
 if(kind<2||kind==4){const int64_t symbol=a.value(row,column);if(kind!=1){if(symbol<0||uint64_t(symbol)>=p)return false;*value=uint32_t(symbol);return true;}uint32_t code=0;while(code<k&&domain.symbols[code]!=symbol)++code;if(code==k)return false;*value=code;return true;}
 const uint32_t* meta=domain.counts+domain.counts[5]+3*column;const uint32_t n=meta[0];
 for(uint32_t phase=0;phase<p;++phase){bool equal=true;for(uint32_t i=0;i<n;++i){const uint32_t position=domain.counts[meta[1]+i];if(position>=domain.elements)return false;if(a.value(row,position)!=domain.symbols[meta[2]+(i+phase)%n]){equal=false;break;}}if(equal){*value=phase;return true;}}
 return false;
}
template<class A>
__device__ __noinline__ bool bitmap_rank_affine(const BitmapDeviceDomain& domain,const A& a,uint32_t row,uint64_t* out){
 if(!out||!bitmap_affine_shape(domain))return false;
 const uint32_t p=domain.counts[0],m=domain.counts[1],r=domain.counts[2],kind=domain.counts[3];
 const uint32_t* origin=domain.counts+6;const uint32_t* pivots=origin+m;
 uint32_t digits[64];
 if(kind==2){
  if(p>256)return false;uint64_t covered[4]={};
  const uint32_t* descriptors=domain.counts+domain.counts[5];
  for(uint32_t j=0;j<m;++j){const uint32_t* meta=descriptors+3*j;const uint32_t n=meta[0];if(!n||n>domain.elements||n%p||meta[1]<domain.counts[5]+3*m)return false;
   for(uint32_t i=0;i<n;++i){const uint32_t position=domain.counts[meta[1]+i];if(position>=domain.elements||(covered[position/64]&(uint64_t{1}<<(position%64))))return false;covered[position/64]|=uint64_t{1}<<(position%64);}
  }
  for(uint32_t j=0;j<domain.elements;++j)if(!(covered[j/64]&(uint64_t{1}<<(j%64)))&&a.value(row,j)!=domain.symbols[j])return false;
 }
 for(uint32_t i=0;i<r;++i){if(pivots[i]>=m||(i&&pivots[i]<=pivots[i-1])||origin[pivots[i]]>=p)return false;uint32_t ambient=0;if(!bitmap_affine_physical_coordinate(domain,a,row,pivots[i],&ambient))return false;digits[i]=uint32_t((uint64_t(ambient)+p-origin[pivots[i]])%p);}
 uint64_t rank=0,stride=1;
 const bool layout=domain.distinct==bitmap_affine_layout_flag;
 const uint32_t* transform=origin+m+r+r*m;
 for(uint32_t i=0;i<r;++i){uint32_t value=digits[i];if(layout){value=0;for(uint32_t j=0;j<r;++j){const uint32_t q=transform[i*r+j];if(q>=p)return false;value=bitmap_affine_addmul(value,q,digits[j],p);}}rank+=uint64_t(value)*stride;stride*=p;}
 // Reuse the same bounded digit scratch for u; no second ambient/digit array.
 if(layout&&!bitmap_affine_digits(domain,rank,digits))return false;
 for(uint32_t j=0;j<m;++j){uint32_t expected=0,actual=0;if(!bitmap_affine_coordinate(domain,digits,j,&expected)||!bitmap_affine_physical_coordinate(domain,a,row,j,&actual)||expected!=actual)return false;}
 if(kind==3)for(uint32_t j=0;j<domain.elements;++j){uint32_t expected=0;if(!bitmap_matrix_structural_physical_value(domain,digits,j,&expected)||a.value(row,j)!=int64_t(expected))return false;}
 if(rank>=domain.total)return false;
 *out=rank;return true;
}

__device__ inline BitmapDeviceDomain bitmap_span_product(BitmapDeviceDomain domain) {
 domain.total = bitmap_span_word(domain.counts + 2);
 domain.distinct &= ~bitmap_xor_span_flag;
 domain.counts += 5 + 2 * domain.counts[4];
 return domain;
}

template<class A>
__device__ bool bitmap_product_rank(const BitmapDeviceDomain& domain,const A& a,uint32_t row,uint64_t* out){
 if(!(domain.distinct&0x80000000u))return bitmap_rank_component(domain,a,row,out);
 if(!out||!domain.symbols||!domain.counts||!domain.elements||domain.elements>64||!domain.total)return false;
 const uint32_t components=domain.distinct&0x7fffffffu;
 if(!components||components>domain.elements)return false;
 uint64_t rank=0,product=1;uint32_t element_sum=0;
 for(uint32_t i=0;i<components;i++){
  const uint32_t* m=domain.counts+uint64_t(i)*bitmap_component_words;
  const uint32_t elements=m[0],distinct=m[1];
  const uint64_t radix=uint64_t(m[5])|(uint64_t(m[6])<<32);
  const bool cyclic=distinct&bitmap_cyclic_component_flag;
  if(!elements||elements>domain.elements-element_sum||!radix||
     m[2]<components*bitmap_component_words||product>domain.total/radix)return false;
  if(cyclic){
   if(m[4]||!bitmap_cyclic_component_shape(elements,distinct,radix))return false;
   uint64_t seen=0;
   for(uint32_t position=0;position<elements;++position){
    const uint32_t column=domain.counts[m[2]+position];
    if(column>=domain.elements||(seen&(uint64_t{1}<<column)))return false;
    seen|=uint64_t{1}<<column;
   }
  }else if(!distinct||distinct>elements||m[4]<components*bitmap_component_words)return false;
  BitmapDeviceDomain component{domain.symbols+m[3],domain.counts+m[4],distinct,elements,radix};
  BitmapComponentAccessor<A> accessor{a,domain.counts+m[2]};
  uint64_t digit=0;
  const bool valid=cyclic?bitmap_rank_cyclic_component(component,accessor,row,&digit):
                          bitmap_rank_component(component,accessor,row,&digit);
  if(!valid||digit>=radix)return false;
  if(rank>(UINT64_MAX-digit)/radix)return false;
  rank=rank*radix+digit;product*=radix;element_sum+=elements;
 }
 if(element_sum!=domain.elements||product!=domain.total||rank>=domain.total)return false;
 *out=rank;return true;
}


// Metadata: p, variable components, rank, all components, product metadata
// offset; ascending pivots, row-major RREF basis, component indices, then the
// unchanged seven-word component metadata (its offsets remain relative to it).
__device__ inline bool bitmap_prime_phase_shape(const BitmapDeviceDomain& domain) {
 if(!domain.counts||!domain.symbols||!domain.elements||domain.elements>64||!domain.total)return false;
 const uint32_t p=domain.counts[0],m=domain.counts[1],r=domain.counts[2],c=domain.counts[3];
 if(p<=2||p>64||!m||m>c||c>domain.elements||r>m||domain.counts[4]!=5+r+r*m+m)return false;
 uint64_t size=1;
 for(uint32_t i=0;i<r;++i){if(size>UINT64_MAX/p)return false;size*=p;}
 return size==domain.total;
}

template<class A>
__device__ bool bitmap_rank_prime_phase(const BitmapDeviceDomain& domain,const A& a,uint32_t row,uint64_t* out) {
 if(!out||!bitmap_prime_phase_shape(domain))return false;
 const uint32_t p=domain.counts[0],m=domain.counts[1],r=domain.counts[2],c=domain.counts[3];
 const uint32_t* pivots=domain.counts+5;
 const uint32_t* basis=pivots+r;
 const uint32_t* indices=basis+r*m;
 const uint32_t* metadata=domain.counts+domain.counts[4];
 uint32_t digits[64],phases[64];uint32_t element_sum=0;
 for(uint32_t i=0;i<c;++i){
  const uint32_t* meta=metadata+uint64_t(i)*bitmap_component_words;
  const uint32_t n=meta[0];const uint64_t radix=bitmap_span_word(meta+5);
  if(!n||n>domain.elements-element_sum||meta[2]<c*bitmap_component_words)return false;
  const bool cyclic=meta[1]&bitmap_cyclic_component_flag;
  BitmapDeviceDomain component{domain.symbols+meta[3],metadata+meta[4],meta[1],n,radix};
  BitmapComponentAccessor<A> accessor{a,metadata+meta[2]};uint64_t digit=0;
  for(uint32_t j=0;j<n;++j)if(metadata[meta[2]+j]>=domain.elements)return false;
  if(cyclic){
   if(meta[4]||!bitmap_cyclic_component_shape(n,meta[1],radix)||
      (radix!=p&&radix!=1)||!bitmap_rank_cyclic_component(component,accessor,row,&digit))return false;
  }else if(radix!=1||!meta[1]||meta[1]>n||meta[4]<c*bitmap_component_words||
           !bitmap_rank_component(component,accessor,row,&digit))return false;
  digits[i]=uint32_t(digit);element_sum+=n;
 }
 if(element_sum!=domain.elements)return false;
 for(uint32_t j=0;j<m;++j){
  if(indices[j]>=c||(j&&indices[j]<=indices[j-1]))return false;
  if(bitmap_span_word(metadata+uint64_t(indices[j])*bitmap_component_words+5)!=p)return false;
  phases[j]=digits[indices[j]];
 }
 uint64_t code=0,stride=1;
 for(uint32_t i=0;i<r;++i){
  if(pivots[i]>=m||(i&&pivots[i]<=pivots[i-1]))return false;
  code+=uint64_t(phases[pivots[i]])*stride;stride*=p;
 }
 for(uint32_t j=0;j<m;++j){
  uint32_t expected=0;
  for(uint32_t i=0;i<r;++i){
   const uint32_t value=basis[i*m+j];if(value>=p)return false;
   expected=(expected+phases[pivots[i]]*value)%p;
  }
  if(expected!=phases[j])return false;
 }
 if(code>=domain.total)return false;*out=code;return true;
}

template<class A>
__device__ bool bitmap_rank(const BitmapDeviceDomain& domain,const A& a,uint32_t row,uint64_t* out) {
 if(bitmap_affine_domain(domain))return bitmap_rank_affine(domain,a,row,out);
 if(domain.distinct==bitmap_prime_phase_span_flag)return bitmap_rank_prime_phase(domain,a,row,out);
 const bool matrix = domain.distinct == bitmap_binary_matrix_flag;
 if (!matrix && !(domain.distinct & bitmap_xor_span_flag))
  return bitmap_product_rank(domain, a, row, out);
 if (!domain.counts || !out) return false;
 const uint32_t offset = matrix ? 2 : 4;
 const uint32_t dimensions = domain.counts[offset];
 if (dimensions >= 64) return false;
 uint64_t rank = 0;
 if (matrix) {
  if (!domain.elements || domain.elements > 64) return false;
  for (uint32_t element = 0; element < domain.elements; ++element) {
   const int64_t value = a.value(row, element);
   if (value != 0 && value != 1) return false;
   rank |= uint64_t(value) << element;
  }
 } else if (!bitmap_product_rank(bitmap_span_product(domain), a, row, &rank)) {
  return false;
 }
 uint64_t delta = rank ^ bitmap_span_word(domain.counts);
 uint64_t code = 0;
 for (uint32_t i = 0; i < dimensions; ++i) {
  const uint64_t basis = bitmap_span_word(domain.counts + offset + 1 + i * 2);
  if (!basis) return false;
  if (delta & (1ull << (63 - __clzll(basis)))) {
   delta ^= basis;
   code |= 1ull << i;
  }
 }
 if (delta || code >= domain.total) return false;
 *out = code;
 return true;
}

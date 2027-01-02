#pragma once
#include <stddef.h>
#include <stdint.h>
#include "generic_route.h"

/* Version 1 is a byte-SoA exact key, not an integer rank. Digit i occupies
 * [i*digit_bits,(i+1)*digit_bits), little endian. Padding is zero. For rank=0
 * the sole key is one zero byte. Device arrays and this descriptor are immutable
 * from validation through the last route/decode consumer. */
enum {
 MGBFS_AFFINE_PACKED_ABI_V1 = 1,
 MGBFS_AFFINE_PACKED_SPARSE_ROWS_V2 = 2,
 MGBFS_AFFINE_PACKED_IDEAL_DENSE_V3 = 3,
 MGBFS_AFFINE_PACKED_IDEAL_SPARSE_V4 = 4,
 MGBFS_AFFINE_PACKED_READY_V1 = 0x41504631u,
 MGBFS_AFFINE_PACKED_BAD_PROGRAM = 1u << 16,
 MGBFS_AFFINE_PACKED_BAD_KEY = 1u << 17,
 MGBFS_AFFINE_PACKED_NOT_READY = 1u << 18,
 MGBFS_AFFINE_PACKED_BAD_OUTPUT = 1u << 19
};

typedef struct MgbfsAffinePackedProgramV1 {
 uint32_t abi_version, struct_bytes, prime, rank;
 uint32_t digit_bits, packed_bytes, generators, output_elements;
 uint64_t transition_rows, transition_nnz, decode_nnz, decode_table_values;
 /* v1: rows=generators*rank; CSR offsets[rows+1], bias[rows].
  * v2: rows=number of nonidentity delta rows. offsets contains the
  * generator directory [generators+1], then CSR term offsets [rows+1].
  * columns begins with [rows] sorted changed digit IDs (within each
  * generator), then [nnz] term columns. Omitted rows are exactly identity.
  * v3/v4: same dense/sparse directories after a rank+1 u64 prefix.
  * Prefix entry i stores (bit_offset << 32) | digit_modulus; final
  * entry stores total bits and zero modulus. Per-digit transitions
  * are normalized to ordinals z_i/d_i modulo q/d_i. Decoder coefficients
  * are scaled by d_i and still operate modulo the physical prime.
  * Coefficients encode M-I, not M. All digits read the ORIGINAL parent. */
 const uint64_t* transition_row_offsets;
 const uint32_t* transition_columns;
 const uint32_t* transition_coefficients;
 const uint32_t* transition_bias;
 /* Original output element e is its sparse affine form modulo prime,
  * followed by an optional exact signed-i64 lookup. CSR has output_elements
  * rows. Offsets/lengths have output_elements entries. UINT64_MAX offset
  * with length=0 denotes the identity field-value output; otherwise the
  * field value must be <length before tables[offset+value] is read. */
 const uint64_t* decode_row_offsets;
 const uint32_t* decode_columns;
 const uint32_t* decode_coefficients;
 const uint32_t* decode_bias;
 const uint64_t* decode_table_offsets;
 const uint32_t* decode_table_lengths;
 const int64_t* decode_tables;
} MgbfsAffinePackedProgramV1;

typedef struct MgbfsAffinePackedRouteArgsV1 {
 MgbfsAffinePackedProgramV1 program;
 /* status[2] is written only by validate_v1: [error bits, ready cookie]. */
 const uint32_t* program_status;
 const uint8_t* parents;
 /* parents starts at this tile's first physical row; parent_begin is only
  * the logical origin-ID base, as in the ordinary Batch route. */
 uint64_t parent_stride, parent_begin, seed;
 uint32_t count, world, source, shards;
 uint32_t queue_capacity, hash_bits, inline_payload, reserved;
 const uint32_t* owner_to_rank;
 const uint64_t* owner_cuts;
 struct GenericRouteRecord* records;
 uint8_t* payload;
 uint32_t* counts;
 uint32_t* error;
} MgbfsAffinePackedRouteArgsV1;

typedef struct MgbfsAffinePackedDecodeArgsV1 {
 MgbfsAffinePackedProgramV1 program;
 const uint32_t* program_status;
 const uint8_t* input;
 uint64_t input_stride, input_begin;
 int64_t* output;
 uint64_t output_stride;
 uint32_t count, reserved;
 uint32_t* error;
} MgbfsAffinePackedDecodeArgsV1;

#ifdef __cplusplus
extern "C" {
#endif
/* Capability names: segmented_affine_packed_v1 and
 * segmented_affine_packed_output_v1. Both return exactly 1. */
int mgbfs_segmented_affine_packed_abi_v1(void);
int mgbfs_segmented_affine_packed_output_abi_v1(void);
int mgbfs_segmented_affine_packed_sparse_rows_v2(void);
int mgbfs_segmented_affine_packed_ideal_v1(void);
/* Validate the full immutable device program ONCE per job, asynchronously.
 * This clears status[2], checks every CSR bound/coefficient/column/table range,
 * then publishes READY only if status[0]==0. The host checks the same descriptor
 * shape plus primality before enqueuing. Caller retains status/program arrays.
 * Subsequent kernels wait by ordinary same-stream ordering or a CUDA event. */
/* Exact modular box over Z/qZ, without field inversion. */
int mgbfs_segmented_affine_packed_validate_residue_v1(MgbfsAffinePackedProgramV1 program,
 uint32_t* status, void* stream);
int mgbfs_segmented_affine_packed_validate_v1(MgbfsAffinePackedProgramV1 program,
 uint32_t* status, void* stream);
/* Same bounded scratch layout as mgbfs_segmented_batch_route_scratch_bytes.
 * inline_payload=1 requires packed_bytes<=24 and consumes the record's origin
 * fields. It is not a lineage/path format. inline_payload=0 preserves origins
 * and requires a separate complete byte payload, including for small keys.
 * All input keys are validated before producing any route output. Nonzero
 * error invalidates the whole tile, as for the existing route. */
int mgbfs_segmented_compact_affine_packed_route_v1(MgbfsAffinePackedRouteArgsV1 args,
 void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream);
/* Same exact key producer, but separate payload is padded to queue capacity.
 * Native one-rank wide keys use this ABI, never compact stride as padded. */
int mgbfs_segmented_padded_affine_packed_route_v1(MgbfsAffinePackedRouteArgsV1 args,
 void* scratch, size_t scratch_bytes, uint32_t max_output_rows, void* stream);
/* Bounded original-i64 SoA extraction only. input points to packed_bytes planes
 * of input_stride bytes; output has output_elements planes of output_stride
 * i64 values. Output starts at row zero. Every input key is checked first.
 * A nonzero error invalidates the output tile; no partial archive commit. */
/* Optional exact shared parent-prefix route. Same route/workspace
 * contract plus checked maximum prefix extent, no reserved-field reuse. */
int mgbfs_segmented_compact_affine_packed_prefix_route_v1(MgbfsAffinePackedRouteArgsV1 args,
 void* scratch, size_t scratch_bytes, uint32_t max_output_rows, uint32_t prefix_bytes, void* stream);
int mgbfs_segmented_padded_affine_packed_prefix_route_v1(MgbfsAffinePackedRouteArgsV1 args,
 void* scratch, size_t scratch_bytes, uint32_t max_output_rows, uint32_t prefix_bytes, void* stream);
int mgbfs_segmented_affine_packed_decode_v1(MgbfsAffinePackedDecodeArgsV1 args,
 uint32_t max_output_rows, void* stream);
#ifdef __cplusplus
}
static_assert(sizeof(void*) == 8, "affine packed ABI requires 64-bit pointers");
static_assert(sizeof(MgbfsAffinePackedProgramV1) == 152 && alignof(MgbfsAffinePackedProgramV1) == 8,
 "affine packed program ABI v1");
static_assert(sizeof(MgbfsAffinePackedRouteArgsV1) == 272 && alignof(MgbfsAffinePackedRouteArgsV1) == 8,
 "affine packed route ABI v1");
static_assert(sizeof(MgbfsAffinePackedDecodeArgsV1) == 216 && alignof(MgbfsAffinePackedDecodeArgsV1) == 8,
 "affine packed decode ABI v1");
static_assert(offsetof(MgbfsAffinePackedProgramV1, transition_row_offsets) == 64,
 "affine packed program pointer offset");
static_assert(offsetof(MgbfsAffinePackedRouteArgsV1, parents) == 160,
 "affine packed route parent offset");
static_assert(offsetof(MgbfsAffinePackedDecodeArgsV1, output) == 184,
 "affine packed decode output offset");
#endif

#if defined(__CUDACC__)
#define MGBFS_AFFINE_PACKED_HD __host__ __device__
#else
#define MGBFS_AFFINE_PACKED_HD
#endif
/* CPU-consumable exact primitives; no CUDA include, allocation or scalar rank. */
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_digit_bits(uint32_t prime) {
 uint32_t bits=0, value=prime?prime-1:0;
 while(value){++bits;value>>=1;}
 return bits;
}
static MGBFS_AFFINE_PACKED_HD inline uint64_t mgbfs_affine_packed_key_bytes(uint32_t rank,uint32_t bits) {
 const uint64_t total=(uint64_t)rank*bits;
 return total?(total+7)/8:1;
}
static MGBFS_AFFINE_PACKED_HD inline bool mgbfs_affine_packed_ideal(const MgbfsAffinePackedProgramV1* p){
 return p->abi_version==MGBFS_AFFINE_PACKED_IDEAL_DENSE_V3 || p->abi_version==MGBFS_AFFINE_PACKED_IDEAL_SPARSE_V4;
}
static MGBFS_AFFINE_PACKED_HD inline bool mgbfs_affine_packed_sparse(const MgbfsAffinePackedProgramV1* p){
 return p->abi_version==MGBFS_AFFINE_PACKED_SPARSE_ROWS_V2 || p->abi_version==MGBFS_AFFINE_PACKED_IDEAL_SPARSE_V4;
}
static MGBFS_AFFINE_PACKED_HD inline const uint64_t* mgbfs_affine_packed_offsets(const MgbfsAffinePackedProgramV1* p){
 return p->transition_row_offsets+(mgbfs_affine_packed_ideal(p)?uint64_t(p->rank)+1:0);
}
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_digit_modulus(const MgbfsAffinePackedProgramV1* p,uint32_t digit){
 return mgbfs_affine_packed_ideal(p)?uint32_t(p->transition_row_offsets[digit]):p->prime;
}
static MGBFS_AFFINE_PACKED_HD inline uint64_t mgbfs_affine_packed_bit_offset(const MgbfsAffinePackedProgramV1* p,uint32_t digit){
 return mgbfs_affine_packed_ideal(p)?p->transition_row_offsets[digit]>>32:uint64_t(digit)*p->digit_bits;
}
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_digit_width(const MgbfsAffinePackedProgramV1* p,uint32_t digit){
 if(!mgbfs_affine_packed_ideal(p))return p->digit_bits;
 return uint32_t(mgbfs_affine_packed_bit_offset(p,digit+1)-mgbfs_affine_packed_bit_offset(p,digit));
}
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_read_at(
 const uint8_t* input,uint64_t stride,uint64_t row,uint32_t bits,uint64_t first) {
 if(!bits)return 0;
 const uint32_t shift=(uint32_t)(first&7u);
 const uint32_t bytes=(shift+bits+7)/8;
 uint64_t word=0;
 for(uint32_t j=0;j<bytes;++j)word|=(uint64_t)input[((first>>3)+j)*stride+row]<<(8*j);
 const uint64_t mask=bits==32?UINT64_C(0xffffffff):((UINT64_C(1)<<bits)-1);
 return (uint32_t)((word>>shift)&mask);
}
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_read_digit(
 const uint8_t* input,uint64_t stride,uint64_t row,uint32_t bits,uint32_t digit) {
 return mgbfs_affine_packed_read_at(input,stride,row,bits,uint64_t(digit)*bits);
}
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_read_program_digit(
 const MgbfsAffinePackedProgramV1* p,const uint8_t* input,uint64_t stride,uint64_t row,uint32_t digit){
 return mgbfs_affine_packed_read_at(input,stride,row,mgbfs_affine_packed_digit_width(p,digit),
   mgbfs_affine_packed_bit_offset(p,digit));
}
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_add_product(
 uint32_t accumulator,uint32_t coefficient,uint32_t value,uint32_t prime) {
 const uint64_t term=((uint64_t)coefficient*value)%prime;
 return (uint32_t)(((uint64_t)accumulator+term)%prime);
}
static MGBFS_AFFINE_PACKED_HD inline int mgbfs_affine_packed_key_is_canonical(
 const uint8_t* input,uint64_t stride,uint64_t row,uint32_t prime,uint32_t rank,uint32_t bits,uint32_t bytes) {
 if(!rank)return input[row]==0;
 const uint64_t used=(uint64_t)rank*bits;
 const uint32_t tail=(uint32_t)(used&7u);
 if(tail && (input[((uint64_t)bytes-1)*stride+row]>>tail))return 0;
 for(uint32_t digit=0;digit<rank;++digit)
  if(mgbfs_affine_packed_read_digit(input,stride,row,bits,digit)>=prime)return 0;
 return 1;
}
static MGBFS_AFFINE_PACKED_HD inline int mgbfs_affine_packed_program_key_is_canonical(
 const MgbfsAffinePackedProgramV1* p,const uint8_t* input,uint64_t stride,uint64_t row){
 if(!mgbfs_affine_packed_ideal(p))
  return mgbfs_affine_packed_key_is_canonical(input,stride,row,p->prime,p->rank,p->digit_bits,p->packed_bytes);
 const uint64_t used=mgbfs_affine_packed_bit_offset(p,p->rank);
 if(!used)return input[row]==0;
 const uint32_t tail=uint32_t(used&7u);
 if(tail&&(input[(uint64_t(p->packed_bytes)-1)*stride+row]>>tail))return 0;
 for(uint32_t digit=0;digit<p->rank;++digit)
  if(mgbfs_affine_packed_read_program_digit(p,input,stride,row,digit)>=mgbfs_affine_packed_digit_modulus(p,digit))return 0;
 return 1;
}
/* These exact operations are shared by the device producer/decoder and the
 * independent host selectors. Sparse rows always read the unchanged parent;
 * no in-place row update or integer addition modulo p^rank is permitted. */
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_transition_row(
 const MgbfsAffinePackedProgramV1* program,const uint8_t* input,uint64_t stride,
 uint64_t parent,uint32_t digit,uint64_t row) {
 const int sparse=mgbfs_affine_packed_sparse(program);
 const uint64_t* offsets=mgbfs_affine_packed_offsets(program)+(sparse?(uint64_t)program->generators+1:0);
 const uint32_t* columns=(sparse&&program->transition_rows?program->transition_columns+program->transition_rows:program->transition_columns);
 const uint32_t modulus=mgbfs_affine_packed_digit_modulus(program,digit);
 if(modulus==1)return 0;
 uint32_t value=mgbfs_affine_packed_read_program_digit(program,input,stride,parent,digit);
 // Both operands were validated below q; their exact sum is <2q.
 const uint64_t sum=(uint64_t)value+program->transition_bias[row];
 value=(uint32_t)(sum>=modulus?sum-modulus:sum);
 for(uint64_t j=offsets[row];j<offsets[row+1];++j)
  value=mgbfs_affine_packed_add_product(value,program->transition_coefficients[j],
   mgbfs_affine_packed_read_program_digit(program,input,stride,parent,columns[j]),modulus);
 return value;
}
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_transition_digit(
 const MgbfsAffinePackedProgramV1* program,const uint8_t* input,uint64_t stride,
 uint64_t parent,uint32_t generator,uint32_t digit) {
 if(mgbfs_affine_packed_sparse(program)){
  const uint64_t* directory=mgbfs_affine_packed_offsets(program);
  const uint64_t end=directory[generator+1];
  uint64_t lo=directory[generator],hi=end;
  while(lo<hi){const uint64_t mid=lo+(hi-lo)/2;
   if(program->transition_columns[mid]<digit)lo=mid+1;else hi=mid;}
  if(lo==end||program->transition_columns[lo]!=digit)
   return mgbfs_affine_packed_read_program_digit(program,input,stride,parent,digit);
  return mgbfs_affine_packed_transition_row(program,input,stride,parent,digit,lo);
 }
 return mgbfs_affine_packed_transition_row(program,input,stride,parent,digit,(uint64_t)generator*program->rank+digit);
}
static MGBFS_AFFINE_PACKED_HD inline uint8_t mgbfs_affine_packed_transition_byte(
 const MgbfsAffinePackedProgramV1* program,const uint8_t* input,uint64_t stride,
 uint64_t parent,uint32_t generator,uint32_t byte) {
 if(!program->rank)return 0;
 const uint64_t start=(uint64_t)byte*8;
 const bool ideal=mgbfs_affine_packed_ideal(program);
 const uint64_t first=ideal?0:start/program->digit_bits,last=ideal?program->rank-1:(start+7)/program->digit_bits;
 uint32_t out=0;
 for(uint64_t digit=first;digit<=last && digit<program->rank;++digit){
  const uint64_t bit=mgbfs_affine_packed_bit_offset(program,uint32_t(digit));
  const uint32_t width=mgbfs_affine_packed_digit_width(program,uint32_t(digit));
  if(!width||bit>=start+8||bit+width<=start)continue;
  const uint32_t value=mgbfs_affine_packed_transition_digit(program,input,stride,parent,generator,(uint32_t)digit);
  out|=bit<=start?value>>(uint32_t)(start-bit):value<<(uint32_t)(bit-start);
 }
 return (uint8_t)out;
}
/* Sequential exact key emission. At most seven pending bits before a new
 * digit is appended and at most 39 after it (32+7); a single u64 is enough.
 * Each transition row is evaluated exactly once, including across byte
 * boundaries, without allocating a child vector or changing the byte hash. */
typedef struct MgbfsAffinePackedCursor {
 const MgbfsAffinePackedProgramV1* program;
 const uint8_t* input;
 uint64_t stride,parent,word,changed,end_changed;
 uint32_t generator,next_digit,pending,changed_digit;
} MgbfsAffinePackedCursor;
static MGBFS_AFFINE_PACKED_HD inline MgbfsAffinePackedCursor mgbfs_affine_packed_cursor(
 const MgbfsAffinePackedProgramV1* program,const uint8_t* input,uint64_t stride,
 uint64_t parent,uint32_t generator) {
 MgbfsAffinePackedCursor cursor={program,input,stride,parent,0,0,0,generator,0,0,program->rank};
 if(mgbfs_affine_packed_sparse(program)){
  const uint64_t* directory=mgbfs_affine_packed_offsets(program);
  cursor.changed=directory[generator];
  cursor.end_changed=directory[generator+1];
  if(cursor.changed<cursor.end_changed)cursor.changed_digit=program->transition_columns[cursor.changed];
 }
 return cursor;
}
static MGBFS_AFFINE_PACKED_HD inline uint8_t mgbfs_affine_packed_cursor_next(
 MgbfsAffinePackedCursor* cursor) {
 const MgbfsAffinePackedProgramV1* p=cursor->program;
 while(cursor->pending<8 && cursor->next_digit<p->rank){
  const uint32_t digit=cursor->next_digit++;
  uint32_t value;
  if(mgbfs_affine_packed_sparse(p)){
   if(cursor->changed_digit==digit){
    value=mgbfs_affine_packed_transition_row(p,cursor->input,cursor->stride,cursor->parent,digit,cursor->changed++);
    cursor->changed_digit=cursor->changed<cursor->end_changed?p->transition_columns[cursor->changed]:p->rank;
   }else value=mgbfs_affine_packed_read_program_digit(p,cursor->input,cursor->stride,cursor->parent,digit);
  }else value=mgbfs_affine_packed_transition_row(p,cursor->input,cursor->stride,cursor->parent,digit,
      (uint64_t)cursor->generator*p->rank+digit);
  cursor->word|=(uint64_t)value<<cursor->pending;
  cursor->pending+=mgbfs_affine_packed_digit_width(p,digit);
 }
 const uint8_t result=(uint8_t)cursor->word;
 cursor->word>>=8;
 cursor->pending=cursor->pending>=8?cursor->pending-8:0;
 return result;
}
/* Sparse byte overlay. Sorted changed digit intervals are disjoint, and
 * every other bit equals the original canonical parent. Evaluate changed
 * rows only once; unchanged digit values need not be unpacked/repacked.
 * A byte fully covered by changed intervals does not read the parent at all.
 * No materialized child, additional program arrays or hash change. */
typedef struct MgbfsAffinePackedSparseCursor {
 const MgbfsAffinePackedProgramV1* program;
 const uint8_t* input;
 uint64_t stride,parent,changed,end_changed,word,mask;
 uint32_t bit,next_byte;
} MgbfsAffinePackedSparseCursor;
// Native admission bounds rank<=256 and width<=32; bit offsets <=8192.
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_sparse_next_bit(
 const MgbfsAffinePackedSparseCursor* c){
 return c->changed<c->end_changed?
  uint32_t(mgbfs_affine_packed_bit_offset(c->program,c->program->transition_columns[c->changed])):UINT32_MAX;
}
static MGBFS_AFFINE_PACKED_HD inline MgbfsAffinePackedSparseCursor mgbfs_affine_packed_sparse_cursor(
 const MgbfsAffinePackedProgramV1* p,const uint8_t* input,uint64_t stride,
 uint64_t parent,uint32_t generator){
 const uint64_t* directory=mgbfs_affine_packed_offsets(p);
 MgbfsAffinePackedSparseCursor c={p,input,stride,parent,directory[generator],
   directory[generator+1],0,0,0,0};
 c.bit=mgbfs_affine_packed_sparse_next_bit(&c);
 return c;
}
static MGBFS_AFFINE_PACKED_HD inline uint8_t mgbfs_affine_packed_sparse_cursor_next(
 MgbfsAffinePackedSparseCursor* c){
 const uint32_t byte=c->next_byte++;
 const uint32_t start=byte*8,end=start+8;
 while(c->bit<end){
  const uint32_t digit=c->program->transition_columns[c->changed];
  const uint32_t width=mgbfs_affine_packed_digit_width(c->program,digit);
  if(width){
   const uint32_t shift=c->bit-start;
   // At most 7+32 bits; disjoint intervals, all read original parent.
   c->mask|=((UINT64_C(1)<<width)-1)<<shift;
   c->word|=uint64_t(mgbfs_affine_packed_transition_row(c->program,c->input,c->stride,
       c->parent,digit,c->changed))<<shift;
  }
  ++c->changed;
  c->bit=mgbfs_affine_packed_sparse_next_bit(c);
 }
 uint32_t valid=255;
 if(byte+1==c->program->packed_bytes){
  const uint64_t used=mgbfs_affine_packed_bit_offset(c->program,c->program->rank);
  valid=(1u<<uint32_t(used>start?used-start:0))-1;
  // Any trailing zero-width rows have no destination bits or effect.
  c->changed=c->end_changed;c->bit=UINT32_MAX;
 }
 uint32_t mask=uint8_t(c->mask),out=uint8_t(c->word);
 if(mask!=valid)out|=uint32_t(c->input[uint64_t(byte)*c->stride+c->parent])&~mask;
 c->word>>=8;c->mask>>=8;
 return uint8_t(out);
}
/* Bytes strictly before the first changed interval equal the parent.
 * The empty directory (or a trailing zero-width interval only) has the
 * full parent as prefix. Call only on a validated sparse program. */
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_prefix_bytes(
 const MgbfsAffinePackedProgramV1* p,uint32_t generator){
 const auto* directory=mgbfs_affine_packed_offsets(p);
 if(directory[generator]==directory[generator+1])return p->packed_bytes;
 const uint64_t bit=mgbfs_affine_packed_bit_offset(p,p->transition_columns[directory[generator]]);
 const uint64_t byte=bit/8;
 return uint32_t(byte<p->packed_bytes?byte:p->packed_bytes);
}
/* Select an independent kernel for the entire complete-label producer.
 * The old cursor visits at least ceil(stored_bits / max_digit_width)
 * digits per label, exactly rank for uniform widths. A changed interval
 * intersects at most ceil((width + max_start_offset)/8) bytes. Uniform
 * offsets are multiples of gcd(width,8). The packed-byte width provides a
 * lower bound on actual stored bits without reading device arrays.
 * Strict total scheduling-work reduction is structural, not a measured
 * speed claim. Dense/uncertain programs use the unchanged original kernel. */
static MGBFS_AFFINE_PACKED_HD inline bool mgbfs_affine_packed_overlay_preferred(
 const MgbfsAffinePackedProgramV1* p){
 if(!mgbfs_affine_packed_sparse(p)||p->rank>256)return false;
 if(!p->transition_rows)return true;
 const uint32_t width=p->digit_bits;
 const bool ideal=mgbfs_affine_packed_ideal(p);
 const uint32_t low=width&(~width+1u);
 const uint32_t offset=ideal?7:8-(low<8?low:8);
 const uint32_t max_cover=(width+offset+7)/8;
 const uint64_t minimum_digits=ideal?
  ((uint64_t(p->packed_bytes)-1)*8+width)/width:p->rank;
 return p->transition_rows*max_cover<minimum_digits*p->generators;
}
/* A strict savings certificate for row evaluations: a digit is repeated
 * exactly when an internal byte boundary lies inside that digit. The first
 * such boundary exists iff there is an internal byte boundary and 8 is not
 * a multiple of the digit width. A one-byte key has no duplicate rows.
 * This is operation-count comparison, not a measured speed guarantee. */
static MGBFS_AFFINE_PACKED_HD inline int mgbfs_affine_packed_has_repeated_digits(
 const MgbfsAffinePackedProgramV1* p) {
 if(mgbfs_affine_packed_ideal(p)){
  for(uint32_t i=0;i<p->rank;++i){auto a=mgbfs_affine_packed_bit_offset(p,i),b=mgbfs_affine_packed_bit_offset(p,i+1);
   if(a<b&&a/8!=(b-1)/8)return 1;}
  return 0;
 }
 return p->packed_bytes>1 && p->digit_bits && 8%p->digit_bits!=0;
}
static MGBFS_AFFINE_PACKED_HD inline uint32_t mgbfs_affine_packed_decode_field(
 const MgbfsAffinePackedProgramV1* program,const uint8_t* input,uint64_t stride,
 uint64_t row,uint32_t element) {
 uint32_t value=program->decode_bias[element];
 for(uint64_t j=program->decode_row_offsets[element];j<program->decode_row_offsets[element+1];++j)
  value=mgbfs_affine_packed_add_product(value,program->decode_coefficients[j],
   mgbfs_affine_packed_read_program_digit(program,input,stride,row,program->decode_columns[j]),program->prime);
 return value;
}
static MGBFS_AFFINE_PACKED_HD inline int mgbfs_affine_packed_decode_element(
 const MgbfsAffinePackedProgramV1* program,const uint8_t* input,uint64_t stride,
 uint64_t row,uint32_t element,int64_t* output) {
 const uint32_t value=mgbfs_affine_packed_decode_field(program,input,stride,row,element);
 const uint64_t offset=program->decode_table_offsets[element];
 if(offset==UINT64_MAX){*output=(int64_t)value;return 1;}
 if(value>=program->decode_table_lengths[element])return 0;
 *output=program->decode_tables[offset+value];return 1;
}
#undef MGBFS_AFFINE_PACKED_HD

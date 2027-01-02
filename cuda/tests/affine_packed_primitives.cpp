// Hosted CPU contract for the SAME exact math used by AffinePackedAction and
// the bounded CUDA output decoder. No BFS, CUDA runtime or device is needed.
#include "../affine_packed.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool value,const char* message){
 if(!value){std::fprintf(stderr,"affine packed primitive failure: %s\n",message);std::exit(1);}
}
struct Program {
 MgbfsAffinePackedProgramV1 p{};
 std::vector<uint64_t> rows,decode_rows,table_offsets;
 std::vector<uint32_t> columns,coefficients,bias,decode_columns,decode_coefficients,decode_bias,table_lengths;
 std::vector<int64_t> tables;
 Program(uint32_t prime,uint32_t rank,uint32_t generators,uint32_t output){
  p.abi_version=1;p.struct_bytes=sizeof(p);p.prime=prime;p.rank=rank;
  p.digit_bits=mgbfs_affine_packed_digit_bits(prime);
  p.packed_bytes=uint32_t(mgbfs_affine_packed_key_bytes(rank,p.digit_bits));
  p.generators=generators;p.output_elements=output;p.transition_rows=uint64_t(rank)*generators;
  rows.push_back(0);decode_rows.push_back(0);
 }
 void transition(uint32_t constant,const std::vector<uint32_t>& delta){
  check(delta.size()==p.rank,"transition width");bias.push_back(constant);
  for(uint32_t c=0;c<p.rank;++c)if(delta[c]){columns.push_back(c);coefficients.push_back(delta[c]);}
  rows.push_back(columns.size());
 }
 void output(uint32_t constant,const std::vector<uint32_t>& form,const std::vector<int64_t>& table={}){
  check(form.size()==p.rank,"output width");decode_bias.push_back(constant);
  for(uint32_t c=0;c<p.rank;++c)if(form[c]){decode_columns.push_back(c);decode_coefficients.push_back(form[c]);}
  decode_rows.push_back(decode_columns.size());
  table_offsets.push_back(table.empty()?UINT64_MAX:tables.size());
  table_lengths.push_back(uint32_t(table.size()));tables.insert(tables.end(),table.begin(),table.end());
 }
 MgbfsAffinePackedProgramV1 view(){
  check(rows.size()==p.transition_rows+1&&bias.size()==p.transition_rows,"program transition extent");
  check(decode_rows.size()==uint64_t(p.output_elements)+1,"program decode extent");
  p.transition_nnz=columns.size();p.decode_nnz=decode_columns.size();p.decode_table_values=tables.size();
  p.transition_row_offsets=rows.data();p.transition_columns=columns.data();p.transition_coefficients=coefficients.data();p.transition_bias=bias.data();
  p.decode_row_offsets=decode_rows.data();p.decode_columns=decode_columns.data();p.decode_coefficients=decode_coefficients.data();p.decode_bias=decode_bias.data();
  p.decode_table_offsets=table_offsets.data();p.decode_table_lengths=table_lengths.data();p.decode_tables=tables.data();return p;
 }
};
/* Independent lowering of v1 delta rows into the v2 storage boundary.
 * The actual original modular action is still checked in the callers. */
struct SparseView {
 MgbfsAffinePackedProgramV1 p;
 std::vector<uint64_t> offsets;
 std::vector<uint32_t> columns,coefficients,bias;
 explicit SparseView(const MgbfsAffinePackedProgramV1& full):p(full){
  std::vector<uint64_t> terms{0};
  std::vector<uint32_t> term_columns;
  offsets.push_back(0);
  for(uint32_t g=0;g<p.generators;++g){
   for(uint32_t d=0;d<p.rank;++d){
    const uint64_t row=uint64_t(g)*p.rank+d,lo=full.transition_row_offsets[row],hi=full.transition_row_offsets[row+1];
    if(lo==hi&&!full.transition_bias[row])continue;
    columns.push_back(d);bias.push_back(full.transition_bias[row]);
    for(uint64_t i=lo;i<hi;++i){term_columns.push_back(full.transition_columns[i]);coefficients.push_back(full.transition_coefficients[i]);}
    terms.push_back(coefficients.size());
   }
   offsets.push_back(bias.size());
  }
  offsets.insert(offsets.end(),terms.begin(),terms.end());columns.insert(columns.end(),term_columns.begin(),term_columns.end());
  p.abi_version=MGBFS_AFFINE_PACKED_SPARSE_ROWS_V2;p.transition_rows=bias.size();p.transition_nnz=coefficients.size();
  p.transition_row_offsets=offsets.data();p.transition_columns=columns.data();p.transition_coefficients=coefficients.data();p.transition_bias=bias.data();
 }
};
// Independent bit-by-bit packing, intentionally different from byte extraction.
static std::vector<uint8_t> pack(const MgbfsAffinePackedProgramV1& p,const std::vector<uint32_t>& z){
 check(z.size()==p.rank,"coordinate width");std::vector<uint8_t> bytes(p.packed_bytes,0);
 for(uint32_t d=0;d<p.rank;++d){check(z[d]<p.prime,"fixture field value");
  for(uint32_t b=0;b<p.digit_bits;++b)if((z[d]>>b)&1u){const uint64_t at=uint64_t(d)*p.digit_bits+b;bytes[at/8]|=uint8_t(1u<<(at%8));}}
 return bytes;
}
static uint64_t reference_mix(uint64_t v){
 v^=v>>30;v*=UINT64_C(0xbf58476d1ce4e5b9);v^=v>>27;
 v*=UINT64_C(0x94d049bb133111eb);return v^(v>>31);
}
static std::vector<uint8_t> step(const MgbfsAffinePackedProgramV1& p,const std::vector<uint8_t>& input,uint32_t g){
 // Nontrivial stride and row test the real resident byte-SoA addressing.
 constexpr uint64_t stride=3,row=1;std::vector<uint8_t> soa(uint64_t(p.packed_bytes)*stride,0x93);
 for(uint32_t b=0;b<p.packed_bytes;++b)soa[uint64_t(b)*stride+row]=input[b];
 check(mgbfs_affine_packed_program_key_is_canonical(&p,soa.data(),stride,row),"source canonical");
 std::vector<uint8_t> output(p.packed_bytes);
 auto cursor=mgbfs_affine_packed_cursor(&p,soa.data(),stride,row,g);
 const bool sparse=mgbfs_affine_packed_sparse(&p);
 MgbfsAffinePackedSparseCursor overlay{};
 if(sparse)overlay=mgbfs_affine_packed_sparse_cursor(&p,soa.data(),stride,row,g);
 for(uint32_t b=0;b<p.packed_bytes;++b){
  const uint8_t byte=mgbfs_affine_packed_transition_byte(&p,soa.data(),stride,row,g,b);
  output[b]=mgbfs_affine_packed_cursor_next(&cursor);
  check(output[b]==byte,"cursor agrees with random-access byte");
  if(sparse)check(mgbfs_affine_packed_sparse_cursor_next(&overlay)==byte,
      "sparse overlay equals independently packed byte");
 }
 if(!mgbfs_affine_packed_ideal(&p)){
  check(cursor.next_digit==p.rank,"each digit row evaluated exactly once");
  if(mgbfs_affine_packed_sparse(&p))check(cursor.changed==cursor.end_changed,"every sparse changed row consumed");
 }else for(uint32_t i=cursor.next_digit;i<p.rank;++i)check(mgbfs_affine_packed_digit_width(&p,i)==0,"only unstored zero digits skipped");
 if(sparse)check(overlay.changed==overlay.end_changed&&!overlay.word&&!overlay.mask,"all nonzero sparse intervals consumed");
 if(sparse){
  const uint32_t first=mgbfs_affine_packed_prefix_bytes(&p,g);
  check(first<=p.packed_bytes,"prefix extent");
  uint64_t parent_hash=UINT64_C(0xf3e04982b5f6104e),full_hash=parent_hash;
  for(uint32_t b=0;b<p.packed_bytes;++b){
   full_hash=reference_mix(full_hash^output[b]^uint64_t(b));
   if(b<first){
    check(input[b]==output[b],"certified prefix contains only unchanged bytes");
    parent_hash=reference_mix(parent_hash^input[b]^uint64_t(b));
   }
  }
  auto suffix=mgbfs_affine_packed_sparse_cursor(&p,soa.data(),stride,row,g);
  suffix.next_byte=first;
  for(uint32_t b=first;b<p.packed_bytes;++b){
   uint8_t byte=mgbfs_affine_packed_sparse_cursor_next(&suffix);
   check(byte==output[b],"suffix starts at exact byte");
   parent_hash=reference_mix(parent_hash^byte^uint64_t(b));
  }
  check(reference_mix(parent_hash)==reference_mix(full_hash),"ordered hash prefix continuation");
 }
 check(cursor.word==0,"canonical stream tail drained");
 check(mgbfs_affine_packed_program_key_is_canonical(&p,output.data(),1,0),"destination canonical");
 return output;
}
static std::vector<int64_t> decode(const MgbfsAffinePackedProgramV1& p,const std::vector<uint8_t>& bytes){
 std::vector<int64_t> output(p.output_elements);
 for(uint32_t e=0;e<p.output_elements;++e)check(mgbfs_affine_packed_decode_element(&p,bytes.data(),1,0,e,&output[e]),"output lookup");
 return output;
}
static void unitriangular(){
 Program source(2,3,4,9);
 // Coordinates are (X12,X23,X13). G12: (a+1,b,c+b), G23: (a,b+1,c).
 // The third source label is identity and the fourth repeats G12.
 for(uint32_t g=0;g<4;++g)for(uint32_t row=0;row<3;++row){
  std::vector<uint32_t> delta(3,0);if((g==0||g==3)&&row==2)delta[1]=1;
  source.transition(((g==0||g==3)&&row==0)||(g==1&&row==1),delta);
 }
 for(uint32_t e=0;e<9;++e){std::vector<uint32_t> form(3,0);
  if(e==1){form[0]=1;}
  if(e==5){form[1]=1;}
  if(e==2){form[2]=1;}
  source.output(e==0||e==4||e==8,form);
 }
 const auto p=source.view();
 for(uint32_t bits=0;bits<8;++bits){const std::vector<uint32_t> z{bits&1u,(bits>>1)&1u,(bits>>2)&1u};
  const std::vector<int64_t> original{1,int64_t(z[0]),int64_t(z[2]),0,1,int64_t(z[1]),0,0,1};
  const auto bytes=pack(p,z);check(decode(p,bytes)==original,"UT source inverse");
  for(uint32_t g=0;g<4;++g){std::vector<int64_t> matrix{1,0,0,0,1,0,0,0,1},expected(9,0);
   if(g==0||g==3){matrix[1]=1;}
   if(g==1){matrix[5]=1;}
   // Independent original left GX, not an affine-coordinate reference.
   for(uint32_t i=0;i<3;++i)for(uint32_t j=0;j<3;++j)for(uint32_t k=0;k<3;++k)
    expected[i*3+j]^=matrix[i*3+k]&original[k*3+j];
   check(decode(p,step(p,bytes,g))==expected,"UT original labeled GX");
  }
 }
}
static void wide_cycle(){
 // Original 67-coordinate cycle from e0. The affine hull has 66 bits;
 // coordinates are x[1..66], with x0=1+sum(z) mod2. No scalar u64 rank.
 Program source(2,66,1,67);
 for(uint32_t row=0;row<66;++row){std::vector<uint32_t> delta(66,0);
  if(!row){std::fill(delta.begin(),delta.end(),1);delta[0]=0;}
  else{delta[row]=1;delta[row-1]=1;}
  source.transition(!row,delta);
 }
 for(uint32_t e=0;e<67;++e){std::vector<uint32_t> form(66,0);
  if(!e){std::fill(form.begin(),form.end(),1);}else{form[e-1]=1;}
  source.output(!e,form);
 }
 const auto p=source.view();check(p.packed_bytes==9,"wide byte key");
 for(uint32_t position=0;position<67;++position){std::vector<uint32_t> z(66,0);if(position)z[position-1]=1;
  std::vector<int64_t> original(67,0),expected(67,0);original[position]=1;expected[(position+1)%67]=1;
  const auto bytes=pack(p,z);check(decode(p,bytes)==original,"wide original inverse");
  check(decode(p,step(p,bytes,0))==expected,"wide original cyclic permutation");
 }
}
static void dependent_phases(uint32_t prime){
 // Three physical marker blocks; b=c. R advances all, S reflects blocks1/2.
 // S fixes the seed but changes later states, so its label must remain.
 Program source(prime,2,4,3*prime);
 for(uint32_t g=0;g<4;++g)for(uint32_t row=0;row<2;++row){std::vector<uint32_t> delta(2,0);
  if(g==1&&row==1){delta[1]=prime-2;}
  source.transition(g==0||g==3,delta);}
 for(uint32_t block=0;block<3;++block)for(uint32_t position=0;position<prime;++position){
  std::vector<uint32_t> form(2,0);form[block?1:0]=1;std::vector<int64_t> table(prime,0);table[position]=1;source.output(0,form,table);}
 const auto p=source.view();
 for(uint32_t a=0;a<prime;++a)for(uint32_t b=0;b<prime;++b){const auto bytes=pack(p,{a,b});
  std::vector<int64_t> original(3*prime,0);original[a]=1;original[prime+b]=1;original[2*prime+b]=1;
  check(decode(p,bytes)==original,"phase marker inverse");
  for(uint32_t g=0;g<4;++g){std::vector<int64_t> expected(3*prime,0);
   for(uint32_t block=0;block<3;++block)for(uint32_t pos=0;pos<prime;++pos){
    uint32_t to=pos;if(g==0||g==3)to=(pos+1)%prime;else if(g==1&&block)to=(prime-pos)%prime;
    expected[block*prime+to]=original[block*prime+pos];}
   check(decode(p,step(p,bytes,g))==expected,"original phase permutation labels");
  }
 }
}
static void odd_byte_crossing(){
 constexpr uint32_t prime=5,rank=5;Program source(prime,rank,2,rank);
 for(uint32_t g=0;g<2;++g)for(uint32_t row=0;row<rank;++row){std::vector<uint32_t> delta(rank,0);
  if(!g){delta[(row+1)%rank]=(row+1)%prime;}
  source.transition(!g?(row+2)%prime:0,delta);}
 const std::vector<int64_t> alphabet{-19,0,7,23,INT64_MAX};
 for(uint32_t row=0;row<rank;++row){std::vector<uint32_t> form(rank,0);form[row]=1;source.output(0,form,alphabet);}
 const auto p=source.view();const SparseView sparse(p);check(p.packed_bytes==2&&p.digit_bits==3,"odd crossing geometry");
 for(uint32_t ordinal=0;ordinal<3125;++ordinal){uint32_t q=ordinal;std::vector<uint32_t> z(rank);
  for(auto& d:z){d=q%prime;q/=prime;}const auto bytes=pack(p,z);
  for(uint32_t g=0;g<2;++g){std::vector<uint32_t> expected=z;
   if(!g)for(uint32_t row=0;row<rank;++row)expected[row]=(z[row]+(row+1)*z[(row+1)%rank]+(row+2)%prime)%prime;
   check(step(p,bytes,g)==pack(p,expected),"odd original affine action");
   check(step(sparse.p,bytes,g)==pack(p,expected),"odd sparse directory including identity label");
   std::vector<int64_t> physical;for(auto d:expected)physical.push_back(alphabet[d]);
   check(decode(p,step(p,bytes,g))==physical,"odd signed alphabet inverse");
  }
 }
 auto invalid=pack(p,{0,0,0,0,0});invalid.back()|=0x80;
 check(!mgbfs_affine_packed_key_is_canonical(invalid.data(),1,0,prime,rank,p.digit_bits,p.packed_bytes),"padding rejected");
 invalid.assign(p.packed_bytes,0);invalid[0]=7;
 check(!mgbfs_affine_packed_key_is_canonical(invalid.data(),1,0,prime,rank,p.digit_bits,p.packed_bytes),"out of field digit rejected");
 Program short_table(5,1,1,1);short_table.transition(0,{0});short_table.output(0,{1},{-5,8});
 const auto limited=short_table.view();const auto absent=pack(limited,{2});int64_t output=0;
 check(!mgbfs_affine_packed_decode_element(&limited,absent.data(),1,0,0,&output),"lookup domain rejected");
}
static void zero_and_wide_prime(){
 Program source(2,0,2,1);source.output(0,{}, {-9223372036854775807LL});const auto p=source.view();
 const auto key=pack(p,{});check(key.size()==1&&key[0]==0,"zero rank sole key");
 for(uint32_t g=0;g<2;++g)check(step(p,key,g)==key,"zero rank original loops");
 check(decode(p,key)[0]==-9223372036854775807LL,"zero rank constant inverse");
 const uint8_t invalid=1;check(!mgbfs_affine_packed_key_is_canonical(&invalid,1,0,2,0,1,1),"zero rank invalid key");
 constexpr uint32_t large=4294967291U;
 check(mgbfs_affine_packed_add_product(large-1,large-1,large-1,large)==0,"u32 prime multiply plus add");
 check(mgbfs_affine_packed_add_product(large-2,large-1,large-2,large)==0,"u32 prime product reduction");
}
static void shared_output_windows(){
 Program codec(3,1,1,7);codec.transition(1,{0});
 const std::vector<int64_t> period={-9,4,4,-9,4};
 for(uint32_t i=0;i<6;++i)codec.output(0,{1},{-9,4,4});
 codec.output(0,{0},{-100});
 // Shared range is explicitly allowed by the v1 device lookup.
 codec.tables=period;codec.tables.push_back(-100);
 for(uint32_t i=0;i<6;++i){codec.table_offsets[i]=i%3;codec.table_lengths[i]=3;}
 codec.table_offsets[6]=5;
 auto p=codec.view();
 for(uint32_t d=0;d<3;++d){
  auto key=pack(p,{d});auto result=decode(p,key);
  for(uint32_t i=0;i<6;++i)check(result[i]==period[i%3+d],"shared output table window");
  check(result[6]==-100,"shared output fixed constant");
 }
}
static void streaming_all_digit_widths(){
 uint64_t old_rows=0,new_rows=0;
 for(uint32_t b=1;b<=32;++b){
  const uint32_t q=uint32_t((uint64_t(1)<<(b-1))+1);
  for(uint32_t rank:{0u,1u,7u,17u,256u}){
   Program source(q,rank,3,1);
   for(uint32_t g=0;g<3;++g)for(uint32_t d=0;d<rank;++d){
    std::vector<uint32_t> delta(rank,0);
    const bool changed=!g||(g==1&&d%3==0);
    if(changed)delta[(d+1)%rank]=q-1;
    source.transition(changed?(d+g)%q:0,delta);
   }
   source.output(0,std::vector<uint32_t>(rank,0));
   const auto p=source.view();const SparseView sparse(p);
   uint64_t visits=0;
   for(uint64_t byte=0;byte<p.packed_bytes;++byte){
    if(!rank)break;
    const uint64_t first=byte*8/b,last=std::min<uint64_t>((byte*8+7)/b,rank-1);
    visits+=last-first+1;
   }
   check(bool(mgbfs_affine_packed_has_repeated_digits(&p))==(visits>rank),"exact structural stream selector");
   old_rows+=visits;new_rows+=rank;
   uint64_t total_intersections=0;
   for(uint32_t g=0;g<3;++g){
    std::vector<uint32_t> z(rank),expected(rank);
    for(uint32_t d=0;d<rank;++d)z[d]=(uint64_t(q-1)*(d+1))%q;
    for(uint32_t d=0;d<rank;++d)
     expected[d]=(!g||(g==1&&d%3==0))?(uint64_t(z[d])+(d+g)%q+(uint64_t(q-1)*z[(d+1)%rank])%q)%q:z[d];
    check(step(p,pack(p,z),g)==pack(p,expected),"all widths exact modular sparse stream");
    check(step(sparse.p,pack(p,z),g)==pack(p,expected),"all widths exact changed-row directory");
    uint64_t intersections=0;
    for(uint64_t row=sparse.offsets[g];row<sparse.offsets[g+1];++row){
     const uint64_t bit=uint64_t(sparse.columns[row])*b;
     intersections+=(bit+b-1)/8-bit/8+1;
    }
    total_intersections+=intersections;
   }
   if(mgbfs_affine_packed_overlay_preferred(&sparse.p))
    check(total_intersections<uint64_t(rank)*p.generators||!total_intersections,"structural scheduling bound");
   check(!mgbfs_affine_packed_overlay_preferred(&p),"dense keeps original kernel");
  }
 }
 std::printf("exact row visits on geometry grid: bytewise %llu, streamed %llu\n",
  (unsigned long long)old_rows,(unsigned long long)new_rows);
}
struct IdealView {
 MgbfsAffinePackedProgramV1 p;
 std::vector<uint64_t> offsets;
 explicit IdealView(const MgbfsAffinePackedProgramV1& old,const std::vector<uint32_t>& mods):p(old){
  uint64_t bit=0;
  for(auto mod:mods){offsets.push_back((bit<<32)|mod);bit+=mgbfs_affine_packed_digit_bits(mod);}
  offsets.push_back(bit<<32);
  p.packed_bytes=uint32_t(std::max<uint64_t>(1,(bit+7)/8));
  bool sparse=old.abi_version==MGBFS_AFFINE_PACKED_SPARSE_ROWS_V2;
  uint64_t n=old.transition_rows+1+(sparse?old.generators+1:0);
  offsets.insert(offsets.end(),old.transition_row_offsets,old.transition_row_offsets+n);
  p.transition_row_offsets=offsets.data();
  p.abi_version=sparse?MGBFS_AFFINE_PACKED_IDEAL_SPARSE_V4:MGBFS_AFFINE_PACKED_IDEAL_DENSE_V3;
 }
};
static std::vector<uint8_t> pack_ideal(const std::vector<uint32_t>& mod,const std::vector<uint32_t>& ord){
 uint32_t n=0;for(auto m:mod)n+=mgbfs_affine_packed_digit_bits(m);
 std::vector<uint8_t> out(std::max(1u,(n+7)/8),0);uint32_t at=0;
 for(size_t i=0;i<mod.size();++i){
  check(ord[i]<mod[i],"independent ideal ordinal");
  auto w=mgbfs_affine_packed_digit_bits(mod[i]);
  for(uint32_t j=0;j<w;++j,++at)out[at/8]|=((ord[i]>>j)&1u)<<(at%8);
 }
 return out;
}
static void variable_ideal_digits(){
 const uint32_t q=60;const std::vector<uint32_t> mod{60,5,3,1,2,1};
 std::vector<uint32_t> div;for(auto m:mod)div.push_back(q/m);
 uint32_t r=uint32_t(mod.size());Program source(q,r,3,r);
 std::vector<std::vector<uint32_t>> physical;
 std::vector<uint32_t> biases;
 for(uint32_t g=0;g<3;++g)for(uint32_t i=0;i<r;++i){
  std::vector<uint32_t> row(r),normalized(r);
  for(uint32_t j=0;j<r;++j){
   uint32_t a=(g+1)*(i+2)*(j+3)%q;
   while(a&&uint64_t(a)*div[j]%div[i])--a;
   row[j]=a;normalized[j]=uint32_t(uint64_t(a)*div[j]%q)/div[i];
  }
  uint32_t bias=((g+i)%mod[i])*div[i];
  physical.push_back(row);biases.push_back(bias);source.transition(bias/div[i],normalized);
 }
 for(uint32_t i=0;i<r;++i){std::vector<uint32_t> row(r);row[i]=div[i]%q;source.output(i,row);}
 auto plain=source.view();SparseView sparse(plain);
 IdealView dense(plain,mod),compact(sparse.p,mod);
 check(dense.p.packed_bytes==2&&plain.packed_bytes==5,"heterogeneous key size");
 for(uint32_t a=0;a<60;++a)for(uint32_t b=0;b<5;++b)for(uint32_t c=0;c<3;++c)for(uint32_t d=0;d<2;++d){
  std::vector<uint32_t> ord{a,b,c,0,d,0};auto key=pack_ideal(mod,ord);
  std::vector<int64_t> x;for(uint32_t i=0;i<r;++i)x.push_back((i+ord[i]*div[i])%q);
  check(decode(dense.p,key)==x&&decode(compact.p,key)==x,"scaled physical output");
  for(uint32_t g=0;g<3;++g){std::vector<uint32_t> next(r);
   for(uint32_t i=0;i<r;++i){uint64_t v=uint64_t(ord[i])*div[i]+biases[g*r+i];
    for(uint32_t j=0;j<r;++j)v+=uint64_t(physical[g*r+i][j])*ord[j]*div[j];
    v%=q;check(v%div[i]==0,"independent closure");next[i]=uint32_t(v)/div[i];
   }
   auto expected=pack_ideal(mod,next);
   check(step(dense.p,key,g)==expected&&step(compact.p,key,g)==expected,"variable normalized rows");
  }
 }
 auto invalid=pack_ideal(mod,std::vector<uint32_t>(r));invalid.back()|=0x80;
 check(!mgbfs_affine_packed_program_key_is_canonical(&dense.p,invalid.data(),1,0),"reject unused tail");
 invalid={0xff,0};check(!mgbfs_affine_packed_program_key_is_canonical(&dense.p,invalid.data(),1,0),"reject noncanonical ordinal");
 std::puts("PASS variable ideal ordinal transition/decode, 1800 keys");
}
static void sparse_variable_overlap(){
 const uint32_t q=UINT32_MAX;
 const std::vector<uint32_t> mod{1,3,65537,1,q,17,1,257,1};
 const uint32_t r=uint32_t(mod.size());
 Program source(q,r,r+1,0);
 for(uint32_t g=0;g<=r;++g)for(uint32_t d=0;d<r;++d)
  source.transition(g==d&&mod[d]>1?mod[d]-1:0,std::vector<uint32_t>(r));
 auto p=source.view();SparseView sparse(p);IdealView ideal(sparse.p,mod);
 uint64_t random=0x987654321ull;
 for(uint32_t trial=0;trial<256;++trial){
  std::vector<uint32_t> z;
  for(auto m:mod){random=random*6364136223846793005ULL+1;z.push_back(uint32_t(random>>32)%m);}
  auto key=pack_ideal(mod,z);
  for(uint32_t g=0;g<=r;++g){
   auto expected=z;
   if(g<r&&mod[g]>1)expected[g]=uint32_t((uint64_t(z[g])+mod[g]-1)%mod[g]);
   check(step(ideal.p,key,g)==pack_ideal(mod,expected),"sparse mixed zero and 32-bit interval crossings");
  }
 }
}
int main(){
 sparse_variable_overlap();variable_ideal_digits();streaming_all_digit_widths();shared_output_windows();unitriangular();wide_cycle();dependent_phases(3);dependent_phases(5);odd_byte_crossing();zero_and_wide_prime();
 std::puts("PASS affine packed shared transition/decode vs original matrix/permutation arithmetic");return 0;
}

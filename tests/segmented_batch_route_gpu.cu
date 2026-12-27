// Match grouped CUDA route output against the original producer, including
// exact metadata, queue counts, tails, mapped owners, and bounded overflow.
#include "generic_route.h"
#include "permutation_bitmap.cuh"
#include "product_partition.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define C(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);exit(1);}}while(0)
#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);exit(1);}}while(0)
extern "C" int mgbfs_segmented_route_storage(uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,const void*,uint32_t,uint64_t,const uint32_t*,const int64_t*,const uint32_t*,uint64_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint64_t,const uint32_t*,const uint64_t*,GenericRouteRecord*,uint32_t*,uint32_t*,void*);
extern "C" int mgbfs_segmented_route_storage_grouped(uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,const void*,uint32_t,uint64_t,const uint32_t*,const int64_t*,const uint32_t*,uint64_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint64_t,const uint32_t*,const uint64_t*,GenericRouteRecord*,uint32_t*,uint32_t*,void*);
extern "C" int mgbfs_bitmap_route(uint32_t,BitmapDeviceDomain,uint32_t,uint32_t,const void*,uint32_t,uint64_t,const uint32_t*,uint32_t,uint32_t,uint32_t,uint32_t,uint64_t,const uint32_t*,GenericRouteRecord*,uint32_t*,uint32_t*,void*);
extern "C" int mgbfs_bitmap_route_grouped(uint32_t,BitmapDeviceDomain,uint32_t,uint32_t,const void*,uint32_t,uint64_t,const uint32_t*,uint32_t,uint32_t,uint32_t,uint32_t,uint64_t,const uint32_t*,GenericRouteRecord*,uint32_t*,uint32_t*,void*);
extern "C" int mgbfs_segmented_batch_route_scratch_bytes(uint32_t,uint32_t,size_t*);
extern "C" int mgbfs_segmented_batch_route(uint32_t,uint32_t,BitmapDeviceDomain,
 uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,const void*,uint32_t,uint64_t,
 const uint32_t*,const int64_t*,const uint32_t*,uint64_t,uint32_t,uint32_t,uint32_t,
 uint32_t,uint32_t,uint64_t,const uint32_t*,const uint64_t*,GenericRouteRecord*,
 uint32_t*,uint32_t*,void*,void*,size_t,void*);
extern "C" int mgbfs_segmented_compact_route_v1(uint32_t,uint32_t,BitmapDeviceDomain,
 uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,const void*,uint32_t,uint64_t,
 const uint32_t*,const int64_t*,const uint32_t*,uint64_t,uint32_t,uint32_t,uint32_t,
 uint32_t,uint32_t,uint64_t,const uint32_t*,const uint64_t*,GenericRouteRecord*,
 uint32_t*,uint32_t*,void*,void*,size_t,void*,uint32_t,uint64_t,uint32_t);
extern "C" decltype(mgbfs_segmented_compact_route_v1) mgbfs_segmented_compact_wide_sender_filter_v1;
extern "C" int mgbfs_segmented_compact_wide_sender_filter_scratch_v1(uint32_t,uint32_t,size_t*);
extern "C" int mgbfs_segmented_loop_free_scratch_v1(uint32_t,uint32_t,uint32_t,size_t*);
extern "C" int mgbfs_segmented_compact_boundary_wide_filter_v1(
 uint32_t,uint32_t,uint32_t,const void*,uint32_t,uint64_t,const uint32_t*,const uint32_t*,uint32_t,
 uint64_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,const uint32_t*,const uint64_t*,
 GenericRouteRecord*,uint32_t*,uint32_t*,void*,void*,size_t,void*);
template<class T> static T* alloc(size_t n){T* x=nullptr;C(cudaMalloc((void**)&x,std::max<size_t>(n,1)*sizeof(T)));return x;}
template<class T> static void upload(T* p,const std::vector<T>& h){if(!h.empty())C(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
using Bytes=std::array<unsigned char,sizeof(GenericRouteRecord)>;
struct Result {std::vector<uint32_t> counts;std::vector<std::vector<Bytes>> queues;uint32_t error;};
static Result call(bool bitmap,int mode,uint32_t bytes,uint32_t world,uint32_t shards,uint32_t capacity,uint32_t count,uint32_t begin=0,bool word_shard=false){
 constexpr uint32_t N=6,G=4;
 std::vector<uint32_t> perms(G*N),map(world),freq(N,1);
 std::vector<int64_t> values(N),parents64(N*count);std::vector<uint8_t> parents8(N*count);
 for(uint32_t i=0;i<N;i++)values[i]=i;
 for(uint32_t k=0;k<G;k++){for(uint32_t i=0;i<N;i++)perms[k*N+i]=i;std::swap(perms[k*N+k],perms[k*N+k+1]);}
 for(uint32_t i=0;i<world;i++)map[i]=world-1-i;
 std::vector<int64_t> p={0,1,2,3,4,5};
 for(uint32_t i=0;i<begin;i++)if(!std::next_permutation(p.begin(),p.end()))p={0,1,2,3,4,5};
 for(uint32_t i=0;i<count;i++){for(uint32_t e=0;e<N;e++){parents64[e*count+i]=p[e];parents8[e*count+i]=uint8_t(p[e]);}if(!std::next_permutation(p.begin(),p.end()))p={0,1,2,3,4,5};}
 auto* dp=alloc<uint32_t>(perms.size());upload(dp,perms);auto* dm=alloc<uint32_t>(map.size());upload(dm,map);
 auto* dv=alloc<int64_t>(values.size());upload(dv,values);auto* df=alloc<uint32_t>(freq.size());upload(df,freq);
 void* parent=nullptr;if(bytes==1){auto* x=alloc<uint8_t>(parents8.size());upload(x,parents8);parent=x;}else{auto* x=alloc<int64_t>(parents64.size());upload(x,parents64);parent=x;}
 const uint32_t nq=world*shards;auto* counts=alloc<uint32_t>(nq);auto* error=alloc<uint32_t>(1);C(cudaMemset(counts,0,nq*4));C(cudaMemset(error,0,4));
 const bool compact=mode==3;
 const uint64_t allocated_rows=compact?uint64_t(count)*G:uint64_t(nq)*capacity;
 // Red zones around the output detect a write past the queue allocation.
 auto* guarded=alloc<GenericRouteRecord>(allocated_rows+2);C(cudaMemset(guarded,0xa5,(allocated_rows+2)*sizeof(GenericRouteRecord)));
 auto* records=guarded+1;
 int status=0;
 BitmapDeviceDomain domain{dv,df,N,N,720};
 if(mode>=2){
  size_t scratch_bytes=0;C(static_cast<cudaError_t>(mgbfs_segmented_batch_route_scratch_bytes(count*G,nq,&scratch_bytes)));
  void* scratch=nullptr;C(cudaMalloc(&scratch,std::max<size_t>(scratch_bytes,1)));
  void* routed_states=nullptr;C(cudaMalloc(&routed_states,std::max<size_t>(allocated_rows*N*bytes,1)));C(cudaMemset(routed_states,0xa5,std::max<size_t>(allocated_rows*N*bytes,1)));
  if(compact){
   status=mgbfs_segmented_compact_route_v1(uint32_t(bitmap),uint32_t(word_shard),domain,bytes,0,N,N,1,G,parent,count,count,dp,nullptr,nullptr,123,64,world,0,shards,capacity,begin,dm,nullptr,records,counts,error,routed_states,scratch,scratch_bytes,nullptr,0,0,count*G);
  }else{
   status=mgbfs_segmented_batch_route(uint32_t(bitmap),uint32_t(word_shard),domain,bytes,0,N,N,1,G,parent,count,count,dp,nullptr,nullptr,123,64,world,0,shards,capacity,begin,dm,nullptr,records,counts,error,routed_states,scratch,scratch_bytes,nullptr);
  }
  C(static_cast<cudaError_t>(status));C(cudaDeviceSynchronize());
  if(bytes==8){
   uint32_t route_error=0;C(cudaMemcpy(&route_error,error,4,cudaMemcpyDeviceToHost));
   std::vector<int64_t> payload(allocated_rows*N);if(!payload.empty())C(cudaMemcpy(payload.data(),routed_states,payload.size()*8,cudaMemcpyDeviceToHost));
   if(route_error==0){
    std::vector<uint32_t> c(nq);std::vector<GenericRouteRecord> r(allocated_rows);
    C(cudaMemcpy(c.data(),counts,nq*4,cudaMemcpyDeviceToHost));if(!r.empty())C(cudaMemcpy(r.data(),records,r.size()*sizeof(r[0]),cudaMemcpyDeviceToHost));
    uint64_t prefix=0;
    for(uint32_t q=0;q<nq;q++){
    uint64_t first=compact?prefix:uint64_t(q)*capacity,stride=compact?c[q]:capacity;prefix+=c[q];
    for(uint32_t i=0;i<c[q];i++)for(uint32_t e=0;e<N;e++){
     const auto& rec=r[first+i];CHECK(rec.parent>=begin&&rec.parent-begin<count&&rec.generator<G);
     auto expected=parents64[uint64_t(perms[uint64_t(rec.generator)*N+e])*count+(rec.parent-begin)];
     CHECK(payload[first*N+e*stride+i]==expected);
    }
    }
   }else for(auto x:payload)CHECK(uint64_t(x)==0xa5a5a5a5a5a5a5a5ULL);
  }
  C(cudaFree(routed_states));C(cudaFree(scratch));
 }else if(bitmap){auto fn=mode==1?mgbfs_bitmap_route_grouped:mgbfs_bitmap_route;
  status=fn(bytes,domain,N,G,parent,count,count,dp,world,0,shards,capacity,begin,dm,records,counts,error,nullptr);
 }else{auto fn=mode==1?mgbfs_segmented_route_storage_grouped:mgbfs_segmented_route_storage;
  status=fn(bytes,0,N,N,1,G,parent,count,count,dp,nullptr,nullptr,123,64,world,0,shards,capacity,begin,dm,nullptr,records,counts,error,nullptr);
 }
 C(static_cast<cudaError_t>(status));C(cudaDeviceSynchronize());
 Result out;out.counts.resize(nq);out.queues.resize(nq);C(cudaMemcpy(out.counts.data(),counts,nq*4,cudaMemcpyDeviceToHost));C(cudaMemcpy(&out.error,error,4,cudaMemcpyDeviceToHost));
 std::vector<GenericRouteRecord> all(allocated_rows+2);C(cudaMemcpy(all.data(),guarded,all.size()*sizeof(all[0]),cudaMemcpyDeviceToHost));
 Bytes guard{};guard.fill(0xa5);CHECK(std::memcmp(&all.front(),guard.data(),guard.size())==0);CHECK(std::memcmp(&all.back(),guard.data(),guard.size())==0);
 if(mode>=2 && (out.error&1u))for(size_t i=1;i+1<all.size();i++)CHECK(std::memcmp(&all[i],guard.data(),guard.size())==0);
 if(mode>=2&&bitmap&&word_shard&&out.error==0){
  auto mix=[](uint64_t x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);};
  uint64_t prefix=0;
  for(uint32_t q=0;q<nq;q++){
   uint64_t first=compact?prefix:uint64_t(q)*capacity;prefix+=out.counts[q];
   for(uint32_t i=0;i<out.counts[q];i++){
   uint64_t id=all[1+first+i].hash,local=id/world;
   uint32_t owner=uint32_t(id%world),rank=world-1-owner;
   uint32_t shard=uint32_t((uint64_t(uint32_t(mix(local>>6)))*shards)>>32);
   CHECK(q==rank*shards+shard);
   }
  }
 }
 uint64_t prefix=0;
 for(uint32_t q=0;q<nq;q++){
  uint64_t first=compact?prefix:uint64_t(q)*capacity;prefix+=out.counts[q];
  uint32_t take=(compact&&out.error)?0:std::min(capacity,out.counts[q]);
  for(uint32_t i=0;i<take;i++){Bytes x;std::memcpy(x.data(),&all[1+first+i],x.size());out.queues[q].push_back(x);}
  std::sort(out.queues[q].begin(),out.queues[q].end());
 }
 C(cudaFree(dp));C(cudaFree(dm));C(cudaFree(dv));C(cudaFree(df));C(cudaFree(parent));C(cudaFree(counts));C(cudaFree(error));C(cudaFree(guarded));return out;
}

static void retry(bool bitmap,uint32_t width,uint32_t world,uint32_t shards,int mode){
 const uint32_t cap=4, n=33; Result reference=call(bitmap,0,width,world,shards,4096,n);
 std::vector<std::vector<Bytes>> received(world*shards);
 std::vector<std::pair<uint32_t,uint32_t>> work={{0,n}}; unsigned retries=0;
 while(!work.empty()){
  auto [begin,count]=work.back();work.pop_back();
  Result r=call(bitmap,mode,width,world,shards,cap,count,begin);
  if(r.error&1u){CHECK(count>1);uint32_t left=count/2;work.push_back({begin,left});work.push_back({begin+left,count-left});retries++;continue;}
  CHECK(r.error==0);
  for(uint32_t q=0;q<world*shards;q++)received[q].insert(received[q].end(),r.queues[q].begin(),r.queues[q].end());
 }
 CHECK(retries>0);for(auto& q:received)std::sort(q.begin(),q.end());CHECK(received==reference.queues);
}
static void wide_sender_filter_collision() {
 constexpr uint32_t elements = 2, generators = 2, parent_count = 2;
 constexpr uint32_t world = 2, shards = 1, rows = parent_count * generators;
 const std::vector<int64_t> parents{-300, 70000, 70000, -300};
 const std::vector<uint32_t> permutations{1, 0, 1, 0};
 auto* device_parents = alloc<int64_t>(parents.size());
 auto* device_permutations = alloc<uint32_t>(permutations.size());
 auto* records = alloc<GenericRouteRecord>(rows);
 auto* payload = alloc<int64_t>(rows * elements);
 auto* counts = alloc<uint32_t>(world * shards);
 auto* status = alloc<uint32_t>(2);
 upload(device_parents, parents);
 upload(device_permutations, permutations);
 C(cudaMemset(status, 0, 2 * sizeof(*status)));
 C(cudaMemset(payload, 0, rows * elements * sizeof(*payload)));
 size_t bytes = 0;
 C(static_cast<cudaError_t>(mgbfs_segmented_compact_wide_sender_filter_scratch_v1(rows, world * shards, &bytes)));
 auto* scratch = alloc<uint8_t>(bytes);
 // At zero hash bits owner 0 receives all four candidates from rank 1.
 // Either distinct state can win the one cache slot. Its one repeat must be
 // dropped and both copies of the other full state must pass through.
 C(static_cast<cudaError_t>(mgbfs_segmented_compact_wide_sender_filter_v1(
  0, 0, {}, 8, 0, elements, elements, 1, generators, device_parents, parent_count,
  parent_count, device_permutations, nullptr, nullptr, 0, 0, world, 1, shards, rows, 0,
  nullptr, nullptr, records, counts, status, payload, scratch, bytes, nullptr, 0, 0, rows)));
 std::array<uint32_t, 2> counts_out{}, status_out{};
 std::array<int64_t, rows * elements> states{};
 C(cudaMemcpy(counts_out.data(), counts, sizeof(counts_out), cudaMemcpyDeviceToHost));
 C(cudaMemcpy(status_out.data(), status, sizeof(status_out), cudaMemcpyDeviceToHost));
 C(cudaMemcpy(states.data(), payload, sizeof(states), cudaMemcpyDeviceToHost));
 CHECK(counts_out[0] == rows - 1 && counts_out[1] == 0);
 CHECK(status_out[0] == 0 && status_out[1] == 1);
 uint32_t first = 0, second = 0;
 for (uint32_t i = 0; i < counts_out[0]; ++i) {
  const int64_t x = states[i], y = states[counts_out[0] + i];
  if (x == 70000 && y == -300) ++first;
  if (x == -300 && y == 70000) ++second;
 }
 CHECK(first && second && first + second == counts_out[0]);
 CHECK(states[(rows - 1) * elements] == 0 && states[rows * elements - 1] == 0);
 C(cudaFree(scratch)); C(cudaFree(status)); C(cudaFree(counts)); C(cudaFree(payload));
 C(cudaFree(records)); C(cudaFree(device_permutations)); C(cudaFree(device_parents));
}

static void boundary_wide_sender_filter_collision() {
 constexpr uint32_t elements = 6, generators = elements - 1, moves = 2, count = 4;
 constexpr uint32_t world = 2, shards = 1, rows = count * moves;
 std::vector<int64_t> parents(elements * count, -300);
 parents[0] = parents[2] = parents[(elements - 1) * count + 1] = parents[(elements - 1) * count + 3] = 70000;
 std::vector<uint32_t> edges(generators), permutations(generators * elements);
 for (uint32_t edge = 0; edge < generators; ++edge) {
  edges[edge] = generators - 1 - edge;
  for (uint32_t i = 0; i < elements; ++i) permutations[edges[edge] * elements + i] = i;
  std::swap(permutations[edges[edge] * elements + edge], permutations[edges[edge] * elements + edge + 1]);
 }
 auto* device_parents = alloc<int64_t>(parents.size());
 auto* device_permutations = alloc<uint32_t>(permutations.size());
 auto* device_edges = alloc<uint32_t>(edges.size());
 auto* records = alloc<GenericRouteRecord>(rows);
 auto* payload = alloc<int64_t>(rows * elements);
 auto* counts = alloc<uint32_t>(world * shards);
 auto* status = alloc<uint32_t>(2);
 upload(device_parents, parents);
 upload(device_permutations, permutations);
 upload(device_edges, edges);
 C(cudaMemset(status, 0, 2 * sizeof(*status)));
 C(cudaMemset(payload, 0, rows * elements * sizeof(*payload)));
 size_t bytes = 0;
 C(static_cast<cudaError_t>(mgbfs_segmented_loop_free_scratch_v1(rows, world * shards, 1, &bytes)));
 auto* scratch = alloc<uint8_t>(bytes);
 // Four live remote rows, interleaved with four sentinels. Both distinct
 // states share hash zero. Only the cache winner's exact duplicate is removed.
 C(static_cast<cudaError_t>(mgbfs_segmented_compact_boundary_wide_filter_v1(
  8, elements, generators, device_parents, count, count, device_permutations, device_edges,
  moves, 0, 0, world, 1, shards, rows, nullptr, nullptr, records, counts, status, payload,
  scratch, bytes, nullptr)));
 std::array<uint32_t, 2> counts_out{}, status_out{};
 std::array<int64_t, rows * elements> states{};
 C(cudaMemcpy(counts_out.data(), counts, sizeof(counts_out), cudaMemcpyDeviceToHost));
 C(cudaMemcpy(status_out.data(), status, sizeof(status_out), cudaMemcpyDeviceToHost));
 C(cudaMemcpy(states.data(), payload, sizeof(states), cudaMemcpyDeviceToHost));
 CHECK(counts_out[0] == 3 && counts_out[1] == 0);
 CHECK(status_out[0] == 0 && status_out[1] == 1);
 uint32_t left = 0, right = 0;
 for (uint32_t row = 0; row < counts_out[0]; ++row) {
  const bool at_left = states[counts_out[0] + row] == 70000;
  const uint32_t position = at_left ? 1 : elements - 2;
  for (uint32_t i = 0; i < elements; ++i) CHECK(states[i * counts_out[0] + row] == (i == position ? 70000 : -300));
  left += at_left;
  right += !at_left;
 }
 CHECK(left && right && left + right == counts_out[0]);
 CHECK(states[counts_out[0] * elements] == 0);
 C(cudaFree(scratch)); C(cudaFree(status)); C(cudaFree(counts)); C(cudaFree(payload));
 C(cudaFree(records)); C(cudaFree(device_edges)); C(cudaFree(device_permutations)); C(cudaFree(device_parents));
}

// One physical device is sufficient to validate the producer. The
// logical bins deliberately span more than one warp. A tail and duplicate
// labels must preserve exactly the same order as stable sort by queue.
static void product_partition() {
    constexpr uint32_t p = 11, digits = 5, labels = 3, world = 3, owner = 1;
    constexpr uint32_t shards = 11, buckets = world * shards, parents = 32769;
    constexpr uint64_t high = p * p * p * p, domain = p * high;
    constexpr uint32_t rows = parents * labels;
    std::vector<uint64_t> indices(parents), program{UINT64_MAX, p, digits, labels};
    std::vector<uint32_t> mapping{2, 0, 1};
    for (uint32_t i = 0; i < parents; ++i) indices[i] = parents - i - 1;
    for (uint32_t g = 0; g < labels; ++g) {
        for (uint32_t i = 0; i < digits; ++i)
            program.push_back(g && i == digits - 1);
        for (uint32_t i = 0; i < digits; ++i)
            for (uint32_t j = 0; j < digits; ++j)
                program.push_back(i == j || (g && i == digits - 1 && j == 0));
    }
    auto begin = [](uint32_t rank) {
        return rank * (domain / world) + std::min<uint64_t>(rank, domain % world);
    };
    std::vector<std::vector<uint64_t>> oracle(buckets);
    for (uint32_t g = 0; g < labels; ++g) {
        for (uint64_t parent : indices) {
            uint64_t x = begin(owner) + parent;
            // Identity, then the same affine shear and offset twice.
            if (g) x = x % high + ((x / high + x % p + 1) % p) * high;
            uint32_t dest = 0;
            while (dest + 1 < world && begin(dest + 1) <= x) ++dest;
            const uint64_t id = (x - begin(dest)) * world + dest;
            uint64_t h = id;
            h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
            h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
            const uint32_t low = uint32_t(h ^ (h >> 31));
            const uint32_t shard = uint32_t((uint64_t(low) * shards) >> 32);
            oracle[mapping[dest] * shards + shard].push_back(id);
        }
    }
    auto* ids = alloc<uint64_t>(parents);
    auto* action = alloc<uint64_t>(program.size());
    auto* map = alloc<uint32_t>(world);
    auto* counts = alloc<uint32_t>(buckets);
    auto* error = alloc<uint32_t>(1);
    auto* output = alloc<GenericRouteRecord>(rows);
    upload(ids, indices);
    upload(action, program);
    upload(map, mapping);
    size_t bytes = 0;
    C(static_cast<cudaError_t>(mgbfs_segmented_batch_route_scratch_bytes(rows, buckets, &bytes)));
    auto* scratch = alloc<uint8_t>(bytes);
    DenseProductRankArgs product{{ids, map, domain, begin(owner+1)-begin(owner), parents,
        digits, world, owner, shards, rows, mgbfs_bitmap_mixed_rank_interval, counts, error, output},
        action, labels};
    auto run = [&](uint32_t requested, uint32_t capacity, uint32_t batch, int split = -1) {
        C(cudaMemset(output, 0xff, rows * sizeof(GenericRouteRecord)));
        C(cudaMemset(error, 0, sizeof(uint32_t)));
        product.base.parents = batch;
        product.base.queue_capacity = capacity;
        EndpointScheduleV1 schedule{};
        EndpointLaunchV1 shape{};
        ProductPartitionV1 info{};
        if (split < 0) {
            C(static_cast<cudaError_t>(mgbfs_segmented_product_partition_v1(
                &product, nullptr, 1, scratch, bytes, rows, nullptr, &schedule, &shape, requested, &info)));
        } else {
            ProductProfilesV1 profiles{};
            ProductRegisterV1 policy{&profiles, uint32_t(split)};
            // A priced subset must not trigger queries for unrelated kernels.
            if (!split) policy.inspect_mask = 1u << (2 * requested);
            C(static_cast<cudaError_t>(mgbfs_segmented_product_register_v1(
                &product, nullptr, 1, scratch, bytes, rows, nullptr, &schedule, &shape,
                nullptr, requested, &info, &policy)));
            CHECK(policy.active == uint32_t(split));
            CHECK(policy.workers == (split ? labels : 1) *
                (info.active ? std::min(batch, info.tiles * shape.warp) : batch));
            const auto& profile = profiles.mode[info.active][split];
            CHECK(profile.regs == shape.regs && profile.threads == shape.threads);
            CHECK(profiles.mode[0][0].threads && bool(profiles.mode[0][1].threads) == bool(split));
            if (!split) CHECK(!profiles.mode[1][1].threads);
            CHECK(bool(profiles.mode[1][split].threads) == bool(info.eligible));
        }
        CHECK(shape.warp && shape.threads && shape.threads % shape.warp == 0 && shape.blocks);
        CHECK(info.active == uint32_t(requested && batch == parents));
        if (info.active) {
            CHECK(info.eligible && info.cells <= rows && info.scan_bytes <= info.available_bytes);
            CHECK(uint64_t(info.tiles) * shape.warp < parents);
        }
        uint32_t status;
        C(cudaMemcpy(&status, error, sizeof(status), cudaMemcpyDeviceToHost));
        CHECK(status == uint32_t(capacity == 1));
        std::vector<GenericRouteRecord> result(rows);
        C(cudaMemcpy(result.data(), output, rows * sizeof(GenericRouteRecord), cudaMemcpyDeviceToHost));
        if (capacity == 1) {
            for (const auto& record : result) CHECK(record.hash == UINT64_MAX);
            return;
        }
        std::vector<uint32_t> sizes(buckets);
        C(cudaMemcpy(sizes.data(), counts, buckets * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t pos = 0;
        for (uint32_t i = 0; i < buckets; ++i) {
            if (batch == parents) {
                CHECK(sizes[i] == oracle[i].size());
                for (uint64_t id : oracle[i]) {
                    const GenericRouteRecord expected{id, 0, 0, 0, 0, 0};
                    CHECK(std::memcmp(&expected, &result[pos++], sizeof(expected)) == 0);
                }
            } else {
                pos += sizes[i];
            }
        }
        CHECK(pos == batch * labels);
    };
    run(0, rows, parents);
    run(1, 1, parents);
    run(1, rows, parents);
    run(1, rows, buckets - 1);  // No room for even one count cell per bucket and label.
    run(0, rows, parents, 1); // A warp straddles label boundaries.
    run(1, rows, parents, 1); // Disjoint (label, tile) counting stripes.
    run(1, 1, parents, 1);
    run(1, rows, buckets - 1, 1);
    run(1, rows, parents, 0);
    // A single exterior queue has an exact ordinal contract.
    product.base.owner_map = nullptr;
    product.base.owner = 0;
    product.base.owner_rows = domain;
    product.base.world = product.base.shards = 1;
    product.base.parents = parents;
    product.base.queue_capacity = rows;
    EndpointScheduleV1 schedule{};
    EndpointLaunchV1 shape{};
    ProductPartitionV1 info{};
    ProductRegisterV1 split{nullptr, 1};
    C(cudaMemset(error, 0, sizeof(uint32_t)));
    C(static_cast<cudaError_t>(mgbfs_segmented_product_register_v1(
        &product, nullptr, 1, scratch, bytes, rows, nullptr, &schedule, &shape, nullptr, 0, &info, &split)));
    CHECK(split.active && split.workers == rows);
    std::vector<GenericRouteRecord> emitted(rows);
    C(cudaMemcpy(emitted.data(), output, rows*sizeof(GenericRouteRecord), cudaMemcpyDeviceToHost));
    for (uint32_t label = 0; label < labels; ++label) {
        for (uint32_t i = 0; i < parents; ++i) {
            const uint64_t x = indices[i];
            const uint64_t id = label ? x % high + ((x / high + x % p + 1) % p) * high : x;
            CHECK(emitted[label * parents + i].hash == id);
        }
    }
    uint32_t status, count;
    C(cudaMemcpy(&status, error, sizeof(status), cudaMemcpyDeviceToHost));
    C(cudaMemcpy(&count, counts, sizeof(count), cudaMemcpyDeviceToHost));
    CHECK(!status && count == rows);
    C(cudaFree(scratch)); C(cudaFree(output)); C(cudaFree(error)); C(cudaFree(counts));
    C(cudaFree(map)); C(cudaFree(action)); C(cudaFree(ids));
}

int main(int argc, char** argv){int devices=0;const auto discovered=cudaGetDeviceCount(&devices);
 if(argc==2&&std::strcmp(argv[1],"--product-partition-only")==0){
  if(discovered==cudaErrorNoDevice)return 77;
  C(discovered);
  if(!devices)return 77;
  product_partition();
  puts("PRODUCT_PARTITION_PASS");return 0;
 }
 if(argc==2&&std::strcmp(argv[1],"--wide-collision-only")==0){
  if(discovered==cudaErrorNoDevice)return 77;
  C(discovered);
  if(!devices)return 77;
  wide_sender_filter_collision();
  boundary_wide_sender_filter_collision();
  puts("WIDE_SENDER_FILTER_COLLISION_PASS");return 0;
 }
 C(discovered);
 CHECK(devices>=2);
 for(int device=0;device<2;device++){C(cudaSetDevice(device));for(bool bitmap:{false,true})for(uint32_t width:{1u,8u})for(uint32_t world:{1u,2u,8u})for(uint32_t shards:{1u,4u})for(uint32_t count:{0u,1u,31u,32u,33u,513u})for(uint32_t capacity:{1u,4096u}){
  Result a=call(bitmap,0,width,world,shards,capacity,count),b=call(bitmap,1,width,world,shards,capacity,count),c=call(bitmap,2,width,world,shards,capacity,count),d=call(bitmap,3,width,world,shards,capacity,count);
  CHECK(a.counts==b.counts&&a.counts==c.counts&&a.counts==d.counts);uint64_t total=0;for(auto n:a.counts)total+=n;CHECK(total==uint64_t(count)*4);
  bool over=false;for(auto n:a.counts)over|=n>capacity;CHECK((a.error&1u)==uint32_t(over));CHECK((b.error&1u)==uint32_t(over));CHECK((c.error&1u)==uint32_t(over));
  CHECK((a.error&~1u)==0&&(b.error&~1u)==0&&(c.error&~1u)==0&&c.error==d.error);if(!over)CHECK(a.queues==b.queues&&a.queues==c.queues&&a.queues==d.queues);
 }
 for(bool bitmap:{false,true})for(uint32_t width:{1u,8u})for(uint32_t world:{1u,2u})for(int mode:{1,2,3})retry(bitmap,width,world,world==1?1:4,mode);
 for(uint32_t width:{1u,8u})for(uint32_t world:{1u,2u,8u})for(int mode:{2,3})call(true,mode,width,world,4,4096,513,0,true);
 printf("PASS batch route/count/overflow/retry/word-shard device=%d\n",device);fflush(stdout);
 }
 puts("BATCH_ROUTE_TWO_GPU_PASS");return 0;
}

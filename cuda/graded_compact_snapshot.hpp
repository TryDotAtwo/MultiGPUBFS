#pragma once
#include "previous_membership_snapshot.cuh"
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

namespace mgbfs::graded_compact_snapshot {
using namespace mgbfs::previous_snapshot_device;
using Geometry=mgbfs::ternary_snapshot::Geometry;
inline void check(cudaError_t status,const char* what){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(status));
}
template<class Codec> struct CodecLaunches {
    int count_blocks=0,count_threads=0,encode_blocks=0,encode_threads=0,
        clear_blocks=0,clear_threads=0,chunk_clear_blocks=0,chunk_clear_threads=0;
    int max_threads=0,sms=0;size_t shared=0;uint64_t tiles=0;
    bool initialize(const cudaDeviceProp& prop){
        max_threads=prop.maxThreadsPerBlock;sms=prop.multiProcessorCount;shared=prop.sharedMemPerBlock;
        bool ok=cudaOccupancyMaxPotentialBlockSize(&count_blocks,&count_threads,snapshot_count<Codec>,0,0)==cudaSuccess&&
            cudaOccupancyMaxPotentialBlockSize(&encode_blocks,&encode_threads,snapshot_encode<Codec>,0,0)==cudaSuccess&&
            cudaOccupancyMaxPotentialBlockSize(&clear_blocks,&clear_threads,snapshot_clear<Codec>,0,0)==cudaSuccess;
        if(!ok||count_blocks<=0||count_threads<32||count_threads%32||encode_blocks<=0||
            encode_threads<32||encode_threads%32||clear_blocks<=0||clear_threads<32||clear_threads%32){
            cudaGetLastError();return false;
        }
        tiles=std::min({uint64_t(count_blocks)*count_threads/32,uint64_t(encode_blocks)*encode_threads/32,
                        uint64_t(clear_blocks)*clear_threads/32});
        auto status=cudaOccupancyMaxPotentialBlockSize(&chunk_clear_blocks,&chunk_clear_threads,
                    snapshot_chunk_clear<Codec>,0,0);
        if(status!=cudaSuccess||chunk_clear_blocks<=0||chunk_clear_threads<32||chunk_clear_threads%32){
            cudaGetLastError();chunk_clear_blocks=chunk_clear_threads=0;
        }
        return tiles!=0;
    }
};
template<class Codec> struct CodecPlan {
    Geometry geometry{};ChunkLaunch chunk{};
    bool admit(uint64_t domain,uint64_t p,uint64_t words,uint64_t bytes,const CodecLaunches<Codec>& launch){
        if(!p)return true;
        return mgbfs::ternary_snapshot::choose(domain,p,words,launch.tiles,bytes,geometry);
    }
    void prepare(uint32_t* buffer,uint64_t capacity,const uint32_t* arena,uint64_t words,
                 Counter* error,const CodecLaunches<Codec>& launch, unsigned previous=1,Codec codec={}){
        const auto g=geometry;if(!g.count)return;
        if(launch.chunk_clear_blocks&&choose_chunk_launch<Codec>(g,words,capacity,
                    launch.max_threads,launch.shared,launch.sms,chunk)){
            auto* header=reinterpret_cast<Counter*>(buffer);
            auto* descriptors=reinterpret_cast<SnapshotChunk*>(header+2);
            auto* payload=reinterpret_cast<uint32_t*>(descriptors+chunk.geometry.chunks);
            check(cudaMemset(header,0,2*sizeof(Counter)),"graded snapshot header");
            check(cudaMemset(error,0,sizeof(Counter)),"graded snapshot error");
            snapshot_chunk_encode<Codec><<<chunk.blocks,chunk.threads,chunk.shared>>>(
                chunk.geometry,previous,arena,words,header,descriptors,payload,error,codec);
            check(cudaGetLastError(),"graded chunk encode");
            Counter got[2]{},errors=0;
            check(cudaMemcpy(got,header,sizeof(got),cudaMemcpyDeviceToHost),"graded chunk count");
            check(cudaMemcpy(&errors,error,sizeof(errors),cudaMemcpyDeviceToHost),"graded chunk error");
            if(errors||got[1]!=g.count||got[0]>chunk.geometry.payload_words)
                throw std::runtime_error("graded compressed snapshot encode mismatch");
            return;
        }
        auto* offsets=reinterpret_cast<uint64_t*>(buffer);
        auto* low=reinterpret_cast<uint32_t*>(offsets+g.tiles+1);auto* high=low+g.low_words;
        snapshot_count<Codec><<<launch.count_blocks,launch.count_threads>>>(g,previous,arena,words,offsets,codec);
        check(cudaGetLastError(),"graded snapshot count launch");
        std::vector<uint64_t> prefix(g.tiles+1,0);
        check(cudaMemcpy(prefix.data()+1,offsets+1,g.tiles*sizeof(uint64_t),cudaMemcpyDeviceToHost),"graded snapshot count");
        for(uint64_t t=1;t<=g.tiles;++t){
            if(prefix[t]>g.count-prefix[t-1])throw std::runtime_error("graded snapshot count mismatch");
            prefix[t]+=prefix[t-1];
        }
        if(prefix.back()!=g.count)throw std::runtime_error("graded snapshot count mismatch");
        check(cudaMemcpy(offsets,prefix.data(),prefix.size()*sizeof(uint64_t),cudaMemcpyHostToDevice),"graded prefix");
        check(cudaMemset(low,0,size_t(g.low_words+g.high_words)*sizeof(uint32_t)),"graded snapshot payload");
        check(cudaMemset(error,0,sizeof(Counter)),"graded snapshot error");
        snapshot_encode<Codec><<<launch.encode_blocks,launch.encode_threads>>>(g,previous,arena,words,offsets,low,high,error,codec);
        check(cudaGetLastError(),"graded snapshot encode");
        Counter errors=0;check(cudaMemcpy(&errors,error,sizeof(errors),cudaMemcpyDeviceToHost),"graded snapshot error");
        if(errors)throw std::runtime_error("graded snapshot encode mismatch");
    }
    void clear(const uint32_t* buffer,uint32_t* arena,uint64_t words,Counter* error,const CodecLaunches<Codec>& launch,unsigned previous=1,Codec codec={})const{
        const auto g=geometry;if(!g.count)return;
        check(cudaMemset(error,0,sizeof(Counter)),"graded snapshot clear error");
        if(chunk.geometry.chunks){
            const auto* header=reinterpret_cast<const Counter*>(buffer);
            const auto* descriptors=reinterpret_cast<const SnapshotChunk*>(header+2);
            const auto* payload=reinterpret_cast<const uint32_t*>(descriptors+chunk.geometry.chunks);
            snapshot_chunk_clear<Codec><<<launch.chunk_clear_blocks,launch.chunk_clear_threads>>>(
                chunk.geometry,previous,arena,words,descriptors,payload,error,codec);
        }else{
            const auto* offsets=reinterpret_cast<const uint64_t*>(buffer);
            const auto* low=reinterpret_cast<const uint32_t*>(offsets+g.tiles+1);const auto* high=low+g.low_words;
            snapshot_clear<Codec><<<launch.clear_blocks,launch.clear_threads>>>(g,previous,arena,words,offsets,low,high,error,codec);
        }
        check(cudaGetLastError(),"graded snapshot clear");
        Counter errors=0;check(cudaMemcpy(&errors,error,sizeof(errors),cudaMemcpyDeviceToHost),"graded snapshot clear error");
        if(errors)throw std::runtime_error("graded snapshot clear mismatch");
    }
};
using Launches=CodecLaunches<BitmapCodec>;
using Plan=CodecPlan<BitmapCodec>;
}

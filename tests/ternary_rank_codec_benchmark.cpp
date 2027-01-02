#include "ternary_permutation_index.hpp"
#include "ternary_rank_plane_reference.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
using namespace mgbfs::ternary_permutation;
void old_decode(const Chart& chart,uint64_t rank,uint8_t* values){
    uint8_t counts[max_degree];std::copy_n(chart.counts,chart.labels,counts);
    uint64_t M=chart.domain;
    for(unsigned i=0;i<chart.n;++i){
        for(unsigned token=0;token<chart.labels;++token){
            uint64_t block=part(M,counts[token],chart.n-i);
            if(rank>=block){rank-=block;continue;}
            values[i]=uint8_t(token);--counts[token];M=block;break;
        }
    }
}
uint64_t old_encode(const Chart& chart,const uint8_t* values,const uint8_t* move){
    uint8_t counts[max_degree];std::copy_n(chart.counts,chart.labels,counts);
    uint64_t M=chart.domain,rank=0;
    for(unsigned i=0;i<chart.n;++i){
        unsigned token=values[move[i]],lower=0;
        for(unsigned j=0;j<token;++j)lower+=counts[j];
        rank+=part(M,lower,chart.n-i);M=part(M,counts[token],chart.n-i);--counts[token];
    }
    return rank;
}
void planes_decode(const PlaneChart& chart,uint64_t rank,uint8_t* values){
    if(chart.labels==chart.n){decode_distinct(chart,rank,values);return;}
    switch(chart.plane_count){
        case 1:decode_multiset<1>(chart,rank,values);break;
        case 2:decode_multiset<2>(chart,rank,values);break;
        case 3:decode_multiset<3>(chart,rank,values);break;
        case 4:decode_multiset<4>(chart,rank,values);break;
        default:decode_multiset<5>(chart,rank,values);break;
    }
}
uint64_t planes_encode(const PlaneChart& chart,const uint8_t* values,const uint8_t* move){
    if(chart.labels==chart.n)return encode_distinct(chart,values,move);
    switch(chart.plane_count){
        case 1:return encode_multiset<1>(chart,values,move);
        case 2:return encode_multiset<2>(chart,values,move);
        case 3:return encode_multiset<3>(chart,values,move);
        case 4:return encode_multiset<4>(chart,values,move);
        default:return encode_multiset<5>(chart,values,move);
    }
}
int main(){
    PlaneChart chart{};unsigned labels=0;
    if(!(std::cin>>chart.n>>chart.labels>>labels)||chart.n<2||chart.n>max_degree)return 1;
    for(unsigned i=0;i<chart.labels;++i){unsigned c;std::cin>>c;chart.counts[i]=uint8_t(c);}
    std::vector<uint8_t> moves(chart.n*labels);
    for(auto& v:moves){unsigned x;std::cin>>x;v=uint8_t(x);}
    chart.domain=mgbfs::graded_permutation::factorial(chart.n);
    for(unsigned i=0;i<chart.labels;++i)chart.domain/=mgbfs::graded_permutation::factorial(chart.counts[i]);
    initialize_chart(chart);
    std::mt19937_64 rng(83791);std::vector<uint64_t> ids(100000);
    for(auto& v:ids)v=rng()%chart.domain;
    auto run=[&](unsigned mode){
        auto start=std::chrono::steady_clock::now();uint64_t checksum=0;
        for(auto id:ids){
            uint8_t values[max_degree]{};
            if(mode==0)old_decode(chart,id,values);
            else if(mode==1)planes_decode(chart,id,values);
            else if(chart.labels!=chart.n)decode_scaled(chart,id,values);
            else decode(chart,id,values);
            for(unsigned j=0;j<labels;++j){
                const auto* row=moves.data()+j*chart.n;
                checksum+=mode==0?old_encode(chart,values,row):(mode==1||mode==3)?planes_encode(chart,values,row):encode(chart,values,row);
            }
        }
        double duration=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        return std::pair{checksum,duration};
    };
    auto before=run(0),after=run(1),scaled=run(2),scaled_planes=run(3);
    if(before.first!=after.first||before.first!=scaled.first||before.first!=scaled_planes.first)return 2;
    // Exact matched per-rank controls, not only checksums.
    uint64_t old_blocks=0,new_boundaries=0;
    for(auto id:ids){
        uint8_t a[max_degree]{},b[max_degree]{};old_decode(chart,id,a);decode(chart,id,b);
        if(!std::equal(a,a+chart.n,b))return 3;
        if(chart.labels!=chart.n){uint8_t c[max_degree]{};decode_scaled(chart,id,c);if(!std::equal(a,a+chart.n,c))return 5;}
        for(unsigned j=0;j<labels;++j){const auto* row=moves.data()+j*chart.n;
            if(old_encode(chart,a,row)!=encode(chart,b,row)||old_encode(chart,a,row)!=planes_encode(chart,b,row))return 4;}
        for(unsigned i=0;i<chart.n;++i)old_blocks+=unsigned(a[i])+1;
        if(chart.labels!=chart.n){
            uint8_t counts[max_degree];std::copy_n(chart.counts,chart.labels,counts);
            uint64_t M=chart.domain;
            for(unsigned i=0;i<chart.n&&M>1;++i){
                unsigned lo=0,hi=chart.labels,token=a[i];
                while(lo<hi){unsigned mid=(lo+hi)/2;++new_boundaries;if(token<=mid)hi=mid;else lo=mid+1;}
                new_boundaries+=2;
                M=part(M,counts[token],chart.n-i);--counts[token];
            }
        }
    }
    std::cout<<"domain "<<chart.domain<<" controls "<<ids.size()<<" labelled "<<ids.size()*labels
             <<" old_blocks "<<old_blocks<<" new_multinomial_boundaries "<<new_boundaries
             <<" old_seconds "<<before.second<<" planes_seconds "<<after.second<<" scaled_scan_seconds "<<scaled.second<<" scaled_planes_seconds "<<scaled_planes.second
             <<" checksum "<<before.first<<'\n';
}

#pragma once
#include "lifted_tuple_grade_index.hpp"
#include <algorithm>
#include <map>
#include <stdexcept>
#include <utility>
namespace mgbfs::lifted_tuple_grade {
struct ReturnVerifier {
    using Edge=std::pair<uint32_t,uint32_t>;
    using Row=std::vector<Edge>;
    const Chart& c;
    const uint64_t work_limit,node_limit;
    bool (*stop)(void*);void* context;
    uint64_t work=0;
    std::vector<Row> rows{{}};
    std::vector<uint32_t> levels;
    std::vector<std::map<Row,uint32_t>> tables;
    std::vector<uint32_t> identity,starts;
    std::map<Edge,uint32_t> products;
    ReturnVerifier(const Chart& chart,uint64_t w,uint64_t nodes,bool (*s)(void*),void* ctx):
      c(chart),work_limit(w),node_limit(nodes),stop(s),context(ctx),levels{chart.n},tables(chart.n),identity(chart.n+1){}
    void add(uint64_t k){
        if((stop&&stop(context))||k>work_limit-work)throw std::runtime_error("lifted return proof deferred");
        work+=k;
    }
    uint32_t intern(unsigned i,Row row){
        add(row.size());auto& table=tables[i];auto it=table.find(row);if(it!=table.end())return it->second;
        if(rows.size()>=node_limit||rows.size()>=UINT32_MAX)throw std::runtime_error("lifted return proof deferred");
        uint32_t id=uint32_t(rows.size());table.emplace(row,id);rows.push_back(std::move(row));levels.push_back(i);return id;
    }
    uint32_t compose(uint32_t a,uint32_t b){
        add(1);auto i=levels[a];if(i!=levels[b])throw std::logic_error("lifted return level");
        if(a==identity[i])return b;if(b==identity[i])return a;
        const Edge key{a,b};auto it=products.find(key);if(it!=products.end())return it->second;
        Row row;row.reserve(c.radices[i]);
        for(unsigned d=0;d<c.radices[i];++d){
            auto [y,q]=rows[b][d];auto [z,p]=rows[a][y];
            row.emplace_back(z,compose(p,q));
        }
        auto result=intern(i,std::move(row));products.emplace(key,result);return result;
    }
    uint32_t power(uint32_t a,uint64_t k){
        auto result=identity[0];
        while(k){add(1);if(k&1)result=compose(a,result);k/=2;if(k)a=compose(a,a);}
        return result;
    }
    std::vector<uint32_t> import_chart(const Chart& other){
        std::vector<uint32_t> canonical(other.states);
        for(unsigned k=c.n;k;--k){unsigned i=k-1;
            for(unsigned s=1;s<other.states;++s)if(other.levels[s]==i){
                Row row;row.reserve(c.radices[i]);
                for(unsigned d=0;d<c.radices[i];++d){uint64_t e=uint64_t(other.offsets[s])+d;
                    row.emplace_back(other.edges[2*e],canonical[other.edges[2*e+1]]);}
                canonical[s]=intern(i,std::move(row));}}
        std::vector<uint32_t> out;
        for(unsigned j=0;j<other.labels;++j)out.push_back(canonical[other.starts[j]]);
        return out;
    }
    bool verify_pair(const Chart& other){
        if(other.n!=c.n||other.m!=c.m||other.labels!=c.labels||starts.size()!=c.labels)return false;
        for(unsigned i=0;i<c.n;++i)if(other.radices[i]!=c.radices[i])return false;
        auto fwd=import_chart(other);
        for(unsigned j=0;j<c.labels;++j)
            if(compose(starts[j],fwd[j])!=identity[0]||compose(fwd[j],starts[j])!=identity[0])return false;
        return true;
    }
    void initialize(){
        for(unsigned k=c.n;k;--k){unsigned i=k-1;Row row;row.reserve(c.radices[i]);
            for(unsigned d=0;d<c.radices[i];++d)row.emplace_back(d,identity[i+1]);
            identity[i]=intern(i,std::move(row));}
        starts=import_chart(c);
    }
    bool verify_words(const uint64_t* witness,uint64_t count,unsigned history){
        if(!witness||!history||history==UINT32_MAX)return false;
        initialize();uint64_t at=0,largest=0;
        for(unsigned j=0;j<c.labels;++j){
            add(1);if(at>=count)return false;uint64_t len=witness[at++];
            if(!len||len>=uint64_t(history)*c.m||(len+1)%c.m||len>count-at)return false;
            uint32_t b=identity[0];
            for(uint64_t k=len;k;--k){
                auto label=witness[at+k-1];if(label>=c.labels)return false;
                b=compose(starts[label],b);
            }
            at+=len;
            if(compose(starts[j],b)!=identity[0]||compose(b,starts[j])!=identity[0])return false;
            largest=std::max(largest,len);
        }
        return at==count&&(largest+1)/c.m==history;
    }
    bool verify(const uint64_t* witness,unsigned history){
        if(!witness||!history||history==UINT32_MAX)return false;
        initialize();
        uint64_t largest=0;
        for(unsigned j=0;j<c.labels;++j){
            auto a=starts[j];auto kind=witness[2*uint64_t(j)],v=witness[2*uint64_t(j)+1];
            uint64_t length;
            if(kind==1){if(c.m!=2||v>=c.labels)return false;length=1;auto b=starts[v];
                if(compose(b,a)!=identity[0]||compose(a,b)!=identity[0])return false;
            }else if(kind==0){
                if(!v||v>=uint64_t(history)*c.m||(v+1)%c.m)return false;length=v;
                if(power(a,v+1)!=identity[0])return false;
            }else return false;
            largest=std::max(largest,length);
        }
        return (largest+1)/c.m==history;
    }
};
}

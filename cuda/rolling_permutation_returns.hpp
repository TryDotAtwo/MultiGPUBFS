#pragma once
#include <cstdint>
#include <vector>
#include <algorithm>
namespace mgbfs::rolling_permutation_returns {
// Rows have independently passed permutation and odd parity checks.
// Each word acts on all active positions; both inverse orders must
// give identity. Stream length and every label are explicitly checked.
inline bool verify(const std::vector<std::vector<uint8_t>>& labels,unsigned n,
    const uint64_t* words,uint64_t count,unsigned history,bool (*stop)(void*)=nullptr,
    void* context=nullptr){
    if(!words||history<=1||labels.empty()||!n)return false;
    uint64_t at=0,largest=0;
    for(unsigned j=0;j<labels.size();++j){
        if(at>=count||(stop&&stop(context)))return false;
        const uint64_t len=words[at++];
        if(!len||len>=2*uint64_t(history)||!(len&1)||len>count-at)return false;
        std::vector<uint8_t> a(n),b(n);
        for(unsigned i=0;i<n;++i)a[i]=uint8_t(i);
        for(uint64_t k=0;k<len;++k){
            if((stop&&stop(context))||words[at]>=labels.size())return false;
            const auto& step=labels[words[at++]];
            for(unsigned i=0;i<n;++i)b[i]=a[step[i]];
            a.swap(b);
        }
        for(unsigned i=0;i<n;++i)if(a[labels[j][i]]!=i||labels[j][a[i]]!=i)return false;
        largest=std::max(largest,len);
    }
    return at==count&&(largest+1)/2==history;
}
}

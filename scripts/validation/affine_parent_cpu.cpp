// Host exercise of the exact device header. Only CUDA intrinsics are substituted.
// Compile on the Linux build host with g++ -std=c++17 -I. -O2.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
#define __device__
#define __forceinline__ inline
static unsigned __clz(unsigned x) { return __builtin_clz(x); }
static uint64_t __umul64hi(uint64_t a, uint64_t b) {
    return uint64_t((__uint128_t(a)*b) >> 64);
}
#include "cuda/bitmap_affine_parent.cuh"

using Words = std::vector<uint64_t>;

static void check(uint64_t p, uint32_t r, uint64_t size) {
    // All changed digits refer to the unmodified input, including a
    // dependency on an earlier destination. Another label is identity.
    Words dense{UINT64_MAX,p,r,2}, sparse{UINT64_MAX-2,p,r,2,7,0,0};
    Words bias(r), matrix(r*r);
    for (uint32_t i=0; i<r; ++i) {
        bias[i] = (i%2 ? 0 : p-1);
        matrix[i*r+i] = 1;
        if (i%3 != 1) matrix[i*r+(i+1)%r] = (i+2)%p;
        if (i && i%3) matrix[i*r] = p-1;
    }
    dense.insert(dense.end(),bias.begin(),bias.end());
    dense.insert(dense.end(),matrix.begin(),matrix.end());
    dense.resize(dense.size()+r+r*r);
    for (uint32_t i=0; i<r; ++i) dense[4+r+r*r+r+i*r+i] = 1;
    sparse.push_back(0);
    for (uint32_t i=0; i<r; ++i) if(bias[i]) {
        ++sparse[7];
        sparse.insert(sparse.end(),{i,bias[i]});
    }
    auto count = sparse.size();
    sparse.push_back(0);
    for (uint32_t i=0; i<r; ++i) {
        Words terms;
        for(uint32_t j=0; j<r; ++j) {
            uint64_t c=(matrix[i*r+j]+p-(i==j))%p;
            if (c) terms.insert(terms.end(),{j,c});
        }
        if(!terms.empty()) {
            ++sparse[count];
            sparse.insert(sparse.end(),{i,terms.size()/2});
            sparse.insert(sparse.end(),terms.begin(),terms.end());
        }
    }
    sparse[5]=sparse.size();
    sparse.insert(sparse.end(),{0,0});
    sparse[6]=sparse.size();
    assert(sparse.size()<=8192);
    for (uint64_t rank: Words{0,1,size/2,size-1,size-p,p-1}) {
        auto parent=bitmap_affine_parent(sparse.data(),rank);
        auto full=bitmap_affine_parent(dense.data(),rank);
        uint64_t source=rank, expected=0, stride=1;
        Words digits;
        for(uint32_t i=0; i<r; ++i) {
            digits.push_back(source%p);
            source/=p;
            assert(parent.digit(i)==digits.back());
        }
        for(uint32_t i=0; i<r; ++i) {
            __uint128_t x=bias[i];
            for(uint32_t j=0; j<r; ++j) x+=__uint128_t(matrix[i*r+j])*digits[j];
            expected+=uint64_t(x%p)*stride;
            stride*=p;
        }
        assert(bitmap_parent_affine_move(dense.data(),0,full)==expected);
        assert(bitmap_parent_sparse_move(sparse.data(),0,rank,parent)==expected);
        assert(bitmap_parent_affine_move(dense.data(),1,full)==rank);
        assert(bitmap_parent_sparse_move(sparse.data(),1,rank,parent)==rank);
        assert(bitmap_parent_sparse_move(sparse.data(),2,rank,parent)==UINT64_MAX);
        for (auto x: Words{0,p-1,p,p+1,UINT64_MAX,UINT64_MAX-(UINT64_MAX%p)}) {
            uint64_t q=x;
            const auto digit=parent.take(q);
            assert(q==x/p && digit==x%p);
        }
    }
    assert(!bitmap_affine_parent(sparse.data(),size).p);
    auto parent=bitmap_affine_parent(sparse.data(),0);
    sparse[6]--;
    assert(bitmap_parent_sparse_move(sparse.data(),1,0,parent)==UINT64_MAX);
    sparse[4]=UINT64_MAX;
    assert(bitmap_parent_sparse_move(sparse.data(),0,0,parent)==UINT64_MAX);
}

int main() {
    // Both sides of every representable digit-width transition. The
    // shortest and longest ranks expose empty/partial upper words.
    for(unsigned b=1; b<=31; ++b) {
        for(uint64_t p: Words{(1ull<<(b-1))+1, (1ull<<b)-1}) {
            if(p<2) continue;
            uint32_t r=1;
            uint64_t total=p;
            while(total<=UINT64_MAX/p) { total*=p; ++r; }
            check(p,1,p);
            check(p,r,total);
            if(r>2) check(p,r-1,total/p);
        }
    }
    std::puts("AFFINE_PARENT_REFERENCE_OK");
}

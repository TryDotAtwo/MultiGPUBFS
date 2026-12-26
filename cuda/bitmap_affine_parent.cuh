#pragma once
#include <stdint.h>

// From p^r <= 2^64 follows ceil(r/2) * ceil(log2 p) <= 64.
// At widths 1 and 2 use r <= 64. At width b >= 3, p > 2^(b-1)
// implies r*b < 64*b/(b-1) <= 96. Rounding r up to even adds at
// most b <= 31 bits. Interleave digits across two scalar words.
// Every dynamic lookup stays inside a single word.
struct BitmapAffineParent {
    uint64_t even, odd, reciprocal;
    uint32_t p, bits;

    // q0 = floor(x * floor((2^64-1)/p) / 2^64) <= floor(x/p).
    // Before flooring the shortfall is at most x/2^64 < 1.
    // Thus q0*p cannot overflow and a single correction suffices.
    __device__ __forceinline__ uint32_t take(uint64_t& x) const {
        const uint64_t q = __umul64hi(x, reciprocal);
        const uint64_t rest = x - q * p;
        const bool fix = rest >= p;
        x = q + fix;
        return uint32_t(fix ? rest - p : rest);
    }
    __device__ __forceinline__ uint32_t digit(uint32_t i) const {
        const uint64_t word = (i & 1) ? odd : even;
        return uint32_t(word >> ((i >> 1) * bits)) & ((1u << bits) - 1);
    }
    __device__ __forceinline__ uint32_t add(uint32_t value, uint32_t a) const {
        const uint32_t sum = value + a;  // both digits below p < 2^31
        return sum < p ? sum : sum - p;
    }
    __device__ __forceinline__ uint32_t term(uint32_t value, uint32_t c, uint32_t input) const {
        if (c == 1) return add(value, input);
        if (c == p - 1) return value >= input ? value - input : value + p - input;
        uint64_t product = value + uint64_t(c) * input;  // below p^2
        return take(product);
    }
};

__device__ __forceinline__ BitmapAffineParent bitmap_affine_parent(
        const uint64_t* program, uint64_t rank) {
    BitmapAffineParent parent{};
    if (program[0] != UINT64_MAX && program[0] != UINT64_MAX-2) return parent;
    if (program[1] < 2 || program[1] >= (1ull << 31) || program[2] > 64) return parent;
    const uint32_t p = uint32_t(program[1]), r = uint32_t(program[2]);
    const uint32_t bits = 32u - __clz(p - 1);
    if (((r + 1) >> 1) * bits > 64) return parent;
    parent.p = p;
    parent.bits = bits;
    parent.reciprocal = UINT64_MAX / p;
    for (uint32_t i = 0; i < r; i += 2) {
        const uint32_t shift = (i >> 1) * bits;
        parent.even |= uint64_t(parent.take(rank)) << shift;
        if (i + 1 < r) parent.odd |= uint64_t(parent.take(rank)) << shift;
    }
    if (rank) parent.p = 0;
    return parent;
}

// [UINT64_MAX,p,r,G], followed by each original label's c[r], M[r*r].
__device__ __forceinline__ uint64_t bitmap_parent_affine_move(
        const uint64_t* program, uint32_t move, const BitmapAffineParent& parent) {
    if (!parent.p || move >= program[3]) return UINT64_MAX;
    const uint32_t r = uint32_t(program[2]);
    const uint64_t* delta = program + 4 + uint64_t(move) * (r + uint64_t(r) * r);
    const uint64_t* matrix = delta + r;
    uint64_t target = 0, stride = 1;
    for (uint32_t i = 0; i < r; ++i) {
        if (delta[i] >= parent.p) return UINT64_MAX;
        uint32_t value = uint32_t(delta[i]);
        for (uint32_t j = 0; j < r; ++j) {
            const uint64_t c = matrix[uint64_t(i) * r + j];
            if (c >= parent.p) return UINT64_MAX;
            if (c) value = parent.term(value, uint32_t(c), parent.digit(j));
        }
        target += uint64_t(value) * stride;
        if (i + 1 < r) stride *= parent.p;
    }
    return target;
}

// [UINT64_MAX-2,p,r,G,offsets[G+1]], followed by each label's
// [nbias,(dst,c)*nbias,nrows,(dst,nnz,(src,c)*nnz)*nrows].
// Merge the increasing bias and (M-I) streams. Replace only their
// destination digits. Every source digit still comes from the parent.
__device__ __forceinline__ uint64_t bitmap_parent_sparse_move(
        const uint64_t* program, uint32_t move, uint64_t rank,
        const BitmapAffineParent& parent) {
    if (!parent.p || program[2] > 63 || program[3] > 8187 || move >= program[3])
        return UINT64_MAX;
    const uint32_t r = uint32_t(program[2]);
    const uint64_t begin = program[4 + move], end = program[5 + move];
    if (begin < program[3] + 5 || begin > 8192 || end < begin + 2 || end > 8192)
        return UINT64_MAX;
    const uint64_t nbias = program[begin];
    if (nbias > r || end - begin < 2 + 2*nbias) return UINT64_MAX;
    uint32_t bias = uint32_t(begin) + 1;
    const uint32_t bias_end = bias + 2 * uint32_t(nbias);
    uint32_t at = bias_end;
    uint64_t rows = program[at++];
    if (rows > r) return UINT64_MAX;
    uint64_t target = rank, stride = 1;
    uint32_t digit = 0;
    while (bias < bias_end || rows) {
        if (rows && end - at < 2) return UINT64_MAX;
        const uint64_t b = bias < bias_end ? program[bias] : r;
        const uint64_t a = rows ? program[at] : r;
        const uint64_t dst = a < b ? a : b;
        if (dst < digit || dst >= r) return UINT64_MAX;
        while (digit < dst) {
            stride *= parent.p;
            ++digit;
        }
        const uint32_t old = parent.digit(digit);
        uint32_t value = old;
        if (b == dst) {
            const uint64_t c = program[bias + 1];
            if (!c || c >= parent.p) return UINT64_MAX;
            value = parent.add(value, uint32_t(c));
            bias += 2;
        }
        if (a == dst) {
            const uint64_t count = program[at + 1];
            at += 2;
            if (!count || count > r || end - at < 2 * count) return UINT64_MAX;
            uint64_t previous = 0;
            for (uint32_t j = 0; j < count; ++j) {
                const uint64_t src = program[at++], c = program[at++];
                if (src >= r || (j && src <= previous) || !c || c >= parent.p)
                    return UINT64_MAX;
                previous = src;
                value = parent.term(value, uint32_t(c), parent.digit(uint32_t(src)));
            }
            --rows;
        }
        // Zeroing the old digit is nonnegative. Filling it with any
        // canonical digit preserves the validated rank range.
        target = target - uint64_t(old) * stride + uint64_t(value) * stride;
        if (++digit < r) stride *= parent.p;
    }
    return at == end ? target : UINT64_MAX;
}

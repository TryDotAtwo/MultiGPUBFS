#pragma once
#include "bitmap_pack4.cuh"
#include "bitmap_owner_page.cuh"
#include "permutation_bitmap.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#ifdef MGBFS_PACK4_FAULT_DIAGNOSTICS
#include <cstdio>
#endif

template<class A> struct BitmapSuffixAccessor {
    const A& source;
    uint32_t elements, suffix;

    __device__ __forceinline__ int64_t value(uint32_t row, uint32_t element) const {
        return source.value(row, mgbfs_suffix_coordinate(element, elements, suffix));
    }
};

// Experimental accessor only: the caller must validate before ranking.
// Error is thread-owned (not a shared error accumulator). Packed storage,
// descriptor, generators and input pointers must remain immutable for the
// duration of a kernel.
struct BitmapPack4Action {
    uint32_t elements, generators, count;
    const uint64_t* parents;
    const uint32_t* permutations;
    MgbfsPack4Dictionary dictionary;
#ifdef MGBFS_PACK4_FAULT_DIAGNOSTICS
    uint32_t rank_id = UINT32_MAX;
#endif

    __device__ __forceinline__ bool valid(uint32_t child, uint32_t* error) const {
        bool ok = elements == dictionary.elements &&
                  mgbfs_pack4_valid(dictionary) && generators && parents &&
                  permutations && uint64_t(child) < uint64_t(count) * generators;
        if (ok) {
            const uint64_t word = parents[child / generators];
            ok = mgbfs_pack4_valid_word(dictionary, word);
            uint64_t used = 0;
            const uint64_t start = uint64_t(child % generators) * elements;
            for (uint32_t e = 0; ok && e < elements; ++e) {
                const uint32_t src = permutations[start + e];
                if (src >= elements || (used & (uint64_t(1) << src))) {
                    ok = false;
                } else {
                    used |= uint64_t(1) << src;
                }
            }
        }
        if (!ok && error) *error |= 8u;
        return ok;
    }

    __device__ __forceinline__ int64_t value(uint32_t child, uint32_t element) const {
        if (!parents || !permutations || !generators || element >= elements ||
            elements != dictionary.elements || !elements || elements > 64 ||
            !dictionary.distinct || dictionary.distinct > elements ||
            uint64_t(child) >= uint64_t(count) * generators) return 0;
        const uint32_t source = permutations[uint64_t(child % generators) * elements + element];
        if (source >= elements) return 0;
        const uint64_t word = parents[child / generators];
        const uint32_t width = mgbfs_pack4_width(dictionary);
        const uint32_t ordinal = uint32_t((word >> (source * width)) & ((1u << width) - 1));
        if (ordinal >= dictionary.distinct) return 0;
        return dictionary.symbols[ordinal];
    }

    // Consecutive IDs interleave the two orientations of the two highest
    // symbols. Until the first of them is chosen, a smaller symbol has
    // half as many completions as in the ordinary Lehmer order.
    __device__ __forceinline__ bool rank_relative_order(uint32_t child, uint64_t* out) const {
        const uint64_t word = parents[child / generators];
        if (elements < mgbfs_pack4_elements && (word >> (mgbfs_pack4_bits * elements)) != 0) return false;
        const uint32_t* permutation = permutations + uint64_t(child % generators) * elements;
        uint32_t used = 0;
        uint32_t owner = 0;
        uint64_t rank = 0;
        uint64_t prefix = 0;
        const uint32_t pair = 3u << (elements - 2);
        for (uint32_t element = 0; element < elements; ++element) {
            const uint32_t source = permutation[element];
            if (source >= elements) return false;
            const uint32_t ordinal = (word >> (4 * source)) & 15u;
            const uint32_t bit = 1u << ordinal;
            if (ordinal >= elements || (used & bit)) return false;
            const uint32_t remaining = elements - element;
            if ((bit & pair) && !(used & pair)) {
                owner = uint32_t(ordinal == elements - 1);
                prefix = ((rank * remaining + remaining - 2) * mgbfs_bitmap_factorials[remaining - 1]) / 2;
                rank = 0;
            } else {
                rank = rank * remaining + ordinal - __popc(used & (bit - 1));
            }
            used |= bit;
        }
        *out = 2 * (prefix + rank) + owner;
        return true;
    }

    // The launch ABI has already validated the dictionary and shape. For a
    // full distinct domain the packed ordinals are Lehmer digits' inputs.
    // Product domains and multisets still use the checked value-based rank.
    template<bool Reorder = false>
    __device__ __forceinline__ bool rank_candidate(const BitmapDeviceDomain& domain,
                                                    uint32_t child, uint64_t* out
#ifdef MGBFS_PACK4_FAULT_DIAGNOSTICS
                                                    , uint32_t* error
#endif
                                                    , uint32_t suffix = 0) const {
#ifdef MGBFS_PACK4_FAULT_DIAGNOSTICS
        const auto reject = [&](const char* reason, uint64_t word, uint32_t element,
                                uint32_t source, uint64_t observed) {
            if (!(atomicOr(error, 8u) & 8u)) {
                printf("MGBFS_PACK4_ROUTE_FAULT rank=%u reason=%s child=%u parent=%u span=%u "
                       "base=%p generator=%u element=%u source=%u observed=%llu "
                       "word=%016llx total=%llu\n", rank_id, reason, child, child / generators,
                       count, static_cast<const void*>(parents), child % generators, element, source,
                       static_cast<unsigned long long>(observed),
                       static_cast<unsigned long long>(word),
                       static_cast<unsigned long long>(domain.total));
            }
            return false;
        };
#else
        const auto reject = [](const char*, uint64_t, uint32_t, uint32_t, uint64_t) { return false; };
#endif
        if (elements <= mgbfs_pack4_elements && elements == dictionary.distinct && domain.distinct == elements) {
            const uint64_t word = parents[child / generators];
            if (elements < mgbfs_pack4_elements && (word >> (mgbfs_pack4_bits * elements)) != 0)
                return reject("padding", word, elements, elements, word >> (mgbfs_pack4_bits * elements));
            const uint32_t* permutation = permutations + uint64_t(child % generators) * elements;
            uint32_t used = 0;
            uint64_t rank = 0, total = 1;
            for (uint32_t element = 0; element < elements; ++element) {
                const uint32_t column = Reorder ? mgbfs_suffix_coordinate(element, elements, suffix) : element;
                const uint32_t source = permutation[column];
                if (source >= elements) return reject("permutation_source", word, element, source, source);
                const uint32_t multiplicity = domain.counts[element];
                if (multiplicity != 1) return reject("domain_count", word, element, source, multiplicity);
                const uint32_t ordinal = (word >> (4 * source)) & 15u;
                if (ordinal >= elements) return reject("ordinal_range", word, element, source, ordinal);
                const uint32_t bit = 1u << ordinal;
                if (used & bit) return reject("duplicate_ordinal", word, element, source, ordinal);
                if (dictionary.symbols[ordinal] != domain.symbols[ordinal]) {
                    if constexpr (!Reorder) {
                        if (valid(child, nullptr) && bitmap_rank(domain, *this, child, out)) return true;
                    }
                    return reject("domain_symbol_fallback", word, element, source, ordinal);
                }
                const uint32_t remaining = elements - element;
                rank = rank * remaining + ordinal - __popc(used & (bit - 1));
                total *= remaining;
                used |= bit;
            }
            if (total != domain.total) return reject("domain_total", word, elements, elements, total);
            *out = rank;
            return true;
        }
        if (!valid(child, nullptr)) return reject("checked_pack4_action", 0, elements, elements, 0);
        bool ranked;
        if constexpr (Reorder) {
            const BitmapSuffixAccessor<BitmapPack4Action> access{*this, elements, suffix};
            ranked = suffix <= elements && bitmap_rank_component(domain, access, child, out);
        } else {
            ranked = bitmap_rank(domain, *this, child, out);
        }
#ifdef MGBFS_PACK4_FAULT_DIAGNOSTICS
        if (!ranked) return reject("checked_multiset_rank", parents[child / generators], elements, elements, 0);
#endif
        return ranked;
    }
};

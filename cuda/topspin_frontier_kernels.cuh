#pragma once

#include <cuda/atomic>

namespace mgbfs::topspin {

using Word = uint32_t;
constexpr Word block_size = 128;
constexpr Word word_bits = 32;
constexpr Word transport_capacity = 1u << 23;
constexpr Word max_devices = 128;

__host__ __device__ constexpr uint64_t factorial(int n) {
    return n < 2 ? 1 : n * factorial(n - 1);
}

enum class Layout { permutations, even, alternating, alternating_even, orientation, dihedral };

constexpr Word rotation_degree_limit = 13;
constexpr Word dihedral_degree_limit = 17;
constexpr Word rotation_off_ring_limit = 16;

struct RotationMoves {
    Word shifts = 0;
    Word reflections = 0;
    Word count = 0;
    uint8_t move[rotation_off_ring_limit][dihedral_degree_limit]{};
    uint8_t inverse[rotation_off_ring_limit][dihedral_degree_limit]{};
};

struct DihedralMultiset {
    // Four bits per non-anchor label, with at most fifteen labels remaining.
    uint64_t counts = 0;
    uint64_t suffix_count = 0;
};

template<Layout layout>
constexpr bool alternating_layout = layout == Layout::alternating || layout == Layout::alternating_even;

template<int N, Layout layout>
constexpr Word phase_count = layout == Layout::dihedral ? 2 * N : N;

template<int N, Layout layout>
constexpr uint64_t ring_count = layout == Layout::orientation ? 2 :
    alternating_layout<layout> ? factorial(N / 2 - 1) * factorial(N / 2) /
        (layout == Layout::alternating_even ? 4 : 1) :
    factorial(N - 1) / (layout == Layout::even || layout == Layout::dihedral ? 2 : 1);

template<int N, Layout layout>
using Ring = std::conditional_t<(ring_count<N, layout> > UINT32_MAX), uint64_t, Word>;

template<int N, Layout layout>
using Identity = std::conditional_t<(ring_count<N, layout> * phase_count<N, layout> > UINT32_MAX),
                                    uint64_t, Word>;

template<int N, Layout layout>
using Record = std::conditional_t<(((ring_count<N, layout> - 1) << N) > UINT32_MAX),
                                  uint64_t, Word>;

__host__ __device__ constexpr Word grid(Word items) {
    return items / block_size + (items % block_size != 0);
}

template<int Phases>
using PhaseMask = std::conditional_t<(Phases > word_bits), uint64_t, Word>;

template<int Phases>
constexpr auto all_phases = PhaseMask<Phases>(
    ~PhaseMask<Phases>{0} >> (sizeof(PhaseMask<Phases>) * 8 - Phases));

template<class Mask>
__device__ __forceinline__ Word phase_count_bits(Mask mask) {
    if constexpr (sizeof(Mask) > sizeof(Word)) return __popcll(mask);
    else return __popc(mask);
}

template<class Mask>
__device__ __forceinline__ Word first_phase(Mask mask) {
    if constexpr (sizeof(Mask) > sizeof(Word)) return __ffsll(mask) - 1;
    else return __ffs(mask) - 1;
}

__device__ __forceinline__ int take_token(Word& remaining, Word digit) {
    Word candidate = remaining;
    for (Word skip = digit; skip; --skip) candidate &= candidate - 1;
    const int token = __ffs(candidate) - 1;
    remaining ^= 1u << token;
    return token;
}

template<int N, Layout layout>
__device__ __forceinline__ void decode_alternating(Word ring, int (&tokens)[N]) {
    constexpr int half = N / 2;
    constexpr Word token_mask = (1u << half) - 1;
    constexpr Word rank_stride = layout == Layout::alternating_even ? 2 : 1;
    constexpr Word odd_count = factorial(half) / rank_stride;
    Word ranks[] = {(ring / odd_count) * rank_stride, (ring % odd_count) * rank_stride};
    Word remaining[] = {token_mask & ~1u, token_mask};
    Word scales[] = {Word(factorial(half - 2)), Word(factorial(half - 1))};
    Word signs[] = {0, 0};
    tokens[0] = 0;
    #pragma unroll
    for (int position = 1; position < N; ++position) {
        const int parity = position % 2;
        const int count = (N - position + 1) / 2;
        const Word digit = ranks[parity] / scales[parity];
        ranks[parity] %= scales[parity];
        if constexpr (rank_stride == 2) signs[parity] ^= digit & 1;
        if (count > 1) scales[parity] /= count - 1;
        tokens[position] = 2 * take_token(remaining[parity], digit) + parity;
    }
    if constexpr (rank_stride == 2) {
        // Adjacent even/odd lex ranks differ only by the last two tokens.
        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            if (signs[parity]) {
                const int previous = tokens[N - 4 + parity];
                tokens[N - 4 + parity] = tokens[N - 2 + parity];
                tokens[N - 2 + parity] = previous;
            }
        }
    }
}

template<int N, Layout layout>
__device__ __forceinline__ void decode_ring(Word ring, int (&tokens)[N]) {
    if constexpr (alternating_layout<layout>) {
        decode_alternating<N, layout>(ring, tokens);
    } else {
        Word lex = layout == Layout::even ? 2 * ring : ring;
        Word remaining = all_phases<N> & ~1u;
        Word scale = factorial(N - 2);
        Word parity = 0;
        tokens[0] = 0;
        #pragma unroll
        for (int position = 1; position < N; ++position) {
            const Word digit = lex / scale;
            lex %= scale;
            if (position < N - 1) scale /= N - position - 1;
            parity ^= digit & 1;
            tokens[position] = take_token(remaining, digit);
        }
        if constexpr (layout == Layout::even) {
            if (parity) {
                const int previous = tokens[N - 2];
                tokens[N - 2] = tokens[N - 1];
                tokens[N - 1] = previous;
            }
        }
    }
}

template<int N>
__device__ __forceinline__ Word flip_index(Word position, Word phase, Word next_phase, Word k) {
    Word index = (position + next_phase) % N;
    if (index < k) index = k - 1 - index;
    return (N + index - phase) % N;
}

template<int N, Layout layout>
__device__ __forceinline__ Identity<N, layout> flip(const int (&tokens)[N], Word ring, Word phase, Word k) {
    const Word next_phase = phase < k ? k - 1 - phase : phase;
    using Id = Identity<N, layout>;
    if constexpr (layout == Layout::orientation) {
        return Id(ring ^ 1) * N + next_phase;
    } else if constexpr (alternating_layout<layout>) {
        constexpr Word token_mask = (1u << (N / 2)) - 1;
        constexpr Word rank_stride = layout == Layout::alternating_even ? 2 : 1;
        constexpr Word odd_count = factorial(N / 2) / rank_stride;
        Word remaining[] = {token_mask & ~1u, token_mask};
        Word ranks[] = {0, 0};
        #pragma unroll
        for (int position = 1; position < N; ++position) {
            const int parity = position % 2;
            const int count = (N - position + 1) / 2;
            const Word bit = 1u << (tokens[flip_index<N>(position, phase, next_phase, k)] / 2);
            ranks[parity] = ranks[parity] * count + __popc(remaining[parity] & (bit - 1));
            remaining[parity] ^= bit;
        }
        const Word next_ring = (ranks[0] / rank_stride) * odd_count + ranks[1] / rank_stride;
        return Id(next_ring) * N + next_phase;
    } else {
        Word remaining = all_phases<N> & ~1u;
        Word lex = 0;
        #pragma unroll
        for (int position = 1; position < N; ++position) {
            const Word bit = 1u << tokens[flip_index<N>(position, phase, next_phase, k)];
            lex = lex * (N - position) + __popc(remaining & (bit - 1));
            remaining ^= bit;
        }
        if constexpr (layout == Layout::even) lex /= 2;
        return Id(lex) * N + next_phase;
    }
}

template<int N, class RingIndex>
__device__ __forceinline__ PhaseMask<N> read_phases(const Word* bitmap, RingIndex ring) {
    using Mask = PhaseMask<N>;
    const size_t first = size_t(ring) * N;
    const Word offset = first % word_bits;
    const Word* source = bitmap + first / word_bits;
    Mask mask = source[0] >> offset;
    if (offset + N > word_bits) mask |= Mask(source[1]) << (word_bits - offset);
    if constexpr (N > word_bits) {
        if (offset + N > 2 * word_bits) mask |= Mask(source[2]) << (2 * word_bits - offset);
    }
    return mask & all_phases<N>;
}

template<int N, class RingIndex>
__device__ __forceinline__ PhaseMask<N> claim_phases(Word* bitmap, RingIndex ring, PhaseMask<N> mask) {
    using Mask = PhaseMask<N>;
    const size_t first = size_t(ring) * N;
    const Word offset = first % word_bits;
    Word* target = bitmap + first / word_bits;
    const uint64_t bits = uint64_t(mask) << offset;
    const Word low = Word(bits);
    const Word high = Word(bits >> word_bits);
    const Word fresh_low = low ? low & ~atomicOr(target, low) : 0;
    const Word fresh_high = high ? high & ~atomicOr(target + 1, high) : 0;
    Mask fresh = Mask(((uint64_t(fresh_high) << word_bits) | fresh_low) >> offset);
    if constexpr (N > word_bits) {
        // A wide phase mask may cross two 32-bit bitmap word boundaries.
        if (offset + N > 2 * word_bits) {
            const Word upper = Word(mask >> (2 * word_bits - offset));
            if (upper) fresh |= Mask(upper & ~atomicOr(target + 2, upper)) << (2 * word_bits - offset);
        }
    }
    return fresh;
}

constexpr uint64_t field_lows = 0x5555555555555555ull;
using AtomicWord = cuda::atomic_ref<Word, cuda::thread_scope_device>;

__device__ __forceinline__ uint64_t spread_fields(Word mask) {
    uint64_t x = mask;
    x = (x | (x << 16)) & 0x0000ffff0000ffffull;
    x = (x | (x << 8)) & 0x00ff00ff00ff00ffull;
    x = (x | (x << 4)) & 0x0f0f0f0f0f0f0f0full;
    x = (x | (x << 2)) & 0x3333333333333333ull;
    return (x | (x << 1)) & field_lows;
}

__device__ __forceinline__ Word gather_fields(uint64_t x) {
    x = (x | (x >> 1)) & 0x3333333333333333ull;
    x = (x | (x >> 2)) & 0x0f0f0f0f0f0f0f0full;
    x = (x | (x >> 4)) & 0x00ff00ff00ff00ffull;
    x = (x | (x >> 8)) & 0x0000ffff0000ffffull;
    return Word(x | (x >> 16));
}

template<int N, bool Retire>
__device__ __forceinline__ Word read_color(Word* arena, Word local, Word current) {
    const size_t first = size_t(local) * N * 2;
    const Word shift = first % word_bits;
    auto* words = arena + first / word_bits;
    uint64_t bits = AtomicWord(words[0]).load(cuda::memory_order_relaxed) >> shift;
    if (shift + N * 2 > 32)
        bits |= uint64_t(AtomicWord(words[1]).load(cuda::memory_order_relaxed)) << (32 - shift);
    if (shift + N * 2 > 64)
        bits |= uint64_t(AtomicWord(words[2]).load(cuda::memory_order_relaxed)) << (64 - shift);
    const uint64_t low = bits & field_lows;
    const uint64_t high = (bits >> 1) & field_lows;
    const Word active = gather_fields(current == 1 ? low & ~high : high & ~low) & all_phases<N>;
    if constexpr (Retire) {
        // Only this ring's observed current fields can change to closed. OR
        // preserves next-color claims anywhere else in the shared word.
        const uint64_t closed = 3 * spread_fields(active);
        const Word bottom = Word(closed << shift);
        if (bottom) AtomicWord(words[0]).fetch_or(bottom, cuda::memory_order_relaxed);
        if (shift + N * 2 > 32) {
            const Word middle = Word(closed >> (32 - shift));
            if (middle) AtomicWord(words[1]).fetch_or(middle, cuda::memory_order_relaxed);
        }
        if (shift + N * 2 > 64) {
            const Word top = Word(closed >> (64 - shift));
            if (top) AtomicWord(words[2]).fetch_or(top, cuda::memory_order_relaxed);
        }
    }
    return active;
}

__device__ __forceinline__ Word claim_color_word(Word& target, Word fields, Word next) {
    if (!fields) return 0;
    const AtomicWord word(target);
    Word observed = word.load(cuda::memory_order_relaxed);
    while (true) {
        const Word unseen = fields & ~(observed | (observed >> 1));
        if (!unseen) return 0;
        if (word.compare_exchange_weak(observed, observed | (unseen * next), cuda::memory_order_relaxed))
            return __popc(unseen);
    }
}

template<int N>
__device__ __forceinline__ Word claim_color(Word* arena, Word local, Word mask, Word next) {
    const size_t first = size_t(local) * N * 2;
    const Word shift = first % word_bits;
    auto* words = arena + first / word_bits;
    const uint64_t fields = spread_fields(mask);
    Word accepted = claim_color_word(words[0], Word(fields << shift), next);
    if (shift + N * 2 > 32)
        accepted += claim_color_word(words[1], Word(fields >> (32 - shift)), next);
    if (shift + N * 2 > 64)
        accepted += claim_color_word(words[2], Word(fields >> (64 - shift)), next);
    return accepted;
}

struct Counters {
    unsigned long long states, sealed_states, visited_population;
    Word records, outgoing, overflow;
};

struct RouteDirectory {
    Word counts[max_devices];
    Word offsets[max_devices];
    Word cursors[max_devices];
};

struct OwnerIntervals {
    uint64_t ends[max_devices]{};
};

template<class Id>
__device__ __forceinline__ Word route_owner(Id id, Word phases, uint64_t rings, Word world,
                                          const OwnerIntervals& intervals) {
    const uint64_t ring = id / phases;
    if (intervals.ends[world - 1]) {
        Word begin = 0, end = world;
        while (begin < end) {
            const Word middle = begin + (end - begin) / 2;
            if (ring < intervals.ends[middle]) end = middle;
            else begin = middle + 1;
        }
        return begin;
    }
    // Invert the floor-partition boundaries, including empty owner intervals.
    return ring < rings ? Word(((ring + 1) * world - 1) / rings) : world;
}

template<class Id>
__global__ void count_routes(const Id* outgoing, Word capacity, Counters* counters,
                             RouteDirectory* directory, Word phases, uint64_t rings, Word world,
                             OwnerIntervals intervals) {
    __shared__ Word counts[max_devices];
    counts[threadIdx.x] = 0;
    __syncthreads();
    const Word count = min(counters->outgoing, capacity);
    for (Word index = blockIdx.x * block_size + threadIdx.x; index < count;
         index += gridDim.x * block_size) {
        const auto target = route_owner(outgoing[index], phases, rings, world, intervals);
        if (target < world) atomicAdd(counts + target, 1);
        else atomicOr(&counters->overflow, 2);
    }
    __syncthreads();
    if (threadIdx.x < world && counts[threadIdx.x])
        atomicAdd(directory->counts + threadIdx.x, counts[threadIdx.x]);
}

static __global__ void index_routes(RouteDirectory* directory, Word world) {
    Word offset = 0;
    for (Word target = 0; target < world; ++target) {
        directory->offsets[target] = directory->cursors[target] = offset;
        offset += directory->counts[target];
    }
}

template<class Id>
__global__ void scatter_routes(const Id* outgoing, Id* packed, Word capacity, Counters* counters,
                               RouteDirectory* directory, Word phases, uint64_t rings, Word world,
                               OwnerIntervals intervals) {
    const Word count = min(counters->outgoing, capacity);
    const Word lane = threadIdx.x % word_bits;
    for (Word base = blockIdx.x * block_size; base < count; base += gridDim.x * block_size) {
        const Word index = base + threadIdx.x;
        const auto target = index < count ? route_owner(outgoing[index], phases, rings, world, intervals) : world;
        const Word active = __ballot_sync(0xffffffffu, target < world);
        if (target < world) {
#if __CUDA_ARCH__ >= 700
            const Word peers = __match_any_sync(active, target);
            const int leader = __ffs(peers) - 1;
            Word slot = lane == Word(leader)
                ? atomicAdd(directory->cursors + target, __popc(peers)) : 0;
            slot = __shfl_sync(peers, slot, leader) + __popc(peers & ((1u << lane) - 1u));
#else
            const Word slot = atomicAdd(directory->cursors + target, 1);
#endif
            if (slot < directory->offsets[target] + directory->counts[target])
                packed[slot] = outgoing[index];
            else
                atomicOr(&counters->overflow, 2);
        }
    }
}

template<int N, Layout layout>
struct Owner {
    Ring<N, layout> begin, end;
    Word capacity, outgoing_capacity;
    Word* visited;
    Word* next_bits;
    Word* fresh_masks;
    Record<N, layout>* next_records;
    Counters* counts;
    Identity<N, layout>* outgoing;
    Word current_color;
};

__device__ __forceinline__ Word warp_reserve(Word* count) {
    const Word lanes = __activemask();
    const int leader = __ffs(lanes) - 1;
    const Word lane = threadIdx.x % word_bits;
    Word offset = 0;
    if (lane == Word(leader)) offset = atomicAdd(count, __popc(lanes));
    return __shfl_sync(lanes, offset, leader) + __popc(lanes & ((1u << lane) - 1u));
}

template<int N, bool Sparse, Layout layout, bool TwoBit>
__device__ __forceinline__ Word admit(Owner<N, layout> owner, Ring<N, layout> ring,
                                     PhaseMask<phase_count<N, layout>> mask) {
    const auto local = ring - owner.begin;
    if constexpr (TwoBit) {
        static_assert(!Sparse);
        return claim_color<N>(owner.visited, local, mask, 3 - owner.current_color);
    } else if constexpr (Sparse) {
        const Word accepted = claim_phases<N>(owner.visited, local, mask);
        if (!accepted) return 0;
        if (atomicOr(owner.fresh_masks + local, accepted) == 0) {
            const Word offset = warp_reserve(&owner.counts->records);
            if (offset < owner.capacity) owner.next_records[offset] = local;
            else atomicOr(&owner.counts->overflow, 1);
        }
        return __popc(accepted);
    } else {
        constexpr Word phases = phase_count<N, layout>;
        // Dense visited is immutable while a layer is open. The next frontier
        // owns first-visit arbitration until the rank seals the layer.
        const auto pending = mask & ~read_phases<phases>(owner.visited, local);
        return phase_count_bits(claim_phases<phases>(owner.next_bits, local, pending));
    }
}

template<class Count>
__device__ __forceinline__ void add_layer_count(Count count, unsigned long long* total) {
    __shared__ Count warp_sums[block_size / word_bits];
    for (int stride = word_bits / 2; stride; stride /= 2)
        count += __shfl_down_sync(0xffffffffu, count, stride);
    if (threadIdx.x % word_bits == 0) warp_sums[threadIdx.x / word_bits] = count;
    __syncthreads();
    if (threadIdx.x == 0) {
        Count block_sum = 0;
        for (Count sum : warp_sums) block_sum += sum;
        if (block_sum) atomicAdd(total, block_sum);
    }
}

__global__ void count_active_tiles(const Word* bitmap, uint64_t states, Word tile_states,
                                   Word* counts) {
    // Each CTA owns the exact phase interval of one original transport tile.
    // Adjacent intervals can share a word but never count the same bit.
    const uint64_t first_bit = uint64_t(blockIdx.x) * tile_states;
    const uint64_t end_bit = first_bit + tile_states < states ? first_bit + tile_states : states;
    const uint64_t first_word = first_bit / word_bits;
    const uint64_t end_word = end_bit / word_bits + (end_bit % word_bits != 0);
    const Word first_phase = first_bit % word_bits;
    const Word end_phase = end_bit % word_bits;
    Word count = 0;
    for (uint64_t index = first_word + threadIdx.x; index < end_word; index += block_size) {
        Word bits = bitmap[index];
        if (index == first_word) bits &= UINT32_MAX << first_phase;
        if (end_phase && index + 1 == end_word) bits &= (1u << end_phase) - 1;
        count += __popc(bits);
    }

    __shared__ Word warp_sums[block_size / word_bits];
    for (int stride = word_bits / 2; stride; stride /= 2)
        count += __shfl_down_sync(0xffffffffu, count, stride);
    if (threadIdx.x % word_bits == 0) warp_sums[threadIdx.x / word_bits] = count;
    __syncthreads();
    if (threadIdx.x == 0) {
        Word total = 0;
        for (Word sum : warp_sums) total += sum;
        counts[blockIdx.x] = total;
    }
}

template<int N, Layout layout>
__global__ void expand_rotations(Owner<N, layout> owner, const Word* current_bits,
                                Word offset, Word count, RotationMoves moves) {
    const Word work = blockIdx.x * block_size + threadIdx.x;
    Word discovered = 0;
    if (work < count) {
        Word phases = read_phases<N>(current_bits, work + offset);
        if (phases) {
            const Word ring = owner.begin + work + offset;
            Word rotated = 0;
            for (Word shifts = moves.shifts; shifts; shifts &= shifts - 1) {
                const int shift = __ffs(shifts) - 1;
                rotated |= (phases >> shift) | ((phases << (N - shift)) & all_phases<N>);
            }
            discovered = admit<N, false, layout, false>(owner, ring, rotated);
            if constexpr (layout != Layout::orientation) {
                int tokens[N];
                decode_ring<N, layout>(ring, tokens);
                while (phases) {
                    const Word phase = __ffs(phases) - 1;
                    for (Word move = 0; move < moves.count; ++move) {
                        const Word next_phase = moves.inverse[move][phase];
                        Word remaining = all_phases<N> & ~1u;
                        Word target = 0;
                        #pragma unroll
                        for (int position = 1; position < N; ++position) {
                            const Word index = moves.move[move][(position + next_phase) % N];
                            const Word bit = 1u << tokens[(N + index - phase) % N];
                            target = target * (N - position) + __popc(remaining & (bit - 1));
                            remaining ^= bit;
                        }
                        if constexpr (layout == Layout::even) target /= 2;
                        if (target >= owner.begin && target < owner.end) {
                            discovered += admit<N, false, layout, false>(owner, target, 1u << next_phase);
                        } else {
                            const Word slot = warp_reserve(&owner.counts->outgoing);
                            if (slot < owner.outgoing_capacity)
                                owner.outgoing[slot] = Identity<N, layout>(target) * N + next_phase;
                            else atomicOr(&owner.counts->overflow, 2);
                        }
                    }
                    phases &= phases - 1;
                }
            }
        }
    }
    add_layer_count(discovered, &owner.counts->states);
}

// Decode the oriented representative beginning with 0 and having the smaller
// of its two adjacent labels first. Order the endpoint pair by (first asc,
// last desc) so the sorted root is rank zero, then rank the middle factorially.
template<int N>
struct DihedralTokens {
    using Storage = std::conditional_t<(N <= 16), uint64_t, uint8_t[N]>;
    Storage values{};

    __device__ __forceinline__ void set(int position, Word token) {
        if constexpr (N <= 16) values |= uint64_t(token) << (4 * position);
        else values[position] = uint8_t(token);
    }

    __device__ __forceinline__ Word get(Word position) const {
        if constexpr (N <= 16) return (values >> (4 * position)) & 15;
        else return values[position];
    }
};

template<int N>
__device__ __forceinline__ DihedralTokens<N> decode_dihedral_ring(Ring<N, Layout::dihedral> ring) {
    using Index = Ring<N, Layout::dihedral>;
    constexpr Index middle_count = factorial(N - 3);
    Word pair = Word(ring / middle_count);
    Word width = N - 2;
    Word first = 1;
    while (pair >= width) {
        pair -= width--;
        ++first;
    }
    const Word last = N - 1 - pair;
    Word remaining = all_phases<N> & ~(1u | (1u << first) | (1u << last));
    DihedralTokens<N> packed;
    packed.set(1, first);
    packed.set(N - 1, last);
    Index lex = ring % middle_count;
    Index scale = factorial(N - 4);
    #pragma unroll
    for (int i = 2; i < N - 1; ++i) {
        const Word digit = Word(lex / scale);
        lex %= scale;
        if (i < N - 2) scale /= N - i - 2;
        packed.set(i, take_token(remaining, digit));
    }
    return packed;
}

template<int N>
__device__ __forceinline__ Word dihedral_token(const DihedralTokens<N>& packed, Word position,
                                              Word anchor, bool reversed) {
    const Word slot = reversed ? (N + anchor - position) % N : (N + position - anchor) % N;
    return packed.get(slot);
}

template<int N>
__device__ __forceinline__ Identity<N, Layout::dihedral> dihedral_destination(
    const DihedralTokens<N>& packed, Word phase, const uint8_t* move, const uint8_t* inverse) {
    using Id = Identity<N, Layout::dihedral>;
    using Index = Ring<N, Layout::dihedral>;
    constexpr Index middle_count = factorial(N - 3);
    const Word anchor = phase % N;
    const bool reversed = phase >= N;
    const Word next = inverse[anchor];
    const Word after = dihedral_token<N>(packed, move[(next + 1) % N], anchor, reversed);
    const Word before = dihedral_token<N>(packed, move[(next + N - 1) % N], anchor, reversed);
    const bool next_reversed = after > before;
    const Word first = next_reversed ? before : after;
    const Word last = next_reversed ? after : before;
    const Word pair = (first - 1) * (2 * N - 2 - first) / 2 + (N - 1 - last);
    Word remaining = all_phases<N> & ~(1u | (1u << first) | (1u << last));
    Index lex = 0;
    #pragma unroll
    for (int i = 2; i < N - 1; ++i) {
        const Word position = (next + (next_reversed ? N - i : i)) % N;
        const Word bit = 1u << dihedral_token<N>(packed, move[position], anchor, reversed);
        lex = lex * (N - i - 1) + __popc(remaining & (bit - 1));
        remaining ^= bit;
    }
    return Id(Index(pair) * middle_count + lex) * (2 * N) + next + (next_reversed ? N : 0);
}

__host__ __device__ __forceinline__ Word dihedral_label_shift(Word token) {
    return 4 * (token - 2);
}

__host__ __device__ __forceinline__ Word dihedral_label_count(uint64_t counts, Word token) {
    return (counts >> dihedral_label_shift(token)) & 15;
}

__host__ __device__ __forceinline__ void dihedral_rank_digit(Word token, Word remaining,
                                                            uint64_t& counts, uint64_t& completions,
                                                            uint64_t& rank) {
    const Word shift = dihedral_label_shift(token);
    // Prefix sums of the lower nibbles cannot carry: their total is <= 15.
    const auto lower_counts = counts & ((uint64_t{1} << shift) - 1);
    const auto lower_total = (lower_counts * 0x1111111111111111ull) >> 60;
    rank += completions * lower_total / remaining;
    completions = completions * dihedral_label_count(counts, token) / remaining;
    counts -= uint64_t{1} << shift;
}

template<int N>
__device__ __forceinline__ DihedralTokens<N> decode_dihedral_multiset_ring(
    Ring<N, Layout::dihedral> ring, DihedralMultiset multiset, Word distance) {
    uint64_t rank = ring % multiset.suffix_count;
    uint64_t completions = multiset.suffix_count;
    uint64_t counts = multiset.counts;
    Word remaining = N - 2;
    DihedralTokens<N> packed;
    packed.set(distance, 1);
    for (Word position = 1; position < N; ++position) {
        if (position == distance) continue;
        // A label with c copies owns c consecutive slots of equal weight
        // in the lexicographic partition, even if a single slot is fractional.
        const auto slot = rank * remaining / completions;
        Word before = 0, token = 2;
        Word count = dihedral_label_count(counts, token);
        while (slot >= before + count) {
            before += count;
            count = dihedral_label_count(counts, ++token);
        }
        rank -= completions * before / remaining;
        completions = completions * count / remaining;
        --remaining;
        counts -= uint64_t{1} << dihedral_label_shift(token);
        packed.set(position, token);
    }
    return packed;
}

template<int N>
__device__ __forceinline__ Identity<N, Layout::dihedral> dihedral_multiset_destination(
    const DihedralTokens<N>& packed, Word phase, Word distance, const uint8_t* move,
    const uint8_t* inverse, DihedralMultiset multiset) {
    using Id = Identity<N, Layout::dihedral>;
    const Word anchor = phase % N;
    const bool reversed = phase >= N;
    const Word second = (anchor + (reversed ? N - distance : distance)) % N;
    const Word next = inverse[anchor];
    const Word separation = (N + inverse[second] - next) % N;
    const bool next_reversed = separation > N / 2;
    const Word next_distance = next_reversed ? N - separation : separation;
    auto counts = multiset.counts;
    auto completions = multiset.suffix_count;
    uint64_t rank = 0;
    Word remaining = N - 2;
    for (Word position = 1; position < N; ++position) {
        if (position == next_distance) continue;
        const Word coordinate = (next + (next_reversed ? N - position : position)) % N;
        const Word token = dihedral_token<N>(packed, move[coordinate], anchor, reversed);
        dihedral_rank_digit(token, remaining--, counts, completions, rank);
    }
    return Id(((next_distance - 1) * multiset.suffix_count + rank) * (2 * N)
              + next + (next_reversed ? N : 0));
}

template<int N>
__device__ __forceinline__ Word rotate_mask_left(Word mask, Word shift) {
    return ((mask << shift) | (mask >> (N - shift))) & all_phases<N>;
}

template<int N, bool Multiset = false>
__global__ void expand_dihedral(Owner<N, Layout::dihedral> owner, const Word* current_bits,
                                Ring<N, Layout::dihedral> offset, Word count, RotationMoves moves,
                                DihedralMultiset multiset) {
    constexpr auto layout = Layout::dihedral;
    using Mask = PhaseMask<2 * N>;
    const Word thread = blockIdx.x * block_size + threadIdx.x;
    Word discovered = 0;
    if (thread < count) {
        const auto local = offset + thread;
        Mask phases = read_phases<2 * N>(current_bits, local);
        if (phases) {
            const auto ring = owner.begin + local;
            const Word forward = Word(phases) & all_phases<N>;
            const Word backward = Word(phases >> N);
            Mask within = 0;
            for (Word shifts = moves.shifts; shifts; shifts &= shifts - 1) {
                const Word shift = N - (__ffs(shifts) - 1);
                within |= rotate_mask_left<N>(forward, shift) | (Mask(rotate_mask_left<N>(backward, shift)) << N);
            }
            const Word reflected_forward = __brev(forward) >> (word_bits - N);
            const Word reflected_backward = __brev(backward) >> (word_bits - N);
            for (Word axes = moves.reflections; axes; axes &= axes - 1) {
                const Word shift = __ffs(axes) % N;
                within |= rotate_mask_left<N>(reflected_backward, shift)
                          | (Mask(rotate_mask_left<N>(reflected_forward, shift)) << N);
            }
            discovered = admit<N, false, layout, false>(owner, ring, within);
            if (moves.count) {
                const Word distance = Multiset ? Word(ring / multiset.suffix_count) + 1 : 0;
                const auto packed = Multiset ? decode_dihedral_multiset_ring<N>(ring, multiset, distance)
                                             : decode_dihedral_ring<N>(ring);
                while (phases) {
                    const Word phase = first_phase(phases);
                    for (Word move = 0; move < moves.count; ++move) {
                        const auto id = Multiset
                            ? dihedral_multiset_destination<N>(packed, phase, distance, moves.move[move],
                                                                moves.inverse[move], multiset)
                            : dihedral_destination<N>(packed, phase, moves.move[move], moves.inverse[move]);
                        const auto target = id / (2 * N);
                        if (target >= owner.begin && target < owner.end) {
                            discovered += admit<N, false, layout, false>(
                                owner, Ring<N, layout>(target), Mask{1} << (id % (2 * N)));
                        } else {
                            const Word slot = warp_reserve(&owner.counts->outgoing);
                            if (slot < owner.outgoing_capacity) owner.outgoing[slot] = id;
                            else atomicOr(&owner.counts->overflow, 2);
                        }
                    }
                    phases &= phases - 1;
                }
            }
        }
    }
    add_layer_count(discovered, &owner.counts->states);
}

template<int N, bool Sparse, Layout layout, bool TwoBit = false>
__global__ void expand(Owner<N, layout> owner, const Word* current_bits,
                       const Record<N, layout>* current_records, Word offset, Word count, Word k) {
    const Word work = blockIdx.x * block_size + threadIdx.x;
    Word discovered = 0;
    if (work < count) {
        Word local = work + offset;
        Word mask;
        if constexpr (Sparse) {
            const Record<N, layout> record = current_records[local];
            local = record >> N;
            mask = Word(record) & all_phases<N>;
        } else if constexpr (TwoBit) {
            mask = read_color<N, true>(owner.visited, local, owner.current_color);
        } else {
            mask = read_phases<N>(current_bits, local);
        }
        if (mask) {
            const Word ring = owner.begin + local;
            const Word left = (mask >> 1) | ((mask & 1u) << (N - 1));
            const Word right = ((mask << 1) & all_phases<N>) | (mask >> (N - 1));
            discovered = admit<N, Sparse, layout, TwoBit>(owner, ring, left | right);
            int tokens[N];
            if constexpr (layout != Layout::orientation) decode_ring<N, layout>(ring, tokens);
            while (mask && k != 1 && N > 2) {
                const Word phase = __ffs(mask) - 1;
                const auto id = flip<N, layout>(tokens, ring, phase, k);
                const Word target = id / N;
                if (target >= owner.begin && target < owner.end) {
                    discovered += admit<N, Sparse, layout, TwoBit>(owner, target, 1u << (id % N));
                } else {
                    const Word send_index = warp_reserve(&owner.counts->outgoing);
                    if (send_index < owner.outgoing_capacity) owner.outgoing[send_index] = id;
                    else atomicOr(&owner.counts->overflow, 2);
                }
                mask &= mask - 1;
            }
        }
    }
    add_layer_count(discovered, &owner.counts->states);
}

template<int N, bool Sparse, Layout layout, bool TwoBit = false>
__global__ void receive(Owner<N, layout> owner, const Identity<N, layout>* incoming, Word count) {
    constexpr Word phases = phase_count<N, layout>;
    const Word index = blockIdx.x * block_size + threadIdx.x;
    Word discovered = 0;
    if (index < count) {
        const auto id = incoming[index];
        const auto target = id / phases;
        if (target >= owner.begin && target < owner.end)
            discovered = admit<N, Sparse, layout, TwoBit>(
                owner, Ring<N, layout>(target), PhaseMask<phases>{1} << (id % phases));
        else
            atomicOr(&owner.counts->overflow, 2);
    }
    add_layer_count(discovered, &owner.counts->states);
}

template<int N, Layout layout>
__global__ void seal_records(Record<N, layout>* queue, Word* masks, Word rings, Word capacity,
                             Counters* counts) {
    const Word count = counts->records;
    if (count > capacity) return;
    Word states = 0;
    const Word stride = block_size * gridDim.x;
    for (Word index = blockIdx.x * block_size + threadIdx.x; index < count; index += stride) {
        const Record<N, layout> raw_ring = queue[index];
        if (raw_ring >= rings) {
            atomicOr(&counts->overflow, 4u);
            continue;
        }
        const Word ring = Word(raw_ring);
        const Word mask = atomicExch(masks + ring, 0u);
        if (!mask || (mask & ~all_phases<N>)) {
            atomicOr(&counts->overflow, 4u);
            continue;
        }
        queue[index] = (Record<N, layout>(ring) << N) | mask;
        states += __popc(mask);
    }
    add_layer_count(states, &counts->sealed_states);
}

template<class Count>
__global__ void seal_bitmap(const Word* bitmap, Word* visited, size_t words, Word tail_bits, Counters* counts) {
    const size_t first = size_t(blockIdx.x) * block_size + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * block_size;
    if (first == 0 && tail_bits && (bitmap[words - 1] >> tail_bits))
        atomicOr(&counts->overflow, 4u);
    Count states = 0;
    for (size_t index = first; index < words; index += stride) {
        const Word fresh = bitmap[index];
        if (!fresh) continue;
        const Word old = visited[index];
        if (old & fresh) atomicOr(&counts->overflow, 4u);
        visited[index] = old | fresh;
        states += __popc(fresh);
    }
    add_layer_count(states, &counts->sealed_states);
}

static __global__ void audit_visited_population(const Word* visited, size_t words, Counters* counts) {
    const size_t first = size_t(blockIdx.x) * block_size + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * block_size;
    unsigned long long states = 0;
    for (size_t index = first; index < words; index += stride)
        states += __popc(visited[index]);
    add_layer_count(states, &counts->visited_population);
}

template<int N, bool Sparse, Layout layout, bool TwoBit = false>
__global__ void extract(Word* current_bits, const Record<N, layout>* current_records,
                        Ring<N, layout> begin, Ring<N, layout> work_count,
                        uint64_t* ids, Word capacity, Word* written,
                        Word current_color) {
    constexpr Word phases = phase_count<N, layout>;
    using Index = Ring<N, layout>;
    const uint64_t stride = uint64_t(gridDim.x) * block_size;
    for (uint64_t work = uint64_t(blockIdx.x) * block_size + threadIdx.x;
         work < work_count; work += stride) {
        Index local = Index(work);
        PhaseMask<phases> mask;
        if constexpr (Sparse) {
            const Record<N, layout> record = current_records[local];
            local = record >> N;
            mask = Word(record) & all_phases<N>;
        } else if constexpr (TwoBit) {
            mask = read_color<N, false>(current_bits, local, current_color);
        } else {
            mask = read_phases<phases>(current_bits, local);
        }
        if (!mask) continue;
        const Word count = phase_count_bits(mask);
        const uint64_t first_id = (uint64_t(begin) + local) * phases;
        Word offset = atomicAdd(written, count);
        if (offset > capacity || count > capacity - offset) continue;
        while (mask) {
            ids[offset++] = first_id + first_phase(mask);
            mask &= mask - 1;
        }
    }
}

} // namespace mgbfs::topspin

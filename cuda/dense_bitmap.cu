#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <climits>
#include <cstdint>
#include "bitmap_owner_page.cuh"
#include "dense_bitmap_active.cuh"
#include "permutation_bitmap.cuh"

namespace {

constexpr uint32_t words_per_tile = mgbfs_dense_words_per_tile;
constexpr uint32_t bits_per_tile = mgbfs_dense_bits_per_tile;
constexpr uint32_t block_size = 256;
constexpr uint32_t wide_group_tiles = mgbfs_dense_tiles_per_page;
constexpr uint32_t small_active_tiles = 128;
constexpr uint32_t wide_scan_chunk = 1u << 20;
constexpr uint32_t states_per_color_word = 32;
constexpr uint64_t color_low_bits = 0x5555555555555555ull;
constexpr uint32_t bitmap_binary_matrix_wide_flag = 0x10000000u;
constexpr uint32_t bitmap_binary_matrix_max_width = 256;
static_assert(block_size % words_per_tile == 0);
static_assert((wide_group_tiles - 1) * bits_per_tile <= UINT16_MAX);
static_assert(bits_per_tile == words_per_tile * 64);

uint64_t tiles_for(uint64_t bits) {
    return bits / bits_per_tile + (bits % bits_per_tile != 0);
}

uint32_t blocks_for(uint64_t items) {
    const uint64_t blocks = items / block_size + (items % block_size != 0);
    return static_cast<uint32_t>(blocks < 65535 ? blocks : 65535);
}

__host__ __device__ constexpr uint64_t groups_for(uint64_t tiles) {
    return tiles / wide_group_tiles + (tiles % wide_group_tiles != 0);
}

bool uses_wide_prefix(uint64_t tiles) { return tiles > INT_MAX; }

__device__ uint64_t bitmap_word(const uint64_t* bits, uint64_t index, uint64_t owner_len) {
    const uint64_t first = index * 64;
    if (first >= owner_len) return 0;
    const uint64_t remain = owner_len - first;
    const uint64_t word = bits[index];
    return remain >= 64 ? word : word & ((uint64_t{1} << remain) - 1);
}

__device__ uint64_t color_matches(uint64_t word, uint32_t bank, uint64_t remaining) {
    const uint64_t low = word & color_low_bits;
    const uint64_t high = (word >> 1) & color_low_bits;
    const uint64_t active = bank == 0 ? low & ~high : high & ~low;
    return remaining >= states_per_color_word ? active : active & ((uint64_t{1} << (2 * remaining)) - 1);
}

template<bool Colored>
constexpr uint32_t states_per_frontier_word = Colored ? states_per_color_word : 64;

template<bool Colored>
__device__ uint64_t frontier_word(const uint64_t* bits, uint64_t index,
                                 uint64_t owner_len, uint32_t bank) {
    if constexpr (Colored) {
        const uint64_t first = index * states_per_color_word;
        if (first >= owner_len) return 0;
        // The current color is stable, but the owner may claim a different
        // field of the same word while this stream enumerates the frontier.
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device> word(
            const_cast<uint64_t&>(bits[index]));
        return color_matches(word.load(cuda::memory_order_relaxed), bank, owner_len - first);
    } else {
        return bitmap_word(bits, index, owner_len);
    }
}

template<bool Colored = false>
__device__ uint32_t tile_population(const uint64_t* bits, uint64_t tile,
                                    uint64_t owner_len, uint32_t bank = 0) {
    constexpr uint32_t tile_words = bits_per_tile / states_per_frontier_word<Colored>;
    uint32_t count = 0;
    #pragma unroll
    for (uint32_t word = 0; word < tile_words; ++word)
        count += __popcll(frontier_word<Colored>(bits, tile * tile_words + word, owner_len, bank));
    return count;
}

template<bool Colored>
__global__ void count_tiles(const uint64_t* bits, uint64_t owner_len, const uint32_t* active_tiles,
                            uint64_t count_tiles, uint64_t* prefix, uint32_t bank) {
    for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < count_tiles;
         index += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t tile = active_tiles ? active_tiles[index] : index;
        prefix[index + 1] = tile_population<Colored>(bits, tile, owner_len, bank);
    }
}

__global__ void retire_color(uint64_t* state, uint64_t owner_len, uint64_t words, uint32_t bank) {
    for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < words;
         index += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t word = state[index];
        const uint64_t active = color_matches(word, bank, owner_len - index * states_per_color_word);
        // The layer boundary has drained every arena user; each thread owns one word.
        state[index] = word | (bank == 0 ? active << 1 : active);
    }
}

__global__ void prefix_single_active_tile(const uint64_t* bits, uint64_t owner_len,
                                           const uint32_t* active_tile, uint32_t* sorted_tile,
                                           uint64_t* prefix) {
    const uint32_t tile = *active_tile;
    *sorted_tile = tile;
    prefix[0] = 0;
    prefix[1] = tile_population(bits, tile, owner_len);
}

__global__ void prefix_small_active_tiles(const uint64_t* bits, uint64_t owner_len,
                                           const uint32_t* active_tiles, uint32_t* sorted_tiles,
                                           uint32_t count, uint64_t* prefix) {
    using Sort = cub::BlockRadixSort<uint32_t, small_active_tiles, 1>;
    using Scan = cub::BlockScan<uint32_t, small_active_tiles>;
    __shared__ union {
        Sort::TempStorage sort;
        Scan::TempStorage scan;
    } temporary;
    const uint32_t lane = threadIdx.x;
    uint32_t key[1] = {lane < count ? active_tiles[lane] : UINT32_MAX};
    Sort(temporary.sort).Sort(key);
    __syncthreads();
    uint32_t sum;
    const uint32_t population = lane < count ? tile_population(bits, key[0], owner_len) : 0;
    Scan(temporary.scan).InclusiveSum(population, sum);
    if (lane == 0) prefix[0] = 0;
    if (lane < count) {
        sorted_tiles[lane] = key[0];
        prefix[lane + 1] = sum;
    }
}

template<bool ActivePages, bool Colored>
__global__ void count_wide_groups(const uint64_t* bits, uint64_t owner_len, uint64_t tiles,
                                  uint64_t groups, uint64_t* prefix, uint32_t bank) {
    static_assert(!ActivePages || !Colored);
    using Scan = cub::BlockScan<uint32_t, wide_group_tiles>;
    __shared__ Scan::TempStorage temporary;
    // Store exact global group sums followed by a u16 exclusive offset for each tile.
    auto* offsets = reinterpret_cast<uint16_t*>(prefix + groups + 1);
    const uint64_t* pages = nullptr;
    if constexpr (ActivePages) {
        const auto* active = mgbfs_dense_active(bits);
        // A disabled or saturated summary may omit occupied pages. Build the
        // full grouped index in that case, with the same reader layout.
        if (active->page_count < active->page_capacity) pages = active->pages;
    }
    for (uint64_t group = blockIdx.x; group < groups; group += gridDim.x) {
        if constexpr (ActivePages) {
            if (pages && !(pages[group / 64] & (uint64_t{1} << (group % 64)))) {
                // Equal adjacent prefix entries make this group unselectable.
                // Its per-tile offsets need not be read or initialized.
                if (threadIdx.x == 0) prefix[group + 1] = 0;
                continue;
            }
        }
        const uint64_t tile = group * wide_group_tiles + threadIdx.x;
        const uint32_t count = tile < tiles ? tile_population<Colored>(bits, tile, owner_len, bank) : 0u;
        uint32_t offset, total;
        Scan(temporary).ExclusiveSum(count, offset, total);
        if (tile < tiles) offsets[tile] = static_cast<uint16_t>(offset);
        if (threadIdx.x == 0) prefix[group + 1] = total;
        __syncthreads();
    }
}

__global__ void offset_wide_group_prefix(uint64_t* previous, uint32_t count) {
    const uint64_t total = previous[0];
    for (uint32_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += blockDim.x * gridDim.x) {
        previous[index + 1] += total;
    }
}

template<bool ActivePages = false, bool Colored = false>
cudaError_t build_wide_prefix(const uint64_t* bits, uint64_t owner_len, uint64_t tiles,
                              uint64_t* prefix, void* scratch, size_t scratch_bytes,
                              cudaStream_t stream, uint32_t chunk_size = wide_scan_chunk,
                              uint32_t bank = 0) {
    const uint64_t groups = groups_for(tiles);
    const uint32_t blocks = static_cast<uint32_t>(groups < 65535 ? groups : 65535);
    count_wide_groups<ActivePages, Colored><<<blocks, wide_group_tiles, 0, stream>>>(
        bits, owner_len, tiles, groups, prefix, bank);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;

    for (uint64_t begin = 0; begin < groups; begin += chunk_size) {
        const uint64_t remaining = groups - begin;
        const uint32_t count = static_cast<uint32_t>(remaining < chunk_size ? remaining : chunk_size);
        size_t bytes = scratch_bytes;
        status = cub::DeviceScan::InclusiveSum(scratch, bytes, prefix + begin + 1,
                                               prefix + begin + 1, int(count), stream);
        if (status != cudaSuccess) return status;
        if (begin) {
            // Each already-corrected chunk supplies its full terminal count to the next.
            offset_wide_group_prefix<<<blocks_for(count), block_size, 0, stream>>>(prefix + begin, count);
            status = cudaGetLastError();
            if (status != cudaSuccess) return status;
        }
    }
    return cudaSuccess;
}

__global__ void initialize_active(uint64_t* bits, uint64_t* occupied, uint32_t* tiles,
                                  uint32_t capacity, uint64_t* pages, uint32_t page_capacity) {
    *mgbfs_dense_active(bits) = {0, 0, capacity, page_capacity, occupied, tiles, pages};
}

__global__ void mark_seed(uint64_t* bits, uint64_t local) {
    mgbfs_dense_mark(bits, mgbfs_dense_active_banks, local);
}

// Migration copies bitmap words into a newly initialized bank. Rebuild its
// bounded metadata without changing any state bits or copying device pointers.
__global__ void rebuild_active(uint64_t* bits, uint64_t owner_len, uint64_t words) {
    constexpr uint32_t warp_lanes = 32;
    constexpr uint32_t tile_mask = (1u << words_per_tile) - 1;
    static_assert(block_size % warp_lanes == 0 && warp_lanes % words_per_tile == 0);
    const uint32_t lane = threadIdx.x % warp_lanes;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    auto* active = mgbfs_dense_active(bits);
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> count(active->count);
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> page_count(active->page_count);
    for (uint64_t first = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x - lane;
         first < words; first += stride) {
        const bool full = lane == 0 && count.load(cuda::memory_order_relaxed) >= active->capacity &&
            (!active->pages || page_count.load(cuda::memory_order_relaxed) >= active->page_capacity);
        if (__shfl_sync(UINT32_MAX, int(full), 0)) return;
        const uint64_t word = first + lane;
        const uint32_t occupied = __ballot_sync(UINT32_MAX, bitmap_word(bits, word, owner_len) != 0);
        if (lane % words_per_tile == 0 && (occupied & (tile_mask << lane))) {
            mgbfs_dense_register_tile(active, word / words_per_tile);
        }
    }
}

__global__ void clear_active(uint64_t* bits, uint64_t words, uint64_t occupied_words,
                             uint64_t page_words) {
    const auto* active = mgbfs_dense_active(bits);
    const uint64_t thread = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (active->count < active->capacity) {
        // Eight neighboring lanes retire the eight consecutive words of a
        // tile. Each tile appears at most once before overflow.
        const uint64_t lane = thread % words_per_tile;
        for (uint64_t slot = thread / words_per_tile; slot < active->count;
             slot += stride / words_per_tile) {
            const uint32_t tile = active->tiles[slot];
            const uint64_t word = uint64_t(tile) * words_per_tile + lane;
            if (word < words) bits[word] = 0;
            if (lane == 0) {
                auto* occupied = reinterpret_cast<unsigned long long*>(active->occupied);
                atomicAnd(occupied + tile / 64, ~(1ull << (tile % 64)));
            }
        }
    } else {
        // Registration stops at the cap. The frontier remains authoritative,
        // so retire every word if the list may omit any tiles.
        for (uint64_t word = thread; word < words; word += stride) bits[word] = 0;
        for (uint64_t word = thread; word < occupied_words; word += stride)
            active->occupied[word] = 0;
    }
    if (active->pages) {
        for (uint64_t word = thread; word < page_words; word += stride) active->pages[word] = 0;
    }
}

__device__ __forceinline__ uint32_t select_bit(uint64_t word, uint32_t ordinal) {
    uint32_t bit = 0;
    #pragma unroll
    for (int width = 32; width > 0; width /= 2) {
        const uint32_t below = __popcll(word & ((uint64_t{1} << width) - 1));
        if (ordinal >= below) {
            ordinal -= below;
            word >>= width;
            bit += width;
        } else {
            word &= (uint64_t{1} << width) - 1;
        }
    }
    return bit;
}

template<typename Offset>
__device__ uint64_t find_prefix(const Offset* prefix, uint64_t count, uint64_t ordinal) {
    uint64_t low = 0, high = count;
    while (high - low > 1) {
        const uint64_t middle = low + (high - low) / 2;
        if (prefix[middle] <= ordinal) low = middle;
        else high = middle;
    }
    return low;
}

template<bool Colored>
__device__ uint64_t select_local(const uint64_t* bits, uint64_t owner_len,
                                 const uint64_t* prefix, const uint32_t* active_tiles,
                                 uint64_t tiles, uint64_t ordinal, bool wide, uint32_t bank) {
    uint64_t tile;
    if (wide) {
        const uint64_t groups = groups_for(tiles);
        if (ordinal >= prefix[groups]) return owner_len;
        const uint64_t group = find_prefix(prefix, groups, ordinal);
        const uint64_t first_tile = group * wide_group_tiles;
        const uint64_t remaining = tiles - first_tile;
        const uint64_t group_tiles = remaining < wide_group_tiles ? remaining : wide_group_tiles;
        const auto* offsets = reinterpret_cast<const uint16_t*>(prefix + groups + 1) + first_tile;
        ordinal -= prefix[group];
        const uint64_t within = find_prefix(offsets, group_tiles, ordinal);
        ordinal -= offsets[within];
        tile = first_tile + within;
    } else {
        if (ordinal >= prefix[tiles]) return owner_len;
        const uint64_t slot = find_prefix(prefix, tiles, ordinal);
        ordinal -= prefix[slot];
        tile = active_tiles ? active_tiles[slot] : slot;
    }
    constexpr uint32_t word_states = states_per_frontier_word<Colored>;
    constexpr uint32_t tile_words = bits_per_tile / word_states;
    const uint64_t word_start = tile * tile_words;
    #pragma unroll
    for (uint32_t within = 0; within < tile_words; ++within) {
        const uint64_t index = word_start + within;
        const uint64_t word = frontier_word<Colored>(bits, index, owner_len, bank);
        const uint32_t count = __popcll(word);
        if (ordinal < count)
            return index * word_states + select_bit(word, uint32_t(ordinal)) / (Colored ? 2 : 1);
        ordinal -= count;
    }
    return owner_len;
}

template<bool Colored>
__global__ void materialize_locals(const uint64_t* bits, uint64_t owner_len,
                                   const uint64_t* prefix, const uint32_t* active_tiles,
                                   uint64_t tiles, uint64_t start, uint32_t rows, bool wide,
                                   uint64_t* locals, uint32_t* error, uint32_t bank) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        const auto local = select_local<Colored>(bits, owner_len, prefix, active_tiles, tiles, start + row, wide, bank);
        if (local == owner_len) atomicOr(error, 8u);
        locals[row] = local;
    }
}

__device__ uint64_t restore_rank(uint64_t local, uint32_t world, uint32_t owner,
                                  uint32_t page, uint64_t boundary, uint64_t total) {
    if (page == mgbfs_bitmap_weighted_rank_interval)
        return boundary + local;
    if (page == mgbfs_bitmap_mixed_rank_interval)
        return mgbfs_interval_owner_begin(owner, world, total) + local;
    const uint64_t mapped = local * world + owner;
    if (!page || mapped >= boundary) return mapped;
    const uint64_t stripe = local / page;
    const uint32_t shift = uint32_t(mgbfs_bitmap_page_mix(stripe) % world);
    const uint32_t slot = (owner + world - shift) % world;
    return (stripe * world + slot) * page + local % page;
}

template<uint32_t StateBytes> struct Output {
    void* data;
    uint32_t rows, row;
    uint64_t packed = 0;

    __device__ void write(uint32_t column, int64_t symbol) {
        if constexpr (StateBytes == 0) packed |= uint64_t(symbol) << (4 * column);
        if constexpr (StateBytes == 1) static_cast<uint8_t*>(data)[uint64_t(column) * rows + row] = uint8_t(symbol);
        if constexpr (StateBytes == 8) static_cast<int64_t*>(data)[uint64_t(column) * rows + row] = symbol;
    }

    __device__ void finish() {
        if constexpr (StateBytes == 0) static_cast<uint64_t*>(data)[row] = packed;
    }
};

constexpr uint64_t factorial(uint32_t n) {
    return n < 2 ? 1 : n * factorial(n - 1);
}

template<uint32_t Position, uint32_t StateBytes>
__device__ __forceinline__ void unrank_13(uint64_t rank, uint32_t remaining,
                                         const int64_t* symbols, Output<StateBytes>& output) {
    constexpr uint64_t ways = factorial(12 - Position);
    const uint32_t symbol = select_bit(remaining, uint32_t(rank / ways));
    output.write(Position, symbols[symbol]);
    if constexpr (Position < 12) unrank_13<Position + 1>(rank % ways, remaining ^ (1u << symbol), symbols, output);
}

template<uint32_t StateBytes>
__device__ bool unrank_component(BitmapDeviceDomain domain, uint64_t rank,
                                  const uint32_t* positions, Output<StateBytes>& output,
                                  uint32_t suffix = 0) {
    if (rank >= domain.total || !domain.distinct || domain.distinct > domain.elements || domain.elements > 64)
        return false;
    uint64_t ways = domain.total;
    if (domain.distinct == domain.elements) {
        if (domain.elements > 20) return false;
        uint32_t remaining = (1u << domain.elements) - 1;
        for (uint32_t position = 0; position < domain.elements; ++position) {
            ways /= domain.elements - position;
            const uint32_t symbol = select_bit(remaining, uint32_t(rank / ways));
            rank %= ways;
            remaining ^= 1u << symbol;
            const uint32_t column = positions ? positions[position] :
                mgbfs_suffix_coordinate(position, domain.elements, suffix);
            output.write(column, domain.symbols[symbol]);
        }
        return true;
    }
    uint8_t counts[64];
    for (uint32_t symbol = 0; symbol < domain.distinct; ++symbol) counts[symbol] = uint8_t(domain.counts[symbol]);
    for (uint32_t position = 0; position < domain.elements; ++position) {
        uint32_t symbol = 0;
        for (; symbol < domain.distinct; ++symbol) {
            if (!counts[symbol]) continue;
            const uint64_t choices = bitmap_scale(ways, counts[symbol], domain.elements - position);
            if (rank < choices) {
                ways = choices;
                --counts[symbol];
                break;
            }
            rank -= choices;
        }
        if (symbol == domain.distinct) return false;
        const uint32_t column = positions ? positions[position] :
            mgbfs_suffix_coordinate(position, domain.elements, suffix);
        output.write(column, domain.symbols[symbol]);
    }
    return rank == 0;
}

template<uint32_t StateBytes>
__device__ __noinline__ bool unrank_affine(BitmapDeviceDomain domain, uint64_t rank, Output<StateBytes>& output) {
        uint32_t digits[64];
        if (!bitmap_affine_digits(domain, rank, digits)) return false;
        const uint32_t m=domain.counts[1],kind=domain.counts[3],k=domain.counts[4];
        if(kind<2||kind==4){
            for(uint32_t j=0;j<m;++j){
                uint32_t value=0;if(!bitmap_affine_coordinate(domain,digits,j,&value))return false;
                if(kind==1&&value>=k)return false;
                output.write(j,kind==1?domain.symbols[value]:int64_t(value));
            }
        }else if(kind==3){
            for(uint32_t j=0;j<domain.elements;++j){uint32_t value=0;if(!bitmap_matrix_structural_physical_value(domain,digits,j,&value))return false;output.write(j,int64_t(value));}
        }else{
            const uint32_t p=domain.counts[0];if(p>256)return false;
            for(uint32_t j=0;j<domain.elements;++j)output.write(j,domain.symbols[j]);
            const uint32_t* descriptors=domain.counts+domain.counts[5];uint64_t covered[4]={};
            for(uint32_t j=0;j<m;++j){const uint32_t* meta=descriptors+3*j;const uint32_t n=meta[0];
                if(!n||n>domain.elements||n%p||meta[1]<domain.counts[5]+3*m)return false;
                uint32_t phase=0;if(!bitmap_affine_coordinate(domain,digits,j,&phase))return false;
                for(uint32_t i=0;i<n;++i){const uint32_t position=domain.counts[meta[1]+i];
                    if(position>=domain.elements||(covered[position/64]&(uint64_t{1}<<(position%64))))return false;
                    covered[position/64]|=uint64_t{1}<<(position%64);
                    output.write(position,domain.symbols[meta[2]+(i+phase)%n]);
                }
            }
        }
        return true;
}

template<uint32_t StateBytes>
__device__ bool unrank(BitmapDeviceDomain domain, uint64_t rank, Output<StateBytes>& output) {
    if (rank >= domain.total) return false;
    if (bitmap_affine_domain(domain)) return unrank_affine(domain,rank,output);
    if (domain.distinct == bitmap_prime_phase_span_flag) {
        if (!bitmap_prime_phase_shape(domain)) return false;
        const uint32_t p = domain.counts[0], m = domain.counts[1];
        const uint32_t r = domain.counts[2], c = domain.counts[3];
        const uint32_t* basis = domain.counts + 5 + r;
        const uint32_t* indices = basis + r * m;
        const uint32_t* metadata = domain.counts + domain.counts[4];
        uint32_t phases[64] = {}, digits[64] = {};
        for (uint32_t i = 0; i < r; ++i) {
            const uint32_t digit = uint32_t(rank % p);
            rank /= p;
            for (uint32_t j = 0; j < m; ++j) {
                if (basis[i * m + j] >= p) return false;
                phases[j] = (phases[j] + digit * basis[i * m + j]) % p;
            }
        }
        for (uint32_t j = 0; j < m; ++j) {
            if (indices[j] >= c || (j && indices[j] <= indices[j - 1])) return false;
            digits[indices[j]] = phases[j];
        }
        uint32_t element_sum = 0;
        for (uint32_t i = 0; i < c; ++i) {
            const uint32_t* meta = metadata + uint64_t(i) * bitmap_component_words;
            const uint64_t radix = bitmap_span_word(meta + 5);
            if (!meta[0] || meta[0] > domain.elements - element_sum ||
                meta[2] < c * bitmap_component_words) return false;
            for (uint32_t j = 0; j < meta[0]; ++j)
                if (metadata[meta[2] + j] >= domain.elements) return false;
            if (meta[1] & bitmap_cyclic_component_flag) {
                if (meta[4] || !bitmap_cyclic_component_shape(meta[0], meta[1], radix) ||
                    (radix != p && radix != 1) || digits[i] >= radix) return false;
                for (uint32_t j = 0; j < meta[0]; ++j) {
                    const uint32_t shifted = (j + digits[i]) % meta[0];
                    output.write(metadata[meta[2] + j], domain.symbols[meta[3] + shifted]);
                }
            } else {
                if (radix != 1 || !meta[1] || meta[1] > meta[0] || meta[4] < c * bitmap_component_words)
                    return false;
                const BitmapDeviceDomain component{domain.symbols + meta[3], metadata + meta[4], meta[1], meta[0], radix};
                if (!unrank_component(component, 0, metadata + meta[2], output)) return false;
            }
            element_sum += meta[0];
        }
        return rank == 0 && element_sum == domain.elements;
    }
    if (domain.distinct == bitmap_binary_matrix_wide_flag) {
        if (!domain.counts || domain.elements <= 64 || domain.elements > bitmap_binary_matrix_max_width)
            return false;
        const uint32_t dimensions = domain.counts[0];
        if (dimensions >= 64 || domain.total != (1ull << dimensions)) return false;
        // After the rank dimension, each ambient row has ceil(width/64)
        // words stored as low/high u32 halves. The first row is the origin.
        const uint32_t words = (domain.elements + 63) / 64;
        const uint32_t* origin = domain.counts + 1;
        for (uint32_t word = 0; word < words; ++word) {
            uint64_t state = bitmap_span_word(origin + word * 2);
            for (uint64_t active = rank; active; active &= active - 1) {
                const uint32_t i = uint32_t(__ffsll(active) - 1);
                state ^= bitmap_span_word(origin + 2 * ((i + 1) * words + word));
            }
            const uint32_t start = word * 64;
            for (uint32_t i = 0; i < 64 && start + i < domain.elements; ++i)
                output.write(start + i, (state >> i) & 1);
        }
        return true;
    }
    if (domain.distinct == bitmap_binary_matrix_flag) {
        if (!domain.counts || !domain.elements || domain.elements > 64 || domain.counts[2] >= 64)
            return false;
        uint64_t state = bitmap_span_word(domain.counts);
        for (uint32_t i = 0; i < domain.counts[2]; ++i)
            if (rank & (1ull << i)) state ^= bitmap_span_word(domain.counts + 3 + i * 2);
        for (uint32_t i = 0; i < domain.elements; ++i)
            output.write(i, (state >> i) & 1);
        return true;
    }
    if (domain.distinct & bitmap_xor_span_flag) {
        if (!domain.counts || domain.counts[4] >= 64) return false;
        uint64_t expanded = bitmap_span_word(domain.counts);
        for (uint32_t i = 0; i < domain.counts[4]; ++i)
            if (rank & (1ull << i)) expanded ^= bitmap_span_word(domain.counts + 5 + i * 2);
        domain = bitmap_span_product(domain);
        rank = expanded;
        if (rank >= domain.total) return false;
    }
    if (domain.distinct == 13 && domain.elements == 13 && domain.total == factorial(13)) {
        unrank_13<0>(rank, (1u << 13) - 1, domain.symbols, output);
        return true;
    }
    if (!(domain.distinct & 0x80000000u)) return unrank_component(domain, rank, nullptr, output);
    const uint32_t components = domain.distinct & 0x7fffffffu;
    if (!domain.symbols || !domain.counts || !components || components > domain.elements || domain.elements > 64)
        return false;
    for (uint32_t index = components; index > 0; --index) {
        const uint32_t* meta = domain.counts + uint64_t(index - 1) * bitmap_component_words;
        const uint64_t radix = uint64_t(meta[5]) | (uint64_t(meta[6]) << 32);
        if (!radix) return false;
        const uint64_t digit = rank % radix;
        rank /= radix;
        if (meta[1] & bitmap_cyclic_component_flag) {
            if (meta[4] || !bitmap_cyclic_component_shape(meta[0], meta[1], radix)
                || meta[2] < components * bitmap_component_words) return false;
            uint64_t seen = 0;
            for (uint32_t position = 0; position < meta[0]; ++position) {
                const uint32_t column = domain.counts[meta[2] + position];
                if (column >= domain.elements || (seen & (uint64_t{1} << column))) return false;
                seen |= uint64_t{1} << column;
            }
            for (uint32_t position = 0; position < meta[0]; ++position) {
                const uint32_t shifted = position + uint32_t(digit);
                const uint32_t source = shifted < meta[0] ? shifted : shifted - meta[0];
                output.write(domain.counts[meta[2] + position],
                             domain.symbols[meta[3] + source]);
            }
            continue;
        }
        const BitmapDeviceDomain component{domain.symbols + meta[3], domain.counts + meta[4], meta[1], meta[0], radix};
        if (!unrank_component(component, digit, domain.counts + meta[2], output)) return false;
    }
    return rank == 0;
}

__device__ __forceinline__ uint32_t relative_order_digit(
    uint32_t elements, uint32_t places, uint64_t choices, uint32_t remaining,
    uint32_t owner, uint64_t& rank) {
    const uint32_t pair = 3u << (elements - 2);
    if ((remaining & pair) == pair) {
        const uint64_t half = choices / 2;
        const uint64_t smaller = (places - 2) * half;
        if (rank >= smaller) {
            rank -= smaller;
            return elements - 2 + owner;
        }
        const uint32_t symbol = select_bit(remaining, uint32_t(rank / half));
        rank %= half;
        return symbol;
    }
    const uint32_t symbol = select_bit(remaining, uint32_t(rank / choices));
    rank %= choices;
    return symbol;
}

template<uint32_t Position, uint32_t StateBytes>
__device__ __forceinline__ void unrank_relative_order_13(
    uint64_t rank, uint32_t remaining, uint32_t owner,
    const int64_t* symbols, Output<StateBytes>& output) {
    constexpr uint32_t places = 13 - Position;
    const uint32_t symbol = relative_order_digit(13, places, factorial(places - 1), remaining, owner, rank);
    output.write(Position, symbols[symbol]);
    if constexpr (Position < 12) {
        unrank_relative_order_13<Position + 1>(rank, remaining ^ (1u << symbol), owner, symbols, output);
    }
}

template<uint32_t StateBytes>
__device__ bool unrank_relative_order(BitmapDeviceDomain domain, uint64_t rank,
                                      uint32_t owner, Output<StateBytes>& output) {
    if (rank >= domain.total / 2) return false;
    uint32_t remaining = (1u << domain.elements) - 1;
    if (domain.elements == 13) {
        unrank_relative_order_13<0>(rank, remaining, owner, domain.symbols, output);
        return true;
    }
    for (uint32_t position = 0; position < domain.elements; ++position) {
        const uint32_t places = domain.elements - position;
        const uint32_t symbol = relative_order_digit(domain.elements, places,
            mgbfs_bitmap_factorials[places - 1], remaining, owner, rank);
        remaining ^= 1u << symbol;
        output.write(position, domain.symbols[symbol]);
    }
    return rank == 0;
}

template<uint32_t StateBytes, bool Colored>
__global__ void materialize(const uint64_t* bits, uint64_t owner_len, const uint64_t* prefix,
                            const uint32_t* active_tiles, uint64_t tiles,
                            uint64_t start, uint32_t rows, BitmapDeviceDomain domain, uint32_t world,
                            uint32_t owner, uint32_t page, uint64_t boundary,
                            bool wide, void* soa, uint32_t* error, uint32_t bank) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t ordinal = start + row;
        const uint64_t local = select_local<Colored>(bits, owner_len, prefix, active_tiles, tiles, ordinal, wide, bank);
        Output<StateBytes> output{soa, rows, uint32_t(row)};
        bool valid = false;
        if (local != owner_len) {
            if (mgbfs_bitmap_has_rank_interval(page)) {
                const uint64_t ordinal = mgbfs_interval_owner_begin(owner, world, domain.total) + local;
                valid = unrank_component(domain, ordinal, nullptr, output, page & mgbfs_bitmap_suffix_mask);
            } else if (page == mgbfs_bitmap_relative_order) {
                valid = unrank_relative_order(domain, local, owner, output);
            } else {
                valid = unrank(domain, restore_rank(local, world, owner, page, boundary, domain.total), output);
            }
        }
        if (!valid) {
            atomicOr(error, 8u);
            continue;
        }
        output.finish();
    }
}

}  // namespace

static int prefix_scratch(uint64_t owner_len, size_t* prefix_bytes, size_t* scratch_bytes, bool grouped) {
    const uint64_t tiles = tiles_for(owner_len);
    if (!prefix_bytes || !scratch_bytes) return int(cudaErrorInvalidValue);
    const bool wide = grouped || uses_wide_prefix(tiles);
    const uint64_t groups = wide ? groups_for(tiles) : tiles;
    if (groups + 1 > SIZE_MAX / sizeof(uint64_t)) return int(cudaErrorInvalidValue);
    *prefix_bytes = size_t(groups + 1) * sizeof(uint64_t);
    if (wide) {
        if (tiles > (SIZE_MAX - *prefix_bytes) / sizeof(uint16_t)) return int(cudaErrorInvalidValue);
        *prefix_bytes += size_t(tiles) * sizeof(uint16_t);
    }
    *scratch_bytes = 0;
    if (!tiles) return 0;
    const int scan_items = wide && groups > wide_scan_chunk ? int(wide_scan_chunk) : int(groups);
    return int(cub::DeviceScan::InclusiveSum(nullptr, *scratch_bytes, static_cast<const uint64_t*>(nullptr),
                                           static_cast<uint64_t*>(nullptr), scan_items));
}

extern "C" int mgbfs_dense_bitmap_prefix_scratch_v1(uint64_t owner_len, size_t* prefix_bytes,
                                                    size_t* scratch_bytes) {
    return prefix_scratch(owner_len, prefix_bytes, scratch_bytes, false);
}

extern "C" int mgbfs_dense_bitmap_grouped_prefix_scratch_v1(uint64_t owner_len, size_t* prefix_bytes,
                                                            size_t* scratch_bytes) {
    return prefix_scratch(owner_len, prefix_bytes, scratch_bytes, true);
}

template<bool Colored = false>
static int build_prefix(const uint64_t* bits, uint64_t owner_len, uint64_t* prefix,
                        void* scratch, size_t scratch_bytes, void* stream, bool grouped,
                        uint32_t bank = 0) {
    const uint64_t tiles = tiles_for(owner_len);
    if (Colored && (bank > 1 || (!grouped && uses_wide_prefix(tiles)))) return int(cudaErrorInvalidValue);
    if (!prefix || (tiles && (!bits || !scratch))) return int(cudaErrorInvalidValue);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    const cudaError_t initialized = cudaMemsetAsync(prefix, 0, sizeof(*prefix), cuda_stream);
    if (initialized != cudaSuccess || !tiles) return int(initialized);
    if (grouped || uses_wide_prefix(tiles))
        return int(build_wide_prefix<false, Colored>(bits, owner_len, tiles, prefix, scratch,
                                                   scratch_bytes, cuda_stream, wide_scan_chunk, bank));
    count_tiles<Colored><<<blocks_for(tiles), block_size, 0, cuda_stream>>>(
        bits, owner_len, nullptr, tiles, prefix, bank);
    const cudaError_t counted = cudaGetLastError();
    if (counted != cudaSuccess) return int(counted);
    return int(cub::DeviceScan::InclusiveSum(scratch, scratch_bytes, prefix + 1, prefix + 1, int(tiles), cuda_stream));
}

extern "C" int mgbfs_dense_bitmap_prefix_v1(const uint64_t* bits, uint64_t owner_len, uint64_t* prefix,
                                            void* scratch, size_t scratch_bytes, void* stream) {
    return build_prefix(bits, owner_len, prefix, scratch, scratch_bytes, stream, false);
}

extern "C" int mgbfs_dense_bitmap_grouped_prefix_v1(const uint64_t* bits, uint64_t owner_len,
                                                    uint64_t* prefix, void* scratch,
                                                    size_t scratch_bytes, void* stream) {
    return build_prefix(bits, owner_len, prefix, scratch, scratch_bytes, stream, true);
}

extern "C" int mgbfs_dense_color_prefix_v1(const uint64_t* state, uint64_t owner_len, uint32_t bank,
                                           uint64_t* prefix, void* scratch, size_t scratch_bytes,
                                           void* stream) {
    return build_prefix<true>(state, owner_len, prefix, scratch, scratch_bytes, stream, false, bank);
}

extern "C" int mgbfs_dense_color_grouped_prefix_v1(const uint64_t* state, uint64_t owner_len, uint32_t bank,
                                                   uint64_t* prefix, void* scratch, size_t scratch_bytes,
                                                   void* stream) {
    return build_prefix<true>(state, owner_len, prefix, scratch, scratch_bytes, stream, true, bank);
}

extern "C" int mgbfs_dense_color_retire_v1(uint64_t* state, uint64_t owner_len, uint32_t bank,
                                           void* stream) {
    if (bank > 1 || (owner_len && !state))
        return int(cudaErrorInvalidValue);
    if (!owner_len) return 0;
    const uint64_t words = owner_len / states_per_color_word + (owner_len % states_per_color_word != 0);
    retire_color<<<blocks_for(words), block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        state, owner_len, words, bank);
    return int(cudaGetLastError());
}

// The materializer in this translation unit decodes exact rank-interval tags.
extern "C" int mgbfs_dense_bitmap_rank_interval_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_multiset_rank_interval_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_wide_index_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_weighted_rank_abi_v1() { return 1; }
extern "C" int mgbfs_dense_color_mixed_interval_abi_v1() { return 1; }

template<bool Colored = false>
static int launch_materialize(const uint64_t* bits, uint64_t owner_len, const uint64_t* prefix,
                              const uint32_t* active_tiles, uint64_t tiles, uint64_t start,
                              uint32_t rows, BitmapDeviceDomain domain, uint32_t world, uint32_t owner,
                              uint32_t page, uint64_t boundary, uint32_t state_bytes,
                              void* soa, uint32_t* error, void* stream, bool grouped = false,
                              uint32_t bank = 0) {
    if (Colored && (bank > 1 || active_tiles || (!grouped && uses_wide_prefix(tiles))))
        return int(cudaErrorInvalidValue);
    if (!rows) return 0;
    const uint32_t width_limit = domain.distinct == bitmap_binary_matrix_wide_flag || bitmap_affine_domain(domain)
        ? bitmap_binary_matrix_max_width : 64;
    if ((domain.distinct == bitmap_binary_matrix_wide_flag || bitmap_affine_domain(domain)) && (state_bytes != 8 || page))
        return int(cudaErrorInvalidValue);
    if (!bits || !prefix || !soa || !error || !world || world > 128 || owner >= world || !domain.total
        || !domain.symbols || !domain.counts || !domain.elements || domain.elements > width_limit
        || start > UINT64_MAX - (rows - 1)
        || !tiles || tiles > tiles_for(owner_len)
        ) return int(cudaErrorInvalidValue);
    const bool weighted = page == mgbfs_bitmap_weighted_rank_interval;
    if (weighted) {
        if (Colored || world < 2 || (domain.distinct & bitmap_xor_span_flag) ||
            boundary >= domain.total || owner_len > domain.total - boundary ||
            (owner == 0) != (boundary == 0) ||
            (owner == world - 1) != (owner_len == domain.total - boundary))
            return int(cudaErrorInvalidValue);
    } else if (domain.total <= owner || owner_len != 1 + (domain.total - 1 - owner) / world) {
        return int(cudaErrorInvalidValue);
    } else if (page == mgbfs_bitmap_relative_order) {
        if (world != 2 || boundary || domain.elements < 2 || domain.elements > 16 ||
            domain.elements != domain.distinct ||
            domain.total != mgbfs_bitmap_order_domain(domain.elements)) return int(cudaErrorInvalidValue);
    } else if (page == mgbfs_bitmap_mixed_rank_interval) {
        if (boundary || (domain.distinct & bitmap_xor_span_flag))
            return int(cudaErrorInvalidValue);
    } else if (mgbfs_bitmap_has_rank_interval(page)) {
        if (boundary || domain.elements < 2 || domain.elements > 16 ||
            !domain.distinct || domain.distinct > domain.elements ||
            (page & mgbfs_bitmap_suffix_mask) > domain.elements ||
            domain.total > mgbfs_bitmap_order_domain(domain.elements)) return int(cudaErrorInvalidValue);
        if (domain.distinct == domain.elements &&
            domain.total != mgbfs_bitmap_order_domain(domain.elements)) return int(cudaErrorInvalidValue);
    } else if ((!page && boundary) || (page && ((page & (page - 1)) || page > (1u << 20)
               || boundary != domain.total - domain.total % (uint64_t(page) * world)))) {
        return int(cudaErrorInvalidValue);
    }
    const uint32_t blocks = blocks_for(rows);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    const bool wide = !active_tiles && (grouped || uses_wide_prefix(tiles));
    if (state_bytes == 0 && domain.elements <= 16) {
        materialize<0, Colored><<<blocks, block_size, 0, cuda_stream>>>(
            bits, owner_len, prefix, active_tiles, tiles, start, rows, domain, world, owner, page, boundary, wide, soa, error, bank);
    } else if (state_bytes == 1) {
        materialize<1, Colored><<<blocks, block_size, 0, cuda_stream>>>(
            bits, owner_len, prefix, active_tiles, tiles, start, rows, domain, world, owner, page, boundary, wide, soa, error, bank);
    } else if (state_bytes == 8) {
        materialize<8, Colored><<<blocks, block_size, 0, cuda_stream>>>(
            bits, owner_len, prefix, active_tiles, tiles, start, rows, domain, world, owner, page, boundary, wide, soa, error, bank);
    } else {
        return int(cudaErrorInvalidValue);
    }
    return int(cudaGetLastError());
}

extern "C" int mgbfs_dense_bitmap_materialize_v1(const uint64_t* bits, uint64_t owner_len,
                                                 const uint64_t* prefix, uint64_t start, uint32_t rows,
                                                 BitmapDeviceDomain domain, uint32_t world, uint32_t owner,
                                                 uint32_t page, uint64_t boundary, uint32_t state_bytes,
                                                 void* soa, uint32_t* error, void* stream) {
    return launch_materialize(bits, owner_len, prefix, nullptr, tiles_for(owner_len), start, rows, domain,
                             world, owner, page, boundary, state_bytes, soa, error, stream);
}

extern "C" int mgbfs_dense_bitmap_grouped_materialize_v1(
    const uint64_t* bits, uint64_t owner_len, const uint64_t* prefix, uint64_t start,
    uint32_t rows, BitmapDeviceDomain domain, uint32_t world, uint32_t owner,
    uint32_t page, uint64_t boundary, uint32_t state_bytes, void* soa, uint32_t* error, void* stream) {
    return launch_materialize(bits, owner_len, prefix, nullptr, tiles_for(owner_len), start, rows,
                              domain, world, owner, page, boundary, state_bytes, soa, error, stream, true);
}

extern "C" int mgbfs_dense_color_materialize_v1(
    const uint64_t* state, uint64_t owner_len, uint32_t bank, const uint64_t* prefix,
    uint64_t start, uint32_t rows, BitmapDeviceDomain domain, uint32_t world, uint32_t owner,
    uint32_t page, uint64_t boundary, uint32_t state_bytes, void* soa, uint32_t* error,
    void* stream) {
    return launch_materialize<true>(state, owner_len, prefix, nullptr, tiles_for(owner_len), start, rows,
                                     domain, world, owner, page, boundary, state_bytes, soa, error, stream, false, bank);
}

extern "C" int mgbfs_dense_color_grouped_materialize_v1(
    const uint64_t* state, uint64_t owner_len, uint32_t bank, const uint64_t* prefix,
    uint64_t start, uint32_t rows, BitmapDeviceDomain domain, uint32_t world, uint32_t owner,
    uint32_t page, uint64_t boundary, uint32_t state_bytes, void* soa, uint32_t* error, void* stream) {
    return launch_materialize<true>(state, owner_len, prefix, nullptr, tiles_for(owner_len), start, rows,
                                    domain, world, owner, page, boundary, state_bytes, soa, error, stream, true, bank);
}

extern "C" int mgbfs_dense_bitmap_active_scratch_v2(uint32_t capacity, size_t* header, size_t* scratch) {
    if (!header || !scratch || capacity < 2 || capacity > INT_MAX) return int(cudaErrorInvalidValue);
    *header = sizeof(MgbfsDenseActive);
    *scratch = 0;
    auto status = cub::DeviceRadixSort::SortKeys(nullptr, *scratch, static_cast<const uint32_t*>(nullptr),
                                                static_cast<uint32_t*>(nullptr), int(capacity));
    if (status != cudaSuccess) return int(status);
    size_t scan = 0;
    status = cub::DeviceScan::InclusiveSum(nullptr, scan, static_cast<const uint64_t*>(nullptr),
                                           static_cast<uint64_t*>(nullptr), int(capacity));
    if (status == cudaSuccess && scan > *scratch) *scratch = scan;
    return int(status);
}

extern "C" int mgbfs_dense_bitmap_active_init_v2(uint64_t* bits, uint64_t* occupied, uint32_t* tiles,
                                                uint32_t capacity, void* stream) {
    if (!bits || !occupied || !tiles || capacity < 2) return int(cudaErrorInvalidValue);
    initialize_active<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        bits, occupied, tiles, capacity, nullptr, 0);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_dense_bitmap_active_page_init_v1(uint64_t* bits, uint64_t* occupied,
                                                     uint32_t* tiles, uint32_t capacity,
                                                     uint64_t* pages, uint32_t page_capacity,
                                                     void* stream) {
    if (!bits || !occupied || !tiles || !pages || capacity < 2 || capacity > INT_MAX ||
        !page_capacity || page_capacity > INT_MAX) return int(cudaErrorInvalidValue);
    // Both occupancy bitmaps are already zeroed by the allocating arena.
    initialize_active<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        bits, occupied, tiles, capacity, pages, page_capacity);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_dense_bitmap_active_page_prefix_v1(const uint64_t* bits, uint64_t owner_len,
                                                       uint64_t* prefix, void* scratch,
                                                       size_t scratch_bytes, void* stream) {
    const uint64_t tiles = tiles_for(owner_len);
    if (!bits || !tiles || tiles > uint64_t(UINT32_MAX) + 1 || !prefix || !scratch)
        return int(cudaErrorInvalidValue);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto initialized = cudaMemsetAsync(prefix, 0, sizeof(*prefix), cuda_stream);
    if (initialized != cudaSuccess) return int(initialized);
    return int(build_wide_prefix<true>(bits, owner_len, tiles, prefix, scratch, scratch_bytes,
                                       cuda_stream));
}

extern "C" int mgbfs_dense_bitmap_active_seed_v2(uint64_t* bits, uint64_t local, void* stream) {
    if (!bits) return int(cudaErrorInvalidValue);
    mark_seed<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(bits, local);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_dense_bitmap_active_rebuild_v1(uint64_t* bits, uint64_t owner_len, void* stream) {
    if (!bits || !owner_len || tiles_for(owner_len) > uint64_t(UINT32_MAX) + 1) {
        return int(cudaErrorInvalidValue);
    }
    const uint64_t words = owner_len / 64 + (owner_len % 64 != 0);
    rebuild_active<<<blocks_for(words), block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        bits, owner_len, words);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_dense_bitmap_active_clear_v2(uint64_t* bits, uint64_t owner_len,
                                                 uint32_t launch_items, void* stream) {
    if (!bits || !owner_len || !launch_items) return int(cudaErrorInvalidValue);
    const uint64_t tile_count = tiles_for(owner_len);
    const uint64_t words = owner_len / 64 + (owner_len % 64 != 0);
    const uint64_t occupied_words = tile_count / 64 + (tile_count % 64 != 0);
    const uint64_t pages = groups_for(tile_count);
    const uint64_t page_words = pages / 64 + (pages % 64 != 0);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    clear_active<<<blocks_for(launch_items), block_size, 0, cuda_stream>>>(
        bits, words, occupied_words, page_words);
    const auto cleared = cudaGetLastError();
    if (cleared != cudaSuccess) return int(cleared);
    // The two counts are adjacent at the start of the aligned device header.
    return int(cudaMemsetAsync(reinterpret_cast<MgbfsDenseActive*>(bits) - 1, 0,
                               2 * sizeof(uint32_t), cuda_stream));
}

extern "C" int mgbfs_dense_bitmap_active_prefix_v2(const uint64_t* bits, uint64_t owner_len,
                                                  const uint32_t* active_tiles, uint32_t* sorted_tiles,
                                                  uint32_t count, uint64_t* prefix, void* scratch,
                                                  size_t scratch_bytes, void* stream) {
    if (!bits || !active_tiles || !sorted_tiles || !count || count > INT_MAX ||
        !prefix || !scratch || count > tiles_for(owner_len)) return int(cudaErrorInvalidValue);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (count == 1) {
        prefix_single_active_tile<<<1, 1, 0, cuda_stream>>>(bits, owner_len, active_tiles, sorted_tiles, prefix);
        return int(cudaGetLastError());
    }
    if (count <= small_active_tiles) {
        prefix_small_active_tiles<<<1, small_active_tiles, 0, cuda_stream>>>(
            bits, owner_len, active_tiles, sorted_tiles, count, prefix);
        return int(cudaGetLastError());
    }
    size_t sort_bytes = scratch_bytes;
    auto status = cub::DeviceRadixSort::SortKeys(scratch, sort_bytes, active_tiles, sorted_tiles,
                                                 int(count), 0, 32, cuda_stream);
    if (status != cudaSuccess) return int(status);
    status = cudaMemsetAsync(prefix, 0, sizeof(*prefix), cuda_stream);
    if (status != cudaSuccess) return int(status);
    count_tiles<false><<<blocks_for(count), block_size, 0, cuda_stream>>>(
        bits, owner_len, sorted_tiles, count, prefix, 0);
    status = cudaGetLastError();
    if (status != cudaSuccess) return int(status);
    return int(cub::DeviceScan::InclusiveSum(scratch, scratch_bytes, prefix + 1, prefix + 1,
                                             int(count), cuda_stream));
}

extern "C" int mgbfs_dense_bitmap_active_materialize_v2(
    const uint64_t* bits, uint64_t owner_len, const uint64_t* prefix, const uint32_t* active_tiles,
    uint32_t count, uint64_t start, uint32_t rows, BitmapDeviceDomain domain, uint32_t world,
    uint32_t owner, uint32_t page, uint64_t boundary, uint32_t state_bytes, void* soa, uint32_t* error,
    void* stream) {
    if (!active_tiles) return int(cudaErrorInvalidValue);
    return launch_materialize(bits, owner_len, prefix, active_tiles, count, start, rows, domain, world,
                             owner, page, boundary, state_bytes, soa, error, stream);
}

template<bool Colored = false>
static int launch_locals(const uint64_t* bits, uint64_t owner_len, const uint64_t* prefix,
                         const uint32_t* active_tiles, uint64_t count, uint64_t start, uint32_t rows,
                         uint64_t* locals, uint32_t* error, void* stream, bool grouped = false,
                         uint32_t bank = 0) {
    if (Colored && (bank > 1 || active_tiles || (!grouped && uses_wide_prefix(count))))
        return int(cudaErrorInvalidValue);
    if (!rows) return 0;
    if (!bits || !prefix || !locals || !error || !count || count > tiles_for(owner_len) ||
        start > UINT64_MAX - (rows - 1)) return int(cudaErrorInvalidValue);
    const bool wide = !active_tiles && (grouped || uses_wide_prefix(count));
    materialize_locals<Colored><<<blocks_for(rows), block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        bits, owner_len, prefix, active_tiles, count, start, rows, wide, locals, error, bank);
    return int(cudaGetLastError());
}

extern "C" int mgbfs_dense_bitmap_select_local_v1(
    const uint64_t* bits, uint64_t owner_len, const uint64_t* prefix, uint64_t start, uint32_t rows,
    uint64_t* locals, uint32_t* error, void* stream) {
    return launch_locals(bits, owner_len, prefix, nullptr, tiles_for(owner_len), start, rows,
                         locals, error, stream);
}

extern "C" int mgbfs_dense_bitmap_grouped_select_local_v1(
    const uint64_t* bits, uint64_t owner_len, const uint64_t* prefix, uint64_t start, uint32_t rows,
    uint64_t* locals, uint32_t* error, void* stream) {
    return launch_locals(bits, owner_len, prefix, nullptr, tiles_for(owner_len), start, rows,
                         locals, error, stream, true);
}

extern "C" int mgbfs_dense_color_select_local_v1(
    const uint64_t* state, uint64_t owner_len, uint32_t bank, const uint64_t* prefix,
    uint64_t start, uint32_t rows, uint64_t* locals, uint32_t* error, void* stream) {
    return launch_locals<true>(state, owner_len, prefix, nullptr, tiles_for(owner_len), start, rows,
                               locals, error, stream, false, bank);
}

extern "C" int mgbfs_dense_color_grouped_select_local_v1(
    const uint64_t* state, uint64_t owner_len, uint32_t bank, const uint64_t* prefix,
    uint64_t start, uint32_t rows, uint64_t* locals, uint32_t* error, void* stream) {
    return launch_locals<true>(state, owner_len, prefix, nullptr, tiles_for(owner_len), start, rows,
                              locals, error, stream, true, bank);
}

extern "C" int mgbfs_dense_bitmap_active_select_local_v2(
    const uint64_t* bits, uint64_t owner_len, const uint64_t* prefix, const uint32_t* active_tiles,
    uint32_t count, uint64_t start, uint32_t rows, uint64_t* locals, uint32_t* error, void* stream) {
    if (!active_tiles) return int(cudaErrorInvalidValue);
    return launch_locals(bits, owner_len, prefix, active_tiles, count, start, rows, locals, error, stream);
}


extern "C" int mgbfs_dense_bitmap_xor_span_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_cyclic_phase_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_prime_phase_span_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_affine_coordinates_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_matrix_quadratic_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_matrix_structural_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_affine_layout_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_affine_binary_abi_v1() { return 1; }
extern "C" int mgbfs_dense_bitmap_affine_sparse_abi_v1() { return 1; }
extern "C" int mgbfs_dense_binary_matrix_abi_v1() { return 1; }
extern "C" int mgbfs_dense_binary_matrix_wide_abi_v1() { return 1; }

namespace {

// Permute bit i to i XOR offset while leaving the word address unchanged.
__device__ uint64_t xor_word_permute(uint64_t word, uint32_t offset) {
    constexpr uint64_t low[] = {
        0x5555555555555555ull, 0x3333333333333333ull, 0x0f0f0f0f0f0f0f0full,
        0x00ff00ff00ff00ffull, 0x0000ffff0000ffffull, 0x00000000ffffffffull,
    };
    #pragma unroll
    for (uint32_t bit = 0; bit < 6; ++bit) {
        const uint32_t shift = 1u << bit;
        if (offset & shift) word = ((word & low[bit]) << shift) | ((word >> shift) & low[bit]);
    }
    return word;
}

__global__ void xor_pull_words(const uint64_t* const* current, uint64_t* visited, uint64_t* next,
                               const uint64_t* masks, uint32_t moves, uint64_t local_rows,
                               uint32_t partitions, uint32_t owner, uint32_t next_banks,
                               unsigned long long* accepted) {
    using Count = cub::BlockReduce<unsigned long long, block_size>;
    __shared__ Count::TempStorage scratch;
    const uint64_t words = local_rows / 64 + (local_rows < 64);
    const uint64_t valid = local_rows < 64 ? (1ull << local_rows) - 1 : UINT64_MAX;
    unsigned long long count = 0;
    for (uint64_t word = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         word < words; word += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t unseen = ~visited[word] & valid;
        uint64_t found = 0;
        for (uint32_t move = 0; move < moves && found != unseen; ++move) {
            const uint64_t delta = masks[move] / partitions;
            const uint32_t peer = owner ^ (masks[move] & (partitions - 1));
            found |= xor_word_permute(current[peer][word ^ (delta / 64)], delta % 64) & unseen;
        }
        next[word] = found;
        visited[word] |= found;
        // Pull assigns this complete word to one writer. Register its tile
        // directly: marking a representative bit would atomically rewrite
        // the word that this lane has already produced in full.
        if (found && next_banks == mgbfs_dense_active_banks) {
            mgbfs_dense_register_tile(mgbfs_dense_active(next), word / mgbfs_dense_words_per_tile);
        }
        count += __popcll(found);
    }
    const auto total = Count(scratch).Sum(count);
    if (threadIdx.x == 0 && total) atomicAdd(accepted, total);
}

// One full warp owns 32 complete output words. Grouping is by source
// (logical peer, 2048-bit tile), not by destination lane. Even a saturated
// destination must keep supplying its source word to the other lanes.
__global__ void xor_grouped_pull_words(
    const uint64_t* const* current, uint64_t* visited, uint64_t* next,
    const uint64_t* program, uint32_t moves, uint64_t local_rows,
    uint32_t owner, uint32_t next_banks, unsigned long long* accepted) {
    static_assert(block_size % 32 == 0 && words_per_tile == 8);
    using Count = cub::BlockReduce<unsigned long long, block_size>;
    __shared__ Count::TempStorage scratch;
    constexpr unsigned full = 0xffffffffu;
    const unsigned lane = threadIdx.x & 31u;
    const uint64_t group_count = program[moves];
    const uint64_t* groups = program + moves + 1;
    const uint64_t* offsets = groups + 4 * group_count;
    const uint64_t tile_count = local_rows >> 11;
    const uint64_t warp = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    unsigned long long count = 0;
    for (uint64_t tile = warp; tile < tile_count; tile += warps) {
        const uint64_t word = (tile << 5) + lane;
        const uint64_t old = visited[word];
        const uint64_t unseen = ~old;
        uint64_t found = 0;
        for (uint64_t group = 0; group < group_count; ++group) {
            if (__all_sync(full, (found & unseen) == unseen)) break;
            const uint64_t* descriptor = groups + 4 * group;
            const uint32_t peer = owner ^ uint32_t(descriptor[0]);
            const uint64_t base = (tile ^ descriptor[1]) << 5;
            const uint64_t begin = descriptor[2], end = descriptor[3];
            if (end == begin + 1) {
                const uint32_t delta = uint32_t(offsets[begin]);
                found |= xor_word_permute(current[peer][base + (lane ^ (delta >> 6))],
                                           delta & 63u);
            } else {
                const unsigned long long source = current[peer][base + lane];
                for (uint64_t move = begin; move < end; ++move) {
                    const uint32_t delta = uint32_t(offsets[move]);
                    const uint32_t lane_xor = delta >> 6;
                    const auto value = lane_xor
                        ? __shfl_xor_sync(full, source, int(lane_xor)) : source;
                    found |= xor_word_permute(value, delta & 63u);
                }
            }
        }
        const uint64_t fresh = found & unseen;
        next[word] = fresh; // Full overwrite includes zero words in a reused bank.
        visited[word] = old | fresh;
        if (next_banks == mgbfs_dense_active_banks) {
            const unsigned nonempty = __ballot_sync(full, fresh != 0);
            if (!(lane & 7u) && ((nonempty >> lane) & 255u)) {
                mgbfs_dense_register_tile(mgbfs_dense_active(next), word / words_per_tile);
            }
        }
        count += __popcll(fresh);
    }
    const auto total = Count(scratch).Sum(count);
    if (threadIdx.x == 0 && total) atomicAdd(accepted, total);
}

__global__ void mixed_pull_words(const uint64_t* const* current, uint64_t* visited, uint64_t* next,
                                 const uint64_t* inverse_program, uint32_t moves, uint64_t local_rows,
                                 uint32_t partitions, uint32_t owner, uint32_t next_banks,
                                 unsigned long long* accepted) {
    using Count = cub::BlockReduce<unsigned long long, block_size>;
    __shared__ Count::TempStorage scratch;
    const uint64_t words = local_rows / 64 + (local_rows % 64 != 0);
    unsigned long long count = 0;
    // One warp owns both halves of one destination word. Adjacent lanes
    // evaluate consecutive local ranks, sharing the inverse program reads.
    // Keep even invalid and already-seen lanes in both ballots.
    static_assert(block_size % 32 == 0, "whole pull warps");
    const unsigned lane = threadIdx.x & 31u;
    const bool binary_world = (partitions & (partitions - 1u)) == 0;
    const unsigned shift = __ffs(partitions) - 1;
    // A digit whose stride is divisible by 64*P is constant across all
    // lanes of an aligned destination word. Its inverse update adds a
    // multiple of 64*P, preserving both logical owner and bit position.
    // Read only ordinary mixed digit programs, never affine descriptors.
    unsigned aligned_moves = 0;
#if __CUDA_ARCH__ >= 800
    if (binary_world && moves <= 32 && inverse_program[0] < UINT64_MAX - 2) {
        bool aligned = lane < moves;
        if (aligned) {
            const uint64_t mask = uint64_t(partitions) * 64 - 1;
            for (uint64_t at = inverse_program[lane]; at < inverse_program[lane + 1]; at += 3) {
                if (inverse_program[at] & mask) {
                    aligned = false;
                    break;
                }
            }
        }
        const unsigned eligible = __ballot_sync(0xffffffffu, aligned);
        if (__popc(eligible) >= 4) aligned_moves = eligible;
    }
#endif
    for (uint64_t word = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
         word < words; word += uint64_t(gridDim.x) * (blockDim.x / 32)) {
        const uint64_t first = word * 64;
        const uint64_t previous = visited[word];
        uint64_t found = 0;
        unsigned skip = 0;
#if __CUDA_ARCH__ >= 800
        if (aligned_moves && local_rows - first >= 64 && previous != UINT64_MAX) {
            uint64_t incoming = 0;
            if ((aligned_moves >> lane) & 1u) {
                const uint64_t source = bitmap_mixed_rank_move(
                    inverse_program, lane, first * partitions + owner);
                incoming = current[owner][(source >> shift) / 64];
            }
            const unsigned lo = __reduce_or_sync(0xffffffffu, unsigned(incoming));
            const unsigned hi = __reduce_or_sync(0xffffffffu, unsigned(incoming >> 32));
            found = (uint64_t(lo) | (uint64_t(hi) << 32)) & ~previous;
            skip = aligned_moves;
        }
#endif
        #pragma unroll 1
        for (unsigned half = 0; half < 64; half += 32) {
            const unsigned bit = half + lane;
            bool hit = false;
            if (first + bit < local_rows && !((previous | found) & (1ull << bit))) {
                const uint64_t target = (first + bit) * partitions + owner;
                uint32_t pending = skip ? (0xffffffffu >> (32 - moves)) & ~skip : 0;
                for (uint32_t i = 0; skip ? pending != 0 : i < moves; ++i) {
                    const uint32_t move = skip ? uint32_t(__ffs(pending) - 1) : i;
                    pending &= pending - 1;
                    const uint64_t source = bitmap_mixed_rank_move(inverse_program, move, target);
                    const uint64_t local = binary_world ? source >> shift : source / partitions;
                    const uint32_t peer = binary_world ? source & (partitions - 1u)
                                                       : source - local * partitions;
                    if ((current[peer][local / 64] >> (local % 64)) & 1ull) {
                        hit = true;
                        break;
                    }
                }
            }
            found |= uint64_t(__ballot_sync(0xffffffffu, hit)) << half;
        }
        if (lane == 0) {
            next[word] = found;
            visited[word] = previous | found;
            if (found && next_banks == mgbfs_dense_active_banks) {
                mgbfs_dense_register_tile(mgbfs_dense_active(next), word / mgbfs_dense_words_per_tile);
            }
            count += __popcll(found);
        }
    }
    const auto total = Count(scratch).Sum(count);
    if (threadIdx.x == 0 && total) atomicAdd(accepted, total);
}

}

// The device table lists immutable, readable frontier planes by logical owner.
// The compiled masks are certified below local_rows * partitions. Visited and
// next are disjoint owner-local writable planes. Next's active index, when
// supplied, must start empty, as must the accepted count.
extern "C" int mgbfs_dense_bitmap_xor_pull_v1(
    const uint64_t* const* current, uint64_t* visited, uint64_t* next, const uint64_t* masks,
    uint32_t moves, uint64_t local_rows, uint32_t partitions, uint32_t owner,
    uint32_t next_banks, unsigned long long* accepted, void* stream) {
    if (!current || !visited || !next || !masks || !accepted || !moves
        || !local_rows || (local_rows & (local_rows - 1))
        || !partitions || (partitions & (partitions - 1)) || owner >= partitions
        || local_rows > UINT64_MAX / partitions || !mgbfs_dense_banks(next_banks)) {
        return int(cudaErrorInvalidValue);
    }
    const uint64_t words = local_rows / 64 + (local_rows < 64);
    xor_pull_words<<<blocks_for(words), block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        current, visited, next, masks, moves, local_rows, partitions, owner, next_banks, accepted);
    return int(cudaGetLastError());
}

// Serialized groups are compiled and bounded once by DensePullPlan. Original
// masks prefix the program so domains smaller than a full warp tile retain the
// scalar path. The current planes and logical-owner table have the same layer
// readiness/immutability contract as xor_pull_v1; this does not change exchange.
extern "C" int mgbfs_dense_bitmap_xor_grouped_pull_v1(
    const uint64_t* const* current, uint64_t* visited, uint64_t* next, const uint64_t* program,
    uint32_t moves, uint64_t local_rows, uint32_t partitions, uint32_t owner,
    uint32_t next_banks, unsigned long long* accepted, void* stream) {
    if (!current || !visited || !next || !program || !accepted || !moves
        || !local_rows || (local_rows & (local_rows - 1))
        || !partitions || (partitions & (partitions - 1)) || owner >= partitions
        || local_rows > UINT64_MAX / partitions || !mgbfs_dense_banks(next_banks)) {
        return int(cudaErrorInvalidValue);
    }
    if (local_rows < 2048) {
        return mgbfs_dense_bitmap_xor_pull_v1(current, visited, next, program, moves,
            local_rows, partitions, owner, next_banks, accepted, stream);
    }
    const uint64_t words = local_rows / 64;
    xor_grouped_pull_words<<<blocks_for(words), block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        current, visited, next, program, moves, local_rows, owner, next_banks, accepted);
    return int(cudaGetLastError());
}

// Each compiled inverse maps the destination back along one original action.
// Current planes use equal cyclic owner strides and are immutable for the layer.
extern "C" int mgbfs_dense_bitmap_mixed_pull_v1(
    const uint64_t* const* current, uint64_t* visited, uint64_t* next, const uint64_t* inverse_program,
    uint32_t moves, uint64_t local_rows, uint32_t partitions, uint32_t owner,
    uint32_t next_banks, unsigned long long* accepted, void* stream) {
    if (!current || !visited || !next || !inverse_program || !accepted || !moves
        || !local_rows || !partitions || owner >= partitions
        || local_rows > UINT64_MAX / partitions || !mgbfs_dense_banks(next_banks)) {
        return int(cudaErrorInvalidValue);
    }
    const uint64_t words = local_rows / 64 + (local_rows % 64 != 0);
    mixed_pull_words<<<blocks_for(words * 32), block_size, 0, static_cast<cudaStream_t>(stream)>>>(
        current, visited, next, inverse_program, moves, local_rows, partitions, owner, next_banks,
        accepted);
    return int(cudaGetLastError());
}

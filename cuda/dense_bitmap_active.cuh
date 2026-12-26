#pragma once

#include <cuda/atomic>
#include <cstddef>
#include <cstdint>

constexpr uint32_t mgbfs_dense_active_banks = UINT32_MAX; // A bitmap, with a header before its words.
constexpr uint32_t mgbfs_dense_words_per_tile = 8;
constexpr uint32_t mgbfs_dense_bits_per_tile = mgbfs_dense_words_per_tile * 64;
constexpr uint32_t mgbfs_dense_tiles_per_page = 128;

struct MgbfsDenseActive {
    uint32_t count;
    uint32_t page_count;
    uint32_t capacity;
    uint32_t page_capacity;
    uint64_t* occupied;
    uint32_t* tiles;
    uint64_t* pages;
};
static_assert(offsetof(MgbfsDenseActive, count) == 0);
static_assert(offsetof(MgbfsDenseActive, page_count) == sizeof(uint32_t));

__device__ inline MgbfsDenseActive* mgbfs_dense_active(uint64_t* bits) {
    return reinterpret_cast<MgbfsDenseActive*>(bits) - 1;
}

__device__ inline const MgbfsDenseActive* mgbfs_dense_active(const uint64_t* bits) {
    return reinterpret_cast<const MgbfsDenseActive*>(bits) - 1;
}

__host__ __device__ inline bool mgbfs_dense_banks(uint32_t banks) {
    return banks == 0 || banks == mgbfs_dense_active_banks;
}

__device__ inline void mgbfs_dense_register_page(MgbfsDenseActive* active, uint64_t tile) {
    if (!active->pages) return;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> count(active->page_count);
    if (count.load(cuda::memory_order_relaxed) >= active->page_capacity) return;

    const uint64_t page = tile / mgbfs_dense_tiles_per_page;
    const uint64_t mask = uint64_t{1} << (page % 64);
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> word(active->pages[page / 64]);
    // The first registration is authoritative; repeated words in the same
    // page avoid another atomic update.
    if (!(word.load(cuda::memory_order_relaxed) & mask) &&
        !(word.fetch_or(mask, cuda::memory_order_relaxed) & mask)) {
        count.fetch_add(1, cuda::memory_order_relaxed);
    }
}

__device__ inline void mgbfs_dense_register_tile(MgbfsDenseActive* active, uint64_t tile) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> count(active->count);
    if (tile > UINT32_MAX) {
        // This bank is normally admitted without an active index above the
        // narrow address range. If supplied by another caller, force a full scan.
        atomicMax(&active->count, active->capacity);
        if (active->pages) atomicMax(&active->page_count, active->page_capacity);
        return;
    }
    if (count.load(cuda::memory_order_relaxed) >= active->capacity) {
        // The fine list can omit the tile, but its page still needs recording.
        mgbfs_dense_register_page(active, tile);
        return;
    }

    // One thread registers each touched tile, regardless of the number of
    // owner streams that discover states in its eight frontier words.
    auto* occupied = reinterpret_cast<unsigned long long*>(active->occupied);
    const auto mask = 1ull << (tile % 64);
    if (!(atomicOr(occupied + tile / 64, mask) & mask)) {
        const uint32_t slot = count.fetch_add(1, cuda::memory_order_relaxed);
        if (slot < active->capacity) active->tiles[slot] = static_cast<uint32_t>(tile);
        // Do this even if another registration filled the fine list meanwhile.
        mgbfs_dense_register_page(active, tile);
    }
}

__device__ inline void mgbfs_dense_mark(uint64_t* bits, uint32_t banks, uint64_t local) {
    auto* word = reinterpret_cast<unsigned long long*>(bits) + local / 64;
    const auto old = atomicOr(word, 1ull << (local % 64));
    if (banks == mgbfs_dense_active_banks && !old) {
        mgbfs_dense_register_tile(mgbfs_dense_active(bits), local / mgbfs_dense_bits_per_tile);
    }
}

__device__ __forceinline__ void mgbfs_dense_claim(
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t local, uint64_t* accepted) {
    auto* word = reinterpret_cast<unsigned long long*>(visited) + local / 64;
    const auto mask = 1ull << (local % 64);
    if (atomicOr(word, mask) & mask) return;
    mgbfs_dense_mark(frontier, banks, local);
    const unsigned winners = __activemask();
    if ((threadIdx.x & 31u) == unsigned(__ffs(int(winners)) - 1))
        atomicAdd(reinterpret_cast<unsigned long long*>(accepted), __popc(winners));
}

// Set-valued reachability with no retractable claims. A group can
// include duplicate bits. Arbitration across warps and receive streams
// remains the device-wide atomic OR, and only its fresh bits count.
__device__ __forceinline__ void mgbfs_dense_claim_word(
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t local, uint64_t* accepted) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x & 31u;
    const auto index = static_cast<unsigned long long>(local >> 6);
    const unsigned group = __match_any_sync(__activemask(), index);
    if ((group & (group - 1u)) != 0) {
        const auto bit = 1ull << (local & 63u);
        const unsigned lo = __reduce_or_sync(group, unsigned(bit));
        const unsigned hi = __reduce_or_sync(group, unsigned(bit >> 32));
        if (lane != unsigned(__ffs(int(group)) - 1)) return;
        const auto mask = (static_cast<unsigned long long>(hi) << 32) | lo;
        const auto fresh = mask & ~atomicOr(reinterpret_cast<unsigned long long*>(visited) + index, mask);
        if (!fresh) return;
        const auto old = atomicOr(reinterpret_cast<unsigned long long*>(frontier) + index, fresh);
        if (!old && banks == mgbfs_dense_active_banks)
            mgbfs_dense_register_tile(mgbfs_dense_active(frontier), local / mgbfs_dense_bits_per_tile);
        const unsigned leaders = __activemask();
        const unsigned count = __reduce_add_sync(leaders, unsigned(__popcll(fresh)));
        if (lane == unsigned(__ffs(int(leaders)) - 1))
            atomicAdd(reinterpret_cast<unsigned long long*>(accepted), count);
        return;
    }
#endif
    mgbfs_dense_claim(visited, frontier, banks, local, accepted);
}

__device__ __forceinline__ void mgbfs_csr_claim_word(
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t local, uint64_t* accepted) {
    mgbfs_dense_claim_word(visited, frontier, banks, local, accepted);
}

// A set bit in the owner bitmap cannot become clear while the committed
// history and the current layer are live. A stale zero can only cause a
// redundant claim. The winning test is always atomic, even for one lane.
// Never use this for speculative reservations or an output with witnesses.
__device__ __forceinline__ void mgbfs_dense_monotone_claim(
    uint64_t* visited, uint64_t* frontier, uint32_t banks, uint64_t local, uint64_t* accepted) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> word(visited[local >> 6]);
    if (word.load(cuda::memory_order_relaxed) & (1ull << (local & 63u))) return;
    mgbfs_dense_claim_word(visited, frontier, banks, local, accepted);
}

#pragma once

#include <cuda/atomic>
#include <cstdint>

constexpr uint32_t mgbfs_dense_active_banks = UINT32_MAX; // A bitmap, with a header before its words.
constexpr uint32_t mgbfs_dense_words_per_tile = 8;
constexpr uint32_t mgbfs_dense_bits_per_tile = mgbfs_dense_words_per_tile * 64;

struct MgbfsDenseActive {
    uint32_t count;
    uint32_t capacity;
    uint64_t* occupied;
    uint32_t* tiles;
};

__device__ inline MgbfsDenseActive* mgbfs_dense_active(uint64_t* bits) {
    return reinterpret_cast<MgbfsDenseActive*>(bits) - 1;
}

__host__ __device__ inline bool mgbfs_dense_banks(uint32_t banks) {
    return banks == 0 || banks == mgbfs_dense_active_banks;
}

__device__ inline void mgbfs_dense_register_tile(MgbfsDenseActive* active, uint64_t tile) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> count(active->count);
    if (count.load(cuda::memory_order_relaxed) >= active->capacity) return;

    // One thread registers each touched tile, regardless of the number of
    // owner streams that discover states in its eight frontier words.
    if (tile > UINT32_MAX) {
        // This bank is normally admitted without an active index above the
        // narrow address range. If supplied by another caller, force the full scan.
        atomicMax(&active->count, active->capacity);
        return;
    }
    auto* occupied = reinterpret_cast<unsigned long long*>(active->occupied);
    const auto mask = 1ull << (tile % 64);
    if (!(atomicOr(occupied + tile / 64, mask) & mask)) {
        const uint32_t slot = count.fetch_add(1, cuda::memory_order_relaxed);
        if (slot < active->capacity) active->tiles[slot] = static_cast<uint32_t>(tile);
    }
}

__device__ inline void mgbfs_dense_mark(uint64_t* bits, uint32_t banks, uint64_t local) {
    auto* word = reinterpret_cast<unsigned long long*>(bits) + local / 64;
    const auto old = atomicOr(word, 1ull << (local % 64));
    if (banks == mgbfs_dense_active_banks && !old) {
        mgbfs_dense_register_tile(mgbfs_dense_active(bits), local / mgbfs_dense_bits_per_tile);
    }
}

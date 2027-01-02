#define MGBFS_TOPSPIN_BUILD
#include "topspin_frontier.h"
#include "launch_resources.cuh"
#include "tile_choice.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "topspin_frontier_kernels.cuh"

namespace mgbfs::topspin {
namespace {

using Clock = std::chrono::steady_clock;
struct WidthStats {
    uint64_t sampled = 0, comparisons = 0, promoted = 0, deployed = 0;
};
thread_local WidthStats width_stats;
// Same calling thread and reset boundary as width_stats. Count each
// submitted payload once, including host-staged transfers.
thread_local uint64_t peer_bytes[max_devices][max_devices]{};
thread_local Word peer_world = 0;
thread_local Word conjugate_pairs=0,conjugate_unique=0;
constexpr Word seal_block_limit = 2048;
constexpr uint64_t pinned_payload_limit = 512ull << 20;
constexpr Word active_tile_limit = 1u << 18;
constexpr Word active_tile_group_limit = 32;
static_assert(sizeof(MgbfsTopspinResultV1) == 96);
static_assert(sizeof(Counters) == 40);

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

#define TOPSPIN_CUDA(call) check((call), #call)

uint64_t elapsed(Clock::time_point since) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - since).count();
}

struct PreviousDevice {
    int value = 0;
    PreviousDevice() { TOPSPIN_CUDA(cudaGetDevice(&value)); }
    ~PreviousDevice() { cudaSetDevice(value); }
};

struct Request {
    const Word* devices;
    Word device_count, warmups, ring_capacity, k;
    uint64_t rings;
    uint64_t* penultimate_ids;
    uint64_t* terminal_ids;
    Word terminal_capacity;
    int (*cancel)(void*);
    void* context;
    uint64_t* allocated_by_rank = nullptr;
    uint64_t* sampled_by_rank = nullptr;
    Word slot_capacity = transport_capacity;
    const RotationMoves* rotation = nullptr;
    const phase_groups::Groups* conjugate_groups = nullptr;
    DihedralMultiset multiset;
    DihedralBlocks blocks;
    const Word* block_start = nullptr;
    uint64_t root_id = 0;
    const uint64_t* owner_ends = nullptr;
    OwnerIntervals owner_intervals{};
    uint64_t* committed_ns = nullptr;
    MgbfsOrbitRankV1* rank_storage = nullptr;
    bool stop_at_commit = false;
    Word active_tile_width = 0;
    Word field_bits = 1;

    Word edges_per_state() const { return rotation ? std::max(1u, rotation->count) : 1; }
};

uint64_t tiles_for(uint64_t rings, Word tile) {
    return rings / tile + (rings % tile != 0);
}

std::pair<uint64_t, uint64_t> rank_bounds(Word rank, const Request& request) {
    if (request.owner_intervals.ends[request.device_count - 1])
        return {rank ? request.owner_intervals.ends[rank - 1] : 0, request.owner_intervals.ends[rank]};
    return {rank * request.rings / request.device_count,
            (rank + 1) * request.rings / request.device_count};
}

struct PeerTopology {
    bool two_direct = false;
    std::array<std::array<bool, max_devices>, max_devices> direct{};
    std::array<bool, max_devices> staging{};
};

template<int N, Layout layout, bool TwoBit>
struct Rank {
    static constexpr Word phases = phase_count<N, layout>;
    using Id = Identity<N, layout>;
    using Index = Ring<N, layout>;
    static constexpr bool wide = sizeof(Index) > sizeof(Word);
    int device = 0;
    // Each rank executes one expansion specialization for this traversal.
    launch::EndpointResources expansion;
    bool use_wide = false, distinct_widths = false;
    struct ExpansionShape {
        Word compact = 0, compact_active = 0, wide = 0, wide_active = 0;
        Word blocks = 0, threads = 0;
    };
    template<class Kernel>
    ExpansionShape expansion_shape(Kernel kernel, Word amount) {
        TOPSPIN_CUDA(launch::kernel_resources(device, expansion, kernel));
        ExpansionShape shape{};
        launch::resident_shapes(expansion, amount, shape, false, word_bits);
        if (!shape.compact) throw std::runtime_error("no legal full-warp expansion grid");
        distinct_widths = shape.wide != shape.compact;
        shape.threads = use_wide ? shape.wide : shape.compact;
        shape.blocks = 1 + (amount - 1) / shape.threads;
        return shape;
    }
    Index begin = 0, end = 0;
    Word records = 0, capacity = 0;
    uint64_t states = 0, committed_visited = 0;
    Word current_bank = 0, send_capacity = 0, receive_capacity = 0;
    size_t bitmap_words = 0;
    uint64_t allocated = 0, sampled = 0;
    cudaStream_t stream = nullptr;
    Word* visited = nullptr;
    Word* masks = nullptr;
    std::array<Word*, 2> bitmaps{};
    std::array<Record<N, layout>*, 2> queues{};
    Counters* counters = nullptr;
    Counters* host = nullptr;
    Id *send = nullptr, *packed = nullptr, *receive = nullptr, *staging = nullptr;
    RouteDirectory* routes = nullptr;
    Word* host_counts = nullptr;
    std::array<Word, max_devices> host_offsets{};
    Word active_tiles = 0;
    Word active_tile_width = 0;
    Word field_bits = TwoBit ? 2 : 1;
    Word* active_counts = nullptr;
    Word* host_active_counts = nullptr;
    uint64_t* extract_ids = nullptr;
    phase_groups::Groups* conjugate_groups = nullptr;

    Rank() = default;
    Rank(const Rank&) = delete;
    Rank& operator=(const Rank&) = delete;

    ~Rank() {
        if (!stream) return;
        cudaSetDevice(device);
        cudaStreamSynchronize(stream);
        for (auto* bits : bitmaps) if (bits) cudaFree(bits);
        for (auto* queue : queues) if (queue) cudaFree(queue);
        if (visited) cudaFree(visited);
        if (masks) cudaFree(masks);
        if (counters) cudaFree(counters);
        if (send) cudaFree(send);
        if (packed) cudaFree(packed);
        if (receive) cudaFree(receive);
        if (routes) cudaFree(routes);
        if (conjugate_groups) cudaFree(conjugate_groups);
        if (active_counts) cudaFree(active_counts);
        if (extract_ids) cudaFree(extract_ids);
        if (staging) cudaFreeHost(staging);
        if (host_counts) cudaFreeHost(host_counts);
        if (host_active_counts) cudaFreeHost(host_active_counts);
        if (host) cudaFreeHost(host);
        cudaStreamDestroy(stream);
    }

    template<class T>
    void allocate(T*& address, size_t count) {
        if (!count) return;
        TOPSPIN_CUDA(cudaMalloc(&address, count * sizeof(T)));
        allocated += count * sizeof(T);
    }

    void select() const { TOPSPIN_CUDA(cudaSetDevice(device)); }
    void sync() const { TOPSPIN_CUDA(cudaStreamSynchronize(stream)); }

    void sample() {
        select();
        size_t free = 0, total = 0;
        TOPSPIN_CUDA(cudaMemGetInfo(&free, &total));
        sampled = std::max<uint64_t>(sampled, total - free);
    }

    template<bool Sparse>
    void init(Word rank, const Request& request, bool staged) {
        device = request.devices[rank];
        select();
        const auto [first, last] = rank_bounds(rank, request);
        begin = Index(first);
        end = Index(last);
        const size_t local_states = size_t(end - begin) * phases;
        if constexpr (TwoBit) field_bits = request.field_bits;
        bitmap_words = tiles_for(local_states, word_bits / field_bits);
        TOPSPIN_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto before_visited = allocated;
        allocate(visited, bitmap_words);
        const auto visited_bytes = allocated - before_visited;
        allocate(counters, 1);
        if constexpr (layout == Layout::dihedral) {
            if(request.conjugate_groups) {
                allocate(conjugate_groups,1);
                TOPSPIN_CUDA(cudaMemcpyAsync(conjugate_groups,request.conjugate_groups,
                    sizeof(*conjugate_groups),cudaMemcpyHostToDevice,stream));
            }
        }
        TOPSPIN_CUDA(cudaMallocHost(&host, sizeof(*host)));
        const auto before_frontier = allocated;
        if constexpr (Sparse) {
            capacity = request.ring_capacity ? std::min(request.ring_capacity, end - begin) : end - begin;
            allocate(masks, end - begin);
            for (auto& queue : queues) allocate(queue, capacity);
        } else if constexpr (!TwoBit) {
            for (auto& bitmap : bitmaps) allocate(bitmap, bitmap_words);
        }
        if (request.rank_storage) {
            // These exact allocations are reused through every layer.
            // Communication, counters and terminal scratch are included
            // only in allocated_by_rank. An arena never proves reachability.
            auto& report = request.rank_storage[rank];
            report = {};
            report.owner_end = end;
            report.addressable_states = local_states;
            if constexpr (!Sparse) {
                report.arena_bytes = visited_bytes + (allocated - before_frontier);
                report.planes = TwoBit ? 1u : 1u + Word(bitmaps.size());
                report.bits_per_state = TwoBit ? field_bits : report.planes;
            }
        }
        if (request.device_count > 1) {
            send_capacity = std::min<uint64_t>(uint64_t(local_states) * request.edges_per_state(),
                                               request.slot_capacity);
            const size_t peer_states = local_states ? size_t(request.rings - (end - begin)) * phases : 0;
            receive_capacity = std::min<uint64_t>(uint64_t(peer_states) * request.edges_per_state(),
                                                  request.slot_capacity);
            allocate(send, send_capacity);
            allocate(receive, receive_capacity);
            if (request.device_count > 2 && send_capacity) {
                allocate(packed, send_capacity);
                allocate(routes, 1);
                TOPSPIN_CUDA(cudaMallocHost(&host_counts, request.device_count * sizeof(Word)));
            }
            if (staged && send_capacity)
                TOPSPIN_CUDA(cudaHostAlloc(&staging, size_t(send_capacity) * sizeof(Id), cudaHostAllocPortable));
        }
        if constexpr (layout == Layout::dihedral) {
            if (request.active_tile_width && local_states) {
                active_tile_width = request.active_tile_width;
                active_tiles = Word(tiles_for(end - begin, active_tile_width));
                allocate(active_counts, active_tiles);
                TOPSPIN_CUDA(cudaMallocHost(&host_active_counts, size_t(active_tiles) * sizeof(Word)));
            }
        }
        if (request.terminal_capacity)
            allocate(extract_ids, std::min<size_t>(request.terminal_capacity, local_states));
        sample();
    }

    template<bool Sparse>
    void reset(uint64_t root_id) {
        select();
        const uint64_t root_ring = root_id / phases;
        const bool owns_root = root_ring >= begin && root_ring < end;
        states = records = owns_root ? 1 : 0;
        committed_visited = states;
        current_bank = 0;
        if (!bitmap_words) return;
        if constexpr (TwoBit) {
            // Subsequent tile counts are written by the previous layer's seal.
            if (owns_root && active_tiles) {
                std::fill_n(host_active_counts, active_tiles, 0);
                host_active_counts[(root_ring - begin) / active_tile_width] = 1;
            }
        }
        TOPSPIN_CUDA(cudaMemsetAsync(visited, 0, bitmap_words * sizeof(Word), stream));
        if constexpr (Sparse) {
            TOPSPIN_CUDA(cudaMemsetAsync(masks, 0, size_t(end - begin) * sizeof(Word), stream));
        } else if constexpr (!TwoBit) {
            TOPSPIN_CUDA(cudaMemsetAsync(bitmaps[0], 0, bitmap_words * sizeof(Word), stream));
        }
        if (owns_root) {
            const uint64_t state = (root_ring - begin) * phases + root_id % phases;
            Word* mark = &host->overflow;
            *mark = 1u << ((state % (word_bits / field_bits)) * field_bits);
            const auto word = state / (word_bits / field_bits);
            TOPSPIN_CUDA(cudaMemcpyAsync(visited + word, mark, sizeof(*mark), cudaMemcpyHostToDevice, stream));
            if constexpr (Sparse) {
                static constexpr Record<N, layout> record = 1;
                TOPSPIN_CUDA(cudaMemcpyAsync(queues[0], &record, sizeof(record), cudaMemcpyHostToDevice, stream));
            } else if constexpr (!TwoBit) {
                TOPSPIN_CUDA(cudaMemcpyAsync(bitmaps[0] + word, mark, sizeof(*mark), cudaMemcpyHostToDevice, stream));
            }
        }
    }

    template<bool Sparse>
    void begin_layer() {
        select();
        TOPSPIN_CUDA(cudaMemsetAsync(counters, 0, sizeof(*counters), stream));
        if constexpr (!Sparse && !TwoBit) {
            if (bitmap_words)
                TOPSPIN_CUDA(cudaMemsetAsync(bitmaps[current_bank ^ 1], 0, bitmap_words * sizeof(Word), stream));
        }
    }

    template<bool Sparse>
    Index work() const {
        if constexpr (Sparse) return records;
        return states ? end - begin : 0;
    }

    void count_current_tiles(Word tile) {
        if (!states || !active_tiles) return;
        select();
        count_active_tiles<<<active_tiles, block_size, 0, stream>>>(
            bitmaps[current_bank], uint64_t(end - begin) * phases, tile * phases, active_counts);
        TOPSPIN_CUDA(cudaGetLastError());
        TOPSPIN_CUDA(cudaMemcpyAsync(host_active_counts, active_counts, size_t(active_tiles) * sizeof(Word),
                                    cudaMemcpyDeviceToHost, stream));
    }

    Word active_at(Word tile) const {
        return states && tile < active_tiles ? host_active_counts[tile] : 0;
    }

    Owner<N, layout> owner() const {
        return {begin, end, capacity, send_capacity, visited, bitmaps[current_bank ^ 1], masks,
                queues[current_bank ^ 1], counters, send, current_bank + 1, field_bits};
    }

    template<bool Sparse>
    void expand_tile(Index offset, Word tile, const Request& request) {
        select();
        const auto world = request.device_count;
        const bool exchange = world > 1;
        if (exchange) TOPSPIN_CUDA(cudaMemsetAsync(&counters->outgoing, 0, sizeof(Word), stream));
        const Word amount = offset < work<Sparse>() ? Word(std::min<Index>(tile, work<Sparse>() - offset)) : 0;
        if (amount) {
            if constexpr (layout == Layout::dihedral) {
                static_assert(!Sparse, "dihedral traversal uses a Dense frontier");
                if (request.blocks.stride) {
                    const auto shape = expansion_shape(expand_dihedral<N, false, TwoBit, true>, amount);
                    expand_dihedral<N, false, TwoBit, true><<<shape.blocks, shape.threads, 0, stream>>>(
                        owner(), bitmaps[current_bank], offset, amount, *request.rotation, {}, request.blocks, conjugate_groups);
                } else if (request.multiset.suffix_count) {
                    if constexpr (N >= 5) {
                        const auto shape = expansion_shape(expand_dihedral<N, true, TwoBit>, amount);
                        expand_dihedral<N, true, TwoBit><<<shape.blocks, shape.threads, 0, stream>>>(
                            owner(), bitmaps[current_bank], offset, amount, *request.rotation, request.multiset, {}, conjugate_groups);
                    }
                } else {
                    const auto shape = expansion_shape(expand_dihedral<N, false, TwoBit>, amount);
                    expand_dihedral<N, false, TwoBit><<<shape.blocks, shape.threads, 0, stream>>>(
                        owner(), bitmaps[current_bank], offset, amount, *request.rotation, {}, {}, conjugate_groups);
                }
            } else if (request.rotation) {
                if constexpr (!Sparse && N >= 3 && N <= rotation_degree_limit
                              && !alternating_layout<layout>) {
                    const auto shape = expansion_shape(expand_rotations<N, layout, TwoBit>, amount);
                    expand_rotations<N, layout, TwoBit><<<shape.blocks, shape.threads, 0, stream>>>(
                        owner(), bitmaps[current_bank], offset, amount, *request.rotation);
                } else {
                    throw std::logic_error("rotation traversal requires a supported Dense rank");
                }
            } else {
                const auto shape = expansion_shape(expand<N, Sparse, layout, TwoBit>, amount);
                expand<N, Sparse, layout, TwoBit><<<shape.blocks, shape.threads, 0, stream>>>(
                    owner(), bitmaps[current_bank], queues[current_bank], offset, amount, request.k);
            }
            TOPSPIN_CUDA(cudaGetLastError());
            if (routes && (request.rotation ? request.rotation->count > 0 : request.k != 1)) {
                const Word blocks = std::min(grid(amount * phases * request.edges_per_state()), seal_block_limit);
                TOPSPIN_CUDA(cudaMemsetAsync(routes->counts, 0, world * sizeof(Word), stream));
                count_routes<<<blocks, block_size, 0, stream>>>(
                    send, send_capacity, counters, routes, phases, request.rings, world, request.owner_intervals);
                TOPSPIN_CUDA(cudaGetLastError());
                index_routes<<<1, 1, 0, stream>>>(routes, world);
                TOPSPIN_CUDA(cudaGetLastError());
                scatter_routes<<<blocks, block_size, 0, stream>>>(
                    send, packed, send_capacity, counters, routes, phases, request.rings, world, request.owner_intervals);
                TOPSPIN_CUDA(cudaGetLastError());
                TOPSPIN_CUDA(cudaMemcpyAsync(host_counts, routes->counts, world * sizeof(Word),
                                            cudaMemcpyDeviceToHost, stream));
            }
        }
        if (exchange) {
            TOPSPIN_CUDA(cudaMemcpyAsync(&host->outgoing, &counters->outgoing, sizeof(Word),
                                        cudaMemcpyDeviceToHost, stream));
        }
    }

    void collect_counts() {
        select();
        TOPSPIN_CUDA(cudaMemcpyAsync(host, counters, sizeof(*counters), cudaMemcpyDeviceToHost, stream));
    }

    template<bool Sparse>
    void seal_next(Word blocks, bool capture_current) {
        if constexpr (Sparse) {
            if (begin == end) return;
            select();
            seal_records<N, layout><<<blocks, block_size, 0, stream>>>(
                queues[current_bank ^ 1], masks, end - begin, capacity, counters);
            TOPSPIN_CUDA(cudaGetLastError());
        } else if constexpr (TwoBit) {
            if (!bitmap_words) return;
            select();
            const Word count_blocks = active_tiles ? active_tiles : Word(std::min<size_t>(
                (bitmap_words + block_size - 1) / block_size, seal_block_limit));
            const uint64_t words_per_tile = uint64_t(active_tile_width) * phases / (word_bits / field_bits);
            seal_packed_color<<<count_blocks, block_size, 0, stream>>>(
                visited, uint64_t(end - begin) * phases, uint64_t(begin) * phases, field_bits,
                current_bank + 1, words_per_tile, active_counts, capture_current ? extract_ids : nullptr,
                capture_current ? Word(states) : 0, counters);
            TOPSPIN_CUDA(cudaGetLastError());
            if (active_tiles) TOPSPIN_CUDA(cudaMemcpyAsync(host_active_counts, active_counts,
                size_t(active_tiles) * sizeof(Word), cudaMemcpyDeviceToHost, stream));
        } else if constexpr (!TwoBit) {
            if (!bitmap_words) return;
            select();
            const Word bitmap_blocks = Word(std::min<size_t>(
                (bitmap_words + block_size - 1) / block_size, seal_block_limit));
            const Word tail_bits = size_t(end - begin) * phases % word_bits;
            using Count = std::conditional_t<wide, unsigned long long, Word>;
            seal_bitmap<Count><<<bitmap_blocks, block_size, 0, stream>>>(
                bitmaps[current_bank ^ 1], visited, bitmap_words, tail_bits, counters);
            TOPSPIN_CUDA(cudaGetLastError());
        }
    }

    uint64_t verify_physical_visited() {
        select();
        if (bitmap_words) {
            const Word blocks = Word(std::min<size_t>(
                (bitmap_words + block_size - 1) / block_size, seal_block_limit));
            audit_visited_population<<<blocks, block_size, 0, stream>>>(visited, bitmap_words, counters);
            TOPSPIN_CUDA(cudaGetLastError());
        }
        collect_counts();
        sync();
        return host->visited_population;
    }

    template<bool Sparse>
    void commit() {
        states = host->sealed_states;
        if constexpr (Sparse) records = host->records;
        committed_visited += states;
        current_bank ^= 1;
    }

    template<bool Sparse>
    void write_ids(uint64_t* output) {
        if (!states) return;
        select();
        TOPSPIN_CUDA(cudaMemsetAsync(&counters->outgoing, 0, sizeof(Word), stream));
        const auto items = work<Sparse>();
        const Word blocks = wide ? grid(Word(std::min<Index>(items, seal_block_limit * block_size)))
                                 : grid(Word(items));
        extract<N, Sparse, layout, TwoBit><<<blocks, block_size, 0, stream>>>(
            TwoBit ? visited : bitmaps[current_bank], queues[current_bank], begin, work<Sparse>(), extract_ids,
            states, &counters->outgoing, current_bank + 1, field_bits);
        TOPSPIN_CUDA(cudaGetLastError());
        TOPSPIN_CUDA(cudaMemcpyAsync(output, extract_ids, size_t(states) * sizeof(uint64_t),
                                    cudaMemcpyDeviceToHost, stream));
        TOPSPIN_CUDA(cudaMemcpyAsync(&host->outgoing, &counters->outgoing, sizeof(Word),
                                    cudaMemcpyDeviceToHost, stream));
        sync();
        if (host->outgoing != states) throw std::runtime_error("TopSpin terminal cardinality mismatch");
        std::sort(output, output + states);
    }

    void write_captured_ids(uint64_t* output) {
        if (host->records != states)
            throw std::runtime_error("TopSpin colored terminal cardinality mismatch");
        if (!states) return;
        select();
        TOPSPIN_CUDA(cudaMemcpyAsync(output, extract_ids, size_t(states) * sizeof(uint64_t),
                                    cudaMemcpyDeviceToHost, stream));
        sync();
        std::sort(output, output + states);
    }
};

template<int N, Layout layout, bool TwoBit>
struct DrainRanks {
    std::vector<Rank<N, layout, TwoBit>>& ranks;

    ~DrainRanks() {
        // On failures a peer copy may still read the other rank's slot.
        for (auto& rank : ranks) {
            if (rank.stream && cudaSetDevice(rank.device) == cudaSuccess)
                cudaStreamSynchronize(rank.stream);
        }
    }
};

PeerTopology peer_topology(const Request& request) {
    PeerTopology topology;
    for (Word source = 0; source < request.device_count; ++source) {
        const auto [source_begin, source_end] = rank_bounds(source, request);
        if (source_begin == source_end) continue;
        for (Word target = 0; target < request.device_count; ++target) {
            if (source == target) continue;
            const auto [target_begin, target_end] = rank_bounds(target, request);
            if (target_begin == target_end) continue;
            int access = 0;
            TOPSPIN_CUDA(cudaDeviceCanAccessPeer(&access, request.devices[target], request.devices[source]));
            topology.direct[target][source] = access != 0;
            topology.staging[source] |= access == 0;
        }
    }
    if (request.device_count == 2) {
        topology.two_direct = topology.direct[0][1] && topology.direct[1][0];
        if (!topology.two_direct) topology.staging[0] = topology.staging[1] = true;
    }
    return topology;
}

template<int N, bool Sparse, Layout layout, bool TwoBit>
void exchange_tiles(std::vector<Rank<N, layout, TwoBit>>& ranks, bool peer, MgbfsTopspinResultV1& result) {
    using Id = Identity<N, layout>;
    for (auto& rank : ranks) {
        rank.select();
        rank.sync();
        if (rank.host->outgoing > rank.send_capacity)
            throw std::runtime_error("TopSpin transport capacity invariant violated");
    }
    if (!peer) {
        for (auto& source : ranks) {
            if (!source.host->outgoing) continue;
            source.select();
            TOPSPIN_CUDA(cudaMemcpyAsync(source.staging, source.send,
                size_t(source.host->outgoing) * sizeof(Id), cudaMemcpyDeviceToHost, source.stream));
        }
        for (auto& source : ranks) {
            source.select();
            source.sync();
        }
    }
    for (Word r = 0; r < ranks.size(); ++r) {
        auto& target = ranks[r];
        const auto& source = ranks[r ^ 1];
        const Word count = source.host->outgoing;
        if (!count) continue;
        const size_t bytes = size_t(count) * sizeof(Id);
        target.select();
        if (peer) {
            TOPSPIN_CUDA(cudaMemcpyPeerAsync(target.receive, target.device, source.send,
                                             source.device, bytes, target.stream));
        } else {
            TOPSPIN_CUDA(cudaMemcpyAsync(target.receive, source.staging, bytes,
                                        cudaMemcpyHostToDevice, target.stream));
        }
        receive<N, Sparse, layout, TwoBit><<<grid(count), block_size, 0, target.stream>>>(
            target.owner(), target.receive, count);
        TOPSPIN_CUDA(cudaGetLastError());
        result.sent_bytes += bytes;
        peer_bytes[r ^ 1][r] += bytes;
        ++result.sent_messages;
    }
    // Each source owns one reusable slot. Both receivers must release their
    // reads before either source is allowed to generate into its slot again.
    for (auto& rank : ranks) {
        rank.select();
        rank.sync();
    }
}

template<int N, bool Sparse, Layout layout, bool TwoBit>
void exchange_many(std::vector<Rank<N, layout, TwoBit>>& ranks, const PeerTopology& topology,
                   MgbfsTopspinResultV1& result) {
    using Id = Identity<N, layout>;
    const Word world = Word(ranks.size());
    for (Word source_id = 0; source_id < world; ++source_id) {
        auto& source = ranks[source_id];
        source.select();
        source.sync();
        const Word outgoing = source.host->outgoing;
        if (!outgoing) continue;
        if (outgoing > source.send_capacity)
            throw std::runtime_error("TopSpin transport capacity invariant violated");
        Word offset = 0;
        for (Word target_id = 0; target_id < world; ++target_id) {
            const Word count = source.host_counts[target_id];
            source.host_offsets[target_id] = offset;
            if (count > outgoing - offset || count > ranks[target_id].receive_capacity ||
                (count && target_id == source_id))
                throw std::runtime_error("TopSpin invalid destination span");
            offset += count;
        }
        if (offset != outgoing) throw std::runtime_error("TopSpin incomplete destination spans");
    }

    std::array<bool, max_devices> pending{};
    for (Word source_id = 0; source_id < world; ++source_id) {
        auto& source = ranks[source_id];
        if (!source.host->outgoing || !source.staging) continue;
        for (Word target_id = 0; target_id < world; ++target_id) {
            const Word count = source.host_counts[target_id];
            if (!count || topology.direct[target_id][source_id]) continue;
            if (!pending[source_id]) source.select();
            pending[source_id] = true;
            const Word offset = source.host_offsets[target_id];
            TOPSPIN_CUDA(cudaMemcpyAsync(source.staging + offset, source.packed + offset,
                                        size_t(count) * sizeof(Id), cudaMemcpyDeviceToHost, source.stream));
        }
    }
    for (Word source_id = 0; source_id < world; ++source_id) {
        if (!pending[source_id]) continue;
        ranks[source_id].select();
        ranks[source_id].sync();
    }

    pending.fill(false);
    for (Word target_id = 0; target_id < world; ++target_id) {
        auto& target = ranks[target_id];
        for (Word source_id = 0; source_id < world; ++source_id) {
            const auto& source = ranks[source_id];
            if (!source.host->outgoing) continue;
            const Word count = source.host_counts[target_id];
            if (!count) continue;
            if (!pending[target_id]) target.select();
            pending[target_id] = true;
            const Word offset = source.host_offsets[target_id];
            const size_t bytes = size_t(count) * sizeof(Id);
            if (topology.direct[target_id][source_id]) {
                TOPSPIN_CUDA(cudaMemcpyPeerAsync(target.receive, target.device, source.packed + offset,
                                                 source.device, bytes, target.stream));
            } else {
                TOPSPIN_CUDA(cudaMemcpyAsync(target.receive, source.staging + offset, bytes,
                                            cudaMemcpyHostToDevice, target.stream));
            }
            // This stream owns its single RX slot until the consumer completes.
            receive<N, Sparse, layout, TwoBit><<<grid(count), block_size, 0, target.stream>>>(
                target.owner(), target.receive, count);
            TOPSPIN_CUDA(cudaGetLastError());
            result.sent_bytes += bytes;
            peer_bytes[source_id][target_id] += bytes;
            ++result.sent_messages;
        }
    }
    // A source's packed slot can be read from more than one device.
    for (Word target_id = 0; target_id < world; ++target_id) {
        if (!pending[target_id]) continue;
        ranks[target_id].select();
        ranks[target_id].sync();
    }
}

template<int N, bool Sparse, Layout layout, bool TwoBit>
void traverse(std::vector<Rank<N, layout, TwoBit>>& ranks, const Request& request,
              const PeerTopology& topology,
              uint64_t* layers, Word layer_capacity, MgbfsTopspinResultV1& result) {
    constexpr Word phases = phase_count<N, layout>;
    constexpr bool packed_colors = TwoBit;
    using Index = Ring<N, layout>;
    const uint64_t domain = uint64_t(request.rings) * phases;
    const Word devices = request.device_count;
    for (Word r = 0; r < devices; ++r) ranks[r].template reset<Sparse>(request.root_id);
    for (Word r = 0; r < devices; ++r) {
        ranks[r].select();
        ranks[r].sync();
    }
    const auto start = Clock::now();
    uint64_t extraction_ns = 0;
    [[maybe_unused]] Word previous_layer_records = 0;
    Word candidate_penultimate = UINT32_MAX;
    Word candidate_depth = UINT32_MAX;
    auto snapshot = [&](uint64_t* output, bool captured = false) {
        const auto begin = Clock::now();
        for (Word r = 0; r < devices; ++r) {
            if constexpr (TwoBit) {
                if (captured) ranks[r].write_captured_ids(output);
                else ranks[r].template write_ids<Sparse>(output);
            } else {
                ranks[r].template write_ids<Sparse>(output);
            }
            output += ranks[r].states;
        }
        extraction_ns += elapsed(begin);
    };

    result.terminal_count = result.penultimate_count = UINT32_MAX;
    if constexpr (!Sparse) {
        for (Word r = 0; r < devices; ++r) result.frontier_peak_bytes +=
            (TwoBit ? 1 : 2) * ranks[r].bitmap_words * sizeof(Word);
    }
    auto cancelled = [&] { return request.cancel && request.cancel(request.context); };
    auto finish = [&](uint64_t states, Word depth, bool terminal_ready = false) {
        if (candidate_penultimate != UINT32_MAX && candidate_depth + 1 == depth)
            result.penultimate_count = candidate_penultimate;
        if (states <= request.terminal_capacity) {
            if (!terminal_ready) snapshot(request.terminal_ids);
            result.terminal_count = Word(states);
        }
    };

    while (true) {
        uint64_t states = 0;
        Word records = 0;
        Index work = 0;
        for (Word r = 0; r < devices; ++r) {
            states += ranks[r].states;
            records += ranks[r].records;
            work = std::max(work, ranks[r].template work<Sparse>());
        }
        if (!states || result.states + states > domain)
            throw std::runtime_error("TopSpin visited cardinality disagrees with the exact rank domain");
        if constexpr (Sparse) {
            result.frontier_peak_bytes = std::max<uint64_t>(result.frontier_peak_bytes,
                (uint64_t(previous_layer_records) + records) * sizeof(Record<N, layout>));
        }
        if (result.layer_count == layer_capacity) {
            result.status = MGBFS_TOPSPIN_LAYER_CAPACITY;
            break;
        }
        const Word depth = result.layer_count;
        layers[depth] = states;
        if (request.committed_ns) request.committed_ns[depth] = elapsed(start) - extraction_ns;
        result.states += states;
        // The cancellation callback can read only a complete prefix.
        result.layer_count = depth + 1;

        if (result.states == domain) {
            finish(states, depth);
            break;
        }
        if ((layout == Layout::dihedral || request.stop_at_commit) &&
            result.layer_count == layer_capacity) {
            result.status = MGBFS_TOPSPIN_LAYER_CAPACITY;
            break;
        }
        if (cancelled()) {
            result.status = MGBFS_TOPSPIN_CANCELLED;
            break;
        }
        const bool capture_current = packed_colors && request.terminal_capacity &&
            states <= request.terminal_capacity;
        const bool keep_current = !packed_colors && states <= request.terminal_capacity &&
            (domain - result.states <= request.terminal_capacity || (depth && states < layers[depth - 1]));
        if (keep_current) {
            // Expansion retires the current color in a two-bit arena.
            snapshot(request.terminal_ids);
        }
        for (Word r = 0; r < devices; ++r) ranks[r].template begin_layer<Sparse>();
        const Word tile = request.active_tile_width ? request.active_tile_width :
            (devices == 1
                ? Word(std::min<Index>(work, Rank<N, layout, TwoBit>::wide ? transport_capacity : UINT32_MAX))
                : request.slot_capacity / (phases * request.edges_per_state()));
        auto expand_range = [&](Index offset, Word width, const Word* counts = nullptr, bool wider = false) {
            for (Word r = 0; r < devices; ++r) {
                ranks[r].use_wide = wider;
                ranks[r].template expand_tile<Sparse>(offset, !counts || counts[r] ? width : 0, request);
            }
            if (devices == 2) exchange_tiles<N, Sparse, layout, TwoBit>(ranks, topology.two_direct, result);
            if (devices > 2) exchange_many<N, Sparse, layout, TwoBit>(ranks, topology, result);
        };
        if (request.active_tile_width) {
            // The device count pass replaces per-window discovery of empty
            // work. A counted phase can emit at most one ID per external move.
            if constexpr (!packed_colors) {
                for (auto& rank : ranks) rank.count_current_tiles(tile);
                for (auto& rank : ranks) {
                    if (!rank.states) continue;
                    rank.select();
                    rank.sync();
                }
            }
            const Word edges = request.edges_per_state();
            const Word state_limit = request.slot_capacity / edges;
            const Word group_limit = std::min(active_tile_group_limit, UINT32_MAX / (tile * phases * edges));
            const Word tiles = Word(tiles_for(work, tile));
            auto read_tile = [&](Word index, std::array<Word, max_devices>& counts) {
                bool active = false;
                for (Word r = 0; r < devices; ++r) {
                    counts[r] = ranks[r].active_at(index);
                    active |= counts[r] != 0;
                }
                return active;
            };
            auto fits = [&](const auto& current, const auto& addition) {
                for (Word r = 0; r < devices; ++r)
                    if (addition[r] > state_limit - current[r]) return false;
                return true;
            };
            std::array<Word, max_devices> counts{}, addition{};
            for (Word first = 0, next = 0; first < tiles; first = next) {
                next = first + 1;
                if (!read_tile(first, counts)) continue;
                if (cancelled()) {
                    result.status = MGBFS_TOPSPIN_CANCELLED;
                    break;
                }
                while (next < tiles && next - first < group_limit &&
                       read_tile(next, addition) && fits(counts, addition)) {
                    for (Word r = 0; r < devices; ++r) counts[r] += addition[r];
                    ++next;
                }
                expand_range(Index(uint64_t(first) * tile), (next - first) * tile, counts.data());
            }
        } else {
            launch::TileChoice choice;
            uint64_t full = devices > 1 && tile ? uint64_t(work) / tile : 0;
            if (full) {
                for (auto& rank : ranks)
                    full = std::min(full, uint64_t(rank.template work<Sparse>()) / tile);
            }
            uint64_t index = 0;
            for (Index offset = 0; offset < work; offset += tile, ++index) {
                if (offset && cancelled()) {
                    result.status = MGBFS_TOPSPIN_CANCELLED;
                    break;
                }
                // First tile includes resource discovery and layer setup.
                // Every compared tile then crosses the existing exchange fence.
                if (!index || index >= full) {
                    expand_range(offset, tile);
                    if (!index && full && std::none_of(ranks.begin(), ranks.end(),
                            [](const auto& rank) { return rank.distinct_widths; }))
                        full = 0;
                } else if (choice.measure(full - index)) {
                    const auto review = Clock::now();
                    const auto bytes = result.sent_bytes;
                    const auto messages = result.sent_messages;
                    const bool wider = choice.wider();
                    const auto begin = Clock::now();
                    expand_range(offset, tile, nullptr, wider);
                    const auto duration = elapsed(begin);
                    const auto total = elapsed(review);
                    ++width_stats.sampled;
                    choice.observe({duration, result.sent_bytes - bytes, result.sent_messages - messages},
                                   full - index - 1, total - duration);
                    if (choice.seen == launch::TileChoice::support + launch::TileChoice::trial) {
                        ++width_stats.comparisons;
                        width_stats.promoted += choice.promote;
                    }
                } else {
                    if (choice.promote) ++width_stats.deployed;
                    expand_range(offset, tile, nullptr, choice.wider());
                }
            }
        }
        if (result.status != MGBFS_TOPSPIN_COMPLETE) break;

        // Seal the stored next frontier before the existing boundary read.
        const Word seal_blocks = Word(std::min<uint64_t>(
            (states + block_size - 1) / block_size, seal_block_limit));
        for (Word r = 0; r < devices; ++r) {
            ranks[r].template seal_next<Sparse>(seal_blocks, capture_current);
            ranks[r].collect_counts();
        }
        for (Word r = 0; r < devices; ++r) {
            auto& rank = ranks[r];
            rank.select();
            rank.sync();
            if (rank.host->overflow & 2)
                throw std::runtime_error("TopSpin candidate outside its transport or owner bounds");
            if (rank.host->overflow & 1) result.status = MGBFS_TOPSPIN_RING_CAPACITY;
            if (rank.host->overflow & 4) {
                if constexpr (Sparse)
                    throw std::runtime_error("TopSpin sparse frontier has an invalid or repeated ring record");
                else if constexpr (packed_colors)
                    throw std::runtime_error("TopSpin colored arena contains invalid fields or terminal IDs");
                else
                    throw std::runtime_error("TopSpin bitmap frontier has nonzero padding or overlaps visited");
            }
        }
        if (result.status != MGBFS_TOPSPIN_COMPLETE) break;
        uint64_t next_states = 0;
        for (Word r = 0; r < devices; ++r) {
            auto& rank = ranks[r];
            if constexpr (packed_colors) {
                const auto sealed = rank.host->sealed_states;
                if (rank.host->visited_population != rank.committed_visited + sealed)
                    throw std::runtime_error("TopSpin colored visited population differs from the committed prefix");
                if (sealed != rank.host->states) {
                    std::fprintf(stderr, "TOPSPIN_COLOR_AUDIT depth=%u rank=%u counted=%llu sealed=%llu\n",
                        depth, r, rank.host->states, sealed);
                }
                next_states += sealed;
            } else if constexpr (!TwoBit) {
                const auto sealed = rank.host->sealed_states;
                const auto counted = rank.host->states;
                if (sealed != counted) {
                    const uint64_t physical = rank.verify_physical_visited();
                    const bool proved = physical == rank.committed_visited + sealed;
                    std::fprintf(stderr,
                        "TOPSPIN_SEAL_AUDIT depth=%u rank=%u counted=%llu sealed=%llu "
                        "visited=%llu previously_visited=%llu accounting_only=%u\n",
                        depth, r, counted, sealed, static_cast<unsigned long long>(physical),
                        static_cast<unsigned long long>(rank.committed_visited), Word(proved));
                    if (!proved)
                        throw std::runtime_error("TopSpin stored frontier differs from admitted visited states");
                }
                next_states += sealed;
            } else {
                next_states += rank.host->states;
            }
        }
        if (!next_states) {
            if constexpr (layout == Layout::alternating_even) {
                throw std::runtime_error("TopSpin arena exhausted before certified orbit size");
            }
            // L and R reach every phase of each visited distinct-token ring.
            if (result.states % phases)
                throw std::runtime_error("TopSpin exhausted with an incomplete rotation orbit");
            if (capture_current) snapshot(request.terminal_ids, true);
            finish(states, depth, keep_current || capture_current);
            break;
        }

        if (keep_current || capture_current) {
            if (capture_current) snapshot(request.penultimate_ids, true);
            else std::copy_n(request.terminal_ids, states, request.penultimate_ids);
            candidate_penultimate = Word(states);
            candidate_depth = depth;
        }

        previous_layer_records = records;
        for (Word r = 0; r < devices; ++r) {
            ranks[r].select();
            ranks[r].template commit<Sparse>();
        }
    }
    for (Word r = 0; r < devices; ++r) {
        ranks[r].select();
        ranks[r].sync();
    }
    result.wall_ns = elapsed(start) - extraction_ns;
}

template<int N, bool Sparse, Layout layout, bool TwoBit = false>
void run(Request request, uint64_t* layers, Word layer_capacity, MgbfsTopspinResultV1& result) {
    constexpr Word phases = phase_count<N, layout>;
    const auto original = PreviousDevice{};
    if constexpr (!Sparse) {
        // V2 retains its original (18,9) admission floor. V3 admits the
        // actual layout and can shrink the bounded slots for every Dense mode.
        if (request.allocated_by_rank || N == 18) {
            constexpr uint64_t guard = 64ull << 20;
            const Word edges = request.edges_per_state();
            const Word minimum = request.allocated_by_rank ? phases * edges : 1u << 20;
            for (Word rank = 0; rank < request.device_count; ++rank) {
                const auto [begin, end] = rank_bounds(rank, request);
                const uint64_t local = uint64_t(end - begin) * phases;
                const uint64_t remote = uint64_t(request.rings - (end - begin)) * phases;
                const Word field_bits = TwoBit ? request.field_bits : 1u;
                const uint64_t words = tiles_for(local, word_bits / field_bits);
                const uint64_t fixed = (TwoBit ? 1 : 3) * words * sizeof(Word) + sizeof(Counters)
                    + std::min<uint64_t>(request.terminal_capacity, local) * sizeof(uint64_t)
                    + ((local && request.device_count > 2) ? sizeof(RouteDirectory) : 0)
                    + (request.conjugate_groups ? sizeof(phase_groups::Groups) : 0);
                const auto need = [&](Word slot) {
                    const uint64_t send = request.device_count > 1 ? std::min<uint64_t>(local * edges, slot) : 0;
                    const uint64_t recv = request.device_count > 1 && local ? std::min<uint64_t>(remote * edges, slot) : 0;
                    return fixed + guard + (send * (request.device_count > 2 ? 2 : 1) + recv)
                        * sizeof(Identity<N, layout>);
                };
                TOPSPIN_CUDA(cudaSetDevice(request.devices[rank]));
                TOPSPIN_CUDA(cudaFree(nullptr));
                size_t free = 0, total = 0;
                TOPSPIN_CUDA(cudaMemGetInfo(&free, &total));
                const uint64_t minimum_free = need(minimum);
                if (free < minimum_free)
                    throw std::runtime_error("TOPSPIN_DENSE_RANK_ADMISSION: device "
                        + std::to_string(request.devices[rank]) + " has " + std::to_string(free)
                        + " bytes free after context initialization; requires at least "
                        + std::to_string(minimum_free) + " bytes including storage, exchange and guard");
                while (need(request.slot_capacity) > free)
                    request.slot_capacity = std::max(minimum, request.slot_capacity / 2);
            }
        }
    }
    const auto topology = peer_topology(request);
    const auto staged_slots = std::count(topology.staging.begin(), topology.staging.end(), true);
    if (staged_slots) {
        // A staged source owns one reusable payload slot regardless of its
        // peer count. Cap aggregate page-locked payload before allocating it.
        const auto per_source = pinned_payload_limit / (staged_slots * sizeof(Identity<N, layout>));
        if (per_source < phases * request.edges_per_state())
            throw std::runtime_error("TOPSPIN_PINNED_TRANSPORT_ADMISSION: insufficient staging for one ring");
        request.slot_capacity = Word(std::min<uint64_t>(request.slot_capacity, per_source));
    }
    if constexpr (layout == Layout::dihedral) {
        if (request.device_count > 1) {
            Word tile = request.slot_capacity / (phases * request.edges_per_state());
            if constexpr (TwoBit) {
                // Independently sealing each tile requires its boundary to
                // align with the physical arena words it will retire.
                const Word alignment = (word_bits / request.field_bits) / std::gcd(word_bits / request.field_bits, phases);
                tile -= tile % alignment;
            }
            bool fits = tile != 0;
            for (Word r = 0; fits && r < request.device_count; ++r) {
                const auto [begin, end] = rank_bounds(r, request);
                fits = tiles_for(end - begin, tile) <= active_tile_limit;
            }
            // Device counters use at most 1 MiB of the existing 64 MiB guard.
            // If small slots would exceed it, retain the original traversal.
            if (fits) request.active_tile_width = tile;
        }
    }
    std::vector<Rank<N, layout, TwoBit>> ranks(request.device_count);
    const DrainRanks<N, layout, TwoBit> drain{ranks};
    for (Word r = 0; r < request.device_count; ++r)
        ranks[r].template init<Sparse>(r, request, topology.staging[r]);
    if (request.warmups) {
        Request warm = request;
        warm.cancel = nullptr;
        warm.committed_ns = nullptr;
        warm.stop_at_commit = false;
        warm.terminal_capacity = 0;
        const auto start = Clock::now();
        for (Word iteration = 0; iteration < request.warmups; ++iteration) {
            MgbfsTopspinResultV1 ignored{};
            std::array<uint64_t, 256> warm_layers{};
            traverse<N, Sparse, layout, TwoBit>(
                ranks, warm, topology, warm_layers.data(), warm_layers.size(), ignored);
        }
        result.warmup_ns = elapsed(start);
    }
    width_stats = {};
    peer_world = request.device_count;
    for (Word i = 0; i < peer_world; ++i)
        for (Word j = 0; j < peer_world; ++j) peer_bytes[i][j] = 0;
    traverse<N, Sparse, layout, TwoBit>(ranks, request, topology, layers, layer_capacity, result);
    for (Word r = 0; r < request.device_count; ++r) {
        ranks[r].sample();
        if (r < 2) {
            result.allocated_bytes[r] = ranks[r].allocated;
            result.sampled_used_bytes[r] = ranks[r].sampled;
        }
        if (request.allocated_by_rank) {
            request.allocated_by_rank[r] = ranks[r].allocated;
            request.sampled_by_rank[r] = ranks[r].sampled;
        }
    }
}

template<int N, Layout layout>
void dispatch_mode(Word mode, Request request, uint64_t* layers, Word capacity,
                   MgbfsTopspinResultV1& result) {
    static_assert(ring_count<N, layout> <= UINT32_MAX);
    request.rings = ring_count<N, layout>;
    if constexpr (layout == Layout::orientation) {
        if (N <= 2 || request.k == 1) request.rings = 1;
    }
    if (mode == MGBFS_TOPSPIN_RING) run<N, true, layout>(request, layers, capacity, result);
    else if (request.field_bits > 1) run<N, false, layout, true>(request, layers, capacity, result);
    else run<N, false, layout>(request, layers, capacity, result);
}

template<int N>
void dispatch(Word mode, const Request& request, uint64_t* layers, Word capacity,
              MgbfsTopspinResultV1& result) {
    if (request.k == 1 || request.k + 1 >= N)
        return dispatch_mode<N, Layout::orientation>(mode, request, layers, capacity, result);
    if constexpr (N >= 4 && N % 2 == 0) {
        if (request.k % 2 == 1)
            return dispatch_mode<N, Layout::alternating>(mode, request, layers, capacity, result);
    } else if constexpr (N >= 5 && N <= 13) {
        if ((request.k / 2) % 2 == 0)
            return dispatch_mode<N, Layout::even>(mode, request, layers, capacity, result);
    }
    if constexpr (N >= 4 && N <= 13) {
        return dispatch_mode<N, Layout::permutations>(mode, request, layers, capacity, result);
    }
    throw std::invalid_argument("TopSpin factorial rank domain is unsupported beyond n=13");
}

constexpr bool parity_ring_fits(Word n) {
    uint64_t rings = 1;
    for (Word i = 2; i <= n / 2; ++i) {
        if (i > 2) rings *= i;
        if (i > 2 && i < n / 2) rings *= i;
        if (rings > UINT32_MAX) return false;
    }
    return true;
}

constexpr bool parity_arena_supported(Word n, Word k) {
    // The two colour classes have odd length. A reversal of 8m+1
    // positions acts by an even permutation in each. Beyond half=9
    // the two alternating factorials overflow the ring index.
    return n % 4 == 2 && k > 1 && k < n - 1 && k % 8 == 1 && parity_ring_fits(n);
}

constexpr bool has_parity_action(Word n) {
    for (Word k = 2; k < n - 1; ++k)
        if (parity_arena_supported(n, k)) return true;
    return false;
}

template<int N, bool TwoBit>
void dispatch_parity_dense(Request request, uint64_t* layers, Word capacity,
                           MgbfsTopspinResultV1& result) {
    constexpr auto layout = Layout::alternating_even;
    static_assert(ring_count<N, layout> <= UINT32_MAX);
    request.rings = ring_count<N, layout>;
    run<N, false, layout, TwoBit>(request, layers, capacity, result);
}

template<int N = 2>
void dispatch_parity(Word n, bool two_bit, Request request, uint64_t* layers, Word capacity,
                     MgbfsTopspinResultV1& result) {
    if constexpr (has_parity_action(N)) {
        if (n == N) {
            if (two_bit) dispatch_parity_dense<N, true>(request, layers, capacity, result);
            else dispatch_parity_dense<N, false>(request, layers, capacity, result);
            return;
        }
    }
    if constexpr (parity_ring_fits(N + 4))
        dispatch_parity<N + 4>(n, two_bit, request, layers, capacity, result);
    else
        throw std::invalid_argument("unsupported TopSpin parity ring width");
}

template<int N>
uint64_t prepare_dihedral_blocks(Request& request) {
    auto& blocks = request.blocks;
    const Word stride = blocks.stride;
    const Word* start = request.block_start;
    if (!start || stride < 2 || stride >= N || N % stride || !request.rotation->count)
        throw std::invalid_argument("Invalid dihedral block stride");
    // A move must take entire classes to classes, inducing only a shift
    // or a reflection on them. The built-in dihedral steps do so already.
    for (Word m = 0; m < request.rotation->count; ++m) {
        const auto* row = request.rotation->move[m];
        bool forward = true, backward = true;
        for (Word i = 0; i < N; ++i) {
            forward &= row[i] % stride == (row[0] + i) % stride;
            backward &= row[i] % stride == (row[0] + N - i) % stride;
        }
        if (!forward && !backward) throw std::invalid_argument("Non-dihedral block action");
    }
    Word first = 0, second = 0;
    Word multiplicity[N]{};
    for (Word i = 0; i < N; ++i) {
        if (start[i] >= N) throw std::invalid_argument("Invalid block token");
        ++multiplicity[start[i]];
        if (!start[i]) first = i;
        if (start[i] == 1) second = i;
    }
    if (multiplicity[0] != 1 || multiplicity[1] != 1)
        throw std::invalid_argument("Block anchors must be unique");
    const Word distance = (N + second - first) % N;
    const Word residue = distance % stride;
    const bool symmetric = 2 * residue % stride == 0;
    if (symmetric && N % 2 == 0 && (N / 2) % stride == residue)
        throw std::invalid_argument("Block anchors can become antipodal");
    DihedralTokens<N> packed;
    uint8_t identity[N];
    for (Word i = 0; i < N; ++i) {
        identity[i] = uint8_t(i);
        const Word token = start[(first + i) % N];
        packed.set(i, token);
        if (token >= 2) blocks.counts[i % stride] += uint64_t{1} << dihedral_label_shift(token);
    }
    Word choices = 0;
    for (Word i = 1; i < N; ++i) {
        if (i % stride != residue || (symmetric && 2*i >= N)) continue;
        blocks.distances |= 1u << i;
        ++choices;
    }
    for (Word b = 0; b < stride; ++b) {
        if (symmetric && blocks.counts[b] != blocks.counts[(stride - b) % stride])
            throw std::invalid_argument("Ambiguous block orientation");
        Word radix = Word(factorial(N / stride - (b == 0) - (b == residue)));
        for (Word t = 2; t < N; ++t) radix /= Word(factorial(dihedral_label_count(blocks.counts[b], t)));
        blocks.radix[b] = radix;
        blocks.size *= radix;
    }
    request.root_id = block_destination<N>(packed, first, distance, identity, identity, blocks);
    return choices * blocks.size;
}

template<int N>
void dispatch_dihedral(Request request, uint64_t* layers, Word capacity,
                       MgbfsTopspinResultV1& result) {
    constexpr uint64_t rings = ring_count<N, Layout::dihedral>;
    static_assert(rings <= UINT64_MAX / max_devices);
    static_assert(factorial(N) <= UINT64_MAX / rotation_off_ring_limit);
    const auto multiset = request.multiset.suffix_count;
    const auto ambient_rings = request.blocks.stride ? prepare_dihedral_blocks<N>(request)
                               : multiset ? (N - 1) * multiset / 2 : rings;
    request.rings = request.rotation->count ? ambient_rings : 1;
    if (request.owner_ends) {
        bool uniform = true;
        uint64_t previous = 0;
        for (Word rank = 0; rank < request.device_count; ++rank) {
            const uint64_t end = request.owner_ends[rank];
            if (end < previous || end > request.rings)
                throw std::invalid_argument("TOPSPIN_OWNER_INTERVALS: invalid orbit boundary");
            uniform &= end == (rank + 1) * request.rings / request.device_count;
            previous = end;
        }
        if (previous != request.rings)
            throw std::invalid_argument("TOPSPIN_OWNER_INTERVALS: owner intervals do not cover the domain");
        if (!uniform) std::copy_n(request.owner_ends, request.device_count, request.owner_intervals.ends);
    }
    const uint64_t terminal_base = request.rotation->count ? 0 : request.root_id / (2 * N) * (2 * N);
    request.root_id -= terminal_base;
    if (request.field_bits > 1) run<N, false, Layout::dihedral, true>(request, layers, capacity, result);
    else run<N, false, Layout::dihedral>(request, layers, capacity, result);
    // A graph with no off-orbit edge allocates only the root ring. Report its
    // IDs in the same canonical coordinates as in the ambient domain.
    if (terminal_base) {
        if (result.penultimate_count != UINT32_MAX) {
            for (Word i = 0; i < result.penultimate_count; ++i) request.penultimate_ids[i] += terminal_base;
        }
        if (result.terminal_count != UINT32_MAX) {
            for (Word i = 0; i < result.terminal_count; ++i) request.terminal_ids[i] += terminal_base;
        }
    }
}

template<int N>
void dispatch_rotations(Request request, bool even, bool dihedral, uint64_t* layers, Word capacity,
                        MgbfsTopspinResultV1& result) {
    if (dihedral) return dispatch_dihedral<N>(request, layers, capacity, result);
    if (!request.rotation->count) {
        return dispatch_mode<N, Layout::orientation>(MGBFS_TOPSPIN_DENSE, request, layers, capacity, result);
    }
    if constexpr (N % 2 == 1) {
        if (even)
            return dispatch_mode<N, Layout::even>(MGBFS_TOPSPIN_DENSE, request, layers, capacity, result);
    }
    dispatch_mode<N, Layout::permutations>(MGBFS_TOPSPIN_DENSE, request, layers, capacity, result);
}

bool parse_rotations(Word n, const Word* permutations, Word move_count, RotationMoves& moves,
                     bool dihedral) {
    if (n < 3 || n > (dihedral ? dihedral_degree_limit : rotation_degree_limit) || !move_count ||
        move_count > (dihedral ? 2 * n : n) + rotation_off_ring_limit)
        throw std::invalid_argument("invalid rotation traversal action dimensions");
    bool even = true;
    const char* compiled_steps = std::getenv("MGBFS_ORBIT_DIRECT_STEPS");
    const bool direct = !compiled_steps || compiled_steps[0] != '0';
    for (Word move = 0; move < move_count; ++move) {
        const Word* row = permutations + move * n;
        Word used = 0, parity = 0;
        bool shift = true, reflection = dihedral;
        for (Word i = 0; i < n; ++i) {
            const Word source = row[i];
            if (source >= n || (used & (1u << source)))
                throw std::invalid_argument("rotation action is not a permutation");
            for (Word j = 0; j < i; ++j) parity ^= Word(row[j] > source);
            used |= 1u << source;
            shift &= source == (i + row[0]) % n;
            reflection &= source == (n + row[0] - i) % n;
        }
        even &= !parity;
        if (shift) {
            if (row[0]) moves.shifts |= 1u << row[0];
            continue;
        }
        if (reflection) {
            moves.reflections |= 1u << row[0];
            continue;
        }
        if (moves.count == rotation_off_ring_limit)
            throw std::invalid_argument("rotation off-ring action limit exceeded");
        for (Word i = 0; i < n; ++i) {
            moves.move[moves.count][i] = uint8_t(row[i]);
            moves.inverse[moves.count][row[i]] = uint8_t(i);
        }
        if (direct) {
            Word changed = 0, first = n, last = n;
            for (Word i = 0; i < n; ++i) {
                if (row[i] == i) continue;
                if (changed++ == 0) first = i;
                last = i;
            }
            if (changed == 2) {
                if (last == first + 1) moves.adjacent[moves.count] = uint8_t(first + 1);
                else if (first == 0 && last == n - 1) moves.adjacent[moves.count] = uint8_t(n);
            }
        }
        ++moves.count;
    }
    if (dihedral) {
        Word step = n, first_reflection = n;
        for (Word offset = 0; offset < n; ++offset) {
            if (moves.shifts & (1u << offset)) step = std::gcd(step, offset);
            if (!(moves.reflections & (1u << offset))) continue;
            if (first_reflection == n) first_reflection = offset;
            else step = std::gcd(step, offset - first_reflection);
        }
        if (first_reflection == n || step != 1)
            throw std::invalid_argument("local actions do not generate the dihedral orbit");
    } else if (!(moves.shifts & 2)) {
        throw std::invalid_argument("rotation traversal requires an explicit unit cycle");
    }
    return even;
}

void parse_dihedral_multiset(Word n, const Word* start, Request& request) {
    if (n < 5 || n > dihedral_degree_limit)
        throw std::invalid_argument("dihedral multiset traversal outside codec bounds");
    std::array<Word, dihedral_degree_limit> counts{};
    Word anchor = 0, second = 0, labels = 0;
    for (Word i = 0; i < n; ++i) {
        const Word token = start[i];
        if (token >= n) throw std::invalid_argument("dihedral multiset start has an invalid token");
        ++counts[token];
        labels = std::max(labels, token + 1);
        if (token == 0) anchor = i;
        if (token == 1) second = i;
    }
    if (counts[0] != 1 || counts[1] != 1 || (n % 2 == 0 && counts[2] != 1) || labels == n ||
        std::find(counts.begin(), counts.begin() + labels, 0u) != counts.begin() + labels)
        throw std::invalid_argument("dihedral multiset labels require free singleton anchors and contiguous ordinals");
    auto& multiset = request.multiset;
    multiset.suffix_count = factorial(n - 2);
    for (Word token = 2; token < labels; ++token) {
        multiset.counts |= uint64_t{counts[token]} << dihedral_label_shift(token);
        multiset.suffix_count /= factorial(counts[token]);
    }
    const Word separation = (n + second - anchor) % n;
    const bool opposite = 2 * separation == n;
    const Word third = opposite ? (n + Word(std::find(start, start + n, 2u) - start) - anchor) % n : 0;
    const bool reversed = separation > n / 2 || third > n / 2;
    const Word distance = reversed ? n - separation : separation;
    auto remaining_counts = multiset.counts;
    auto completions = multiset.suffix_count;
    uint64_t rank = 0;
    Word remaining = n - 2;
    if (opposite) {
        completions /= remaining--;
        --remaining_counts;  // token 2 occupies the low nibble
        rank = (std::min(third, n - third) - 1) * completions;
    }
    for (Word i = 1; i < n; ++i) {
        if (i == distance) continue;
        const Word position = (anchor + (reversed ? n - i : i)) % n;
        if (opposite && start[position] == 2) continue;
        dihedral_rank_digit(start[position], remaining--, remaining_counts, completions, rank);
    }
    request.root_id = ((distance - 1) * multiset.suffix_count + rank) * (2 * n)
                    + anchor + (reversed ? n : 0);
}

} // namespace
} // namespace mgbfs::topspin

static uint32_t packed_field_bits(uint32_t mode) {
    switch (mode) {
        case MGBFS_TOPSPIN_DIHEDRAL_TWO_BIT: return 2;
        case MGBFS_ORBIT_PACKED_THREE_BIT: return 3;
        case MGBFS_TOPSPIN_DIHEDRAL_FOUR_BIT: return 4;
        case MGBFS_ORBIT_PACKED_FIVE_BIT: return 5;
        case MGBFS_ORBIT_PACKED_SIX_BIT: return 6;
        case MGBFS_ORBIT_PACKED_SEVEN_BIT: return 7;
        case MGBFS_TOPSPIN_DIHEDRAL_EIGHT_BIT: return 8;
        default: return 1;
    }
}

extern "C" uint32_t mgbfs_orbit_peer_bytes_v1(uint64_t* out, uint32_t world) {
    using namespace mgbfs::topspin;
    if (!out || !world || world != peer_world) return 0;
    for (Word i = 0; i < world; ++i)
        for (Word j = 0; j < world; ++j) out[i * world + j] = peer_bytes[i][j];
    return world;
}

extern "C" void mgbfs_orbit_width_stats_v1(uint64_t out[4]) {
    const auto& stats = mgbfs::topspin::width_stats;
    out[0] = stats.sampled;
    out[1] = stats.comparisons;
    out[2] = stats.promoted;
    out[3] = stats.deployed;
}

extern "C" uint32_t mgbfs_orbit_packed_modes_v1(void) {
    return MGBFS_TOPSPIN_DIHEDRAL_TWO_BIT | MGBFS_TOPSPIN_DIHEDRAL_FOUR_BIT |
        MGBFS_TOPSPIN_DIHEDRAL_EIGHT_BIT | MGBFS_ORBIT_PACKED_THREE_BIT |
        MGBFS_ORBIT_PACKED_FIVE_BIT | MGBFS_ORBIT_PACKED_SIX_BIT | MGBFS_ORBIT_PACKED_SEVEN_BIT;
}

extern "C" uint32_t mgbfs_topspin_arena_modes_v1(void) {
    return MGBFS_TOPSPIN_PARITY_COMPRESSED | MGBFS_TOPSPIN_PARITY_TWO_BIT | mgbfs_orbit_packed_modes_v1();
}

extern "C" uint32_t mgbfs_topspin_max_devices_v3(void) {
    return mgbfs::topspin::max_devices;
}

extern "C" uint32_t mgbfs_dihedral_antipodal_v1(void) { return 1; }
extern "C" uint32_t mgbfs_dihedral_adjacent_rank_v1(void) { return 1; }
extern "C" uint32_t mgbfs_dihedral_multiset_adjacent_rank_v1(void) { return 1; }
extern "C" uint32_t mgbfs_dihedral_conjugate_batch_v1(void) { return 1; }
extern "C" void mgbfs_dihedral_conjugate_groups_stats_v1(uint32_t out[2]) {
    out[0]=mgbfs::topspin::conjugate_pairs;
    out[1]=mgbfs::topspin::conjugate_unique;
}

extern "C" uint32_t mgbfs_dihedral_max_degree_v1(void) {
    return mgbfs::topspin::dihedral_degree_limit;
}

static int traverse_native(
    uint32_t n, uint32_t k, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity, uint64_t* layers, uint32_t layer_capacity,
    uint64_t* penultimate_ids, uint64_t* terminal_ids, uint32_t terminal_capacity,
    MgbfsTopspinResultV1* result, int (*cancel)(void*), void* context, char* error, size_t error_capacity,
    uint64_t* allocated_by_rank, uint64_t* sampled_by_rank, uint32_t metric_capacity, bool modern,
    const uint32_t* permutations = nullptr, uint32_t move_count = 0, bool dihedral = false,
    const uint32_t* multiset_start = nullptr, const uint64_t* owner_ends = nullptr,
    uint64_t* committed_ns = nullptr, uint32_t block_stride = 0,
    MgbfsOrbitRankV1* rank_storage = nullptr, bool stop_at_commit = false) {
    using namespace mgbfs::topspin;
    conjugate_pairs=conjugate_unique=0;
    if (error && error_capacity) error[0] = '\0';
    try {
        if (result) *result = {};
        const bool two_bit = mode == MGBFS_TOPSPIN_PARITY_TWO_BIT;
        const bool compressed = mode == MGBFS_TOPSPIN_PARITY_COMPRESSED || two_bit;
        const Word field_bits = packed_field_bits(mode);
        const bool colored = field_bits > 1;
        if (!result || !devices || !layers || !layer_capacity || !k || k > n ||
            (!compressed && !colored && mode > MGBFS_TOPSPIN_RING) || device_count < 1 ||
            (mode != MGBFS_TOPSPIN_RING && ring_capacity) ||
            (terminal_capacity && (!penultimate_ids || !terminal_ids)))
            throw std::invalid_argument("invalid TopSpin traversal parameters");
        if (device_count > (modern ? max_devices : 2))
            throw std::invalid_argument("TOPSPIN_DEVICE_CAPACITY: rank count exceeds ABI limit");
        if (modern && (!allocated_by_rank || !sampled_by_rank || metric_capacity < device_count))
            throw std::invalid_argument("invalid TopSpin per-rank telemetry buffers");
        if (compressed && !parity_arena_supported(n, k))
            throw std::invalid_argument("TopSpin parity compression requires two even actions and uint32 rings");
        if (n == 18 && !compressed)
            throw std::invalid_argument("TopSpin(18,9) requires parity-compressed dense");
        if (n == 18 && !modern && device_count != 2)
            throw std::invalid_argument("TOPSPIN_DEVICE_CAPACITY: TopSpin(18,9) v2 requires two CUDA devices");
        int available = 0;
        TOPSPIN_CUDA(cudaGetDeviceCount(&available));
        for (Word r = 0; r < device_count; ++r) {
            if (devices[r] >= Word(available))
                throw std::invalid_argument("TOPSPIN_DEVICE_CAPACITY: unavailable TopSpin CUDA device");
            if (std::find(devices, devices + r, devices[r]) != devices + r)
                throw std::invalid_argument("TopSpin CUDA ordinals must be distinct");
        }
        Request request{devices, device_count, warmups, ring_capacity, k, 0,
                        penultimate_ids, terminal_ids, terminal_capacity, cancel, context,
                        allocated_by_rank, sampled_by_rank};
        request.owner_ends = owner_ends;
        request.committed_ns = committed_ns;
        request.rank_storage = rank_storage;
        request.stop_at_commit = stop_at_commit;
        request.field_bits = two_bit ? 2 : field_bits;
        if (permutations) {
            RotationMoves rotation;
            const bool even = parse_rotations(n, permutations, move_count, rotation, dihedral);
            request.rotation = &rotation;
            phase_groups::Groups groups;
            const char* grouped=std::getenv("MGBFS_ORBIT_CONJUGATE_BATCH");
            if(dihedral && !block_stride && grouped && grouped[0]=='1' && rotation.count) {
                groups=phase_groups::build(n,rotation.count,rotation.move);
                if(groups.unique<groups.pair_count) {
                    request.conjugate_groups=&groups;
                    conjugate_pairs=groups.pair_count;
                    conjugate_unique=groups.unique;
                }
            }
            if (block_stride) {
                request.blocks.stride = block_stride;
                request.block_start = multiset_start;
            } else if (multiset_start) parse_dihedral_multiset(n, multiset_start, request);
            switch (n) {
                case 3: dispatch_rotations<3>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 4: dispatch_rotations<4>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 5: dispatch_rotations<5>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 6: dispatch_rotations<6>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 7: dispatch_rotations<7>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 8: dispatch_rotations<8>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 9: dispatch_rotations<9>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 10: dispatch_rotations<10>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 11: dispatch_rotations<11>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 12: dispatch_rotations<12>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 13: dispatch_rotations<13>(request, even, dihedral, layers, layer_capacity, *result); break;
                case 14: dispatch_dihedral<14>(request, layers, layer_capacity, *result); break;
                case 15: dispatch_dihedral<15>(request, layers, layer_capacity, *result); break;
                case 16: dispatch_dihedral<16>(request, layers, layer_capacity, *result); break;
                case 17: dispatch_dihedral<17>(request, layers, layer_capacity, *result); break;
            }
            return 0;
        }
        if (compressed) {
            dispatch_parity(n, two_bit, request, layers, layer_capacity, *result);
            return 0;
        }
        switch (n) {
            case 1: dispatch<1>(mode, request, layers, layer_capacity, *result); break;
            case 2: dispatch<2>(mode, request, layers, layer_capacity, *result); break;
            case 3: dispatch<3>(mode, request, layers, layer_capacity, *result); break;
            case 4: dispatch<4>(mode, request, layers, layer_capacity, *result); break;
            case 5: dispatch<5>(mode, request, layers, layer_capacity, *result); break;
            case 6: dispatch<6>(mode, request, layers, layer_capacity, *result); break;
            case 7: dispatch<7>(mode, request, layers, layer_capacity, *result); break;
            case 8: dispatch<8>(mode, request, layers, layer_capacity, *result); break;
            case 9: dispatch<9>(mode, request, layers, layer_capacity, *result); break;
            case 10: dispatch<10>(mode, request, layers, layer_capacity, *result); break;
            case 11: dispatch<11>(mode, request, layers, layer_capacity, *result); break;
            case 12: dispatch<12>(mode, request, layers, layer_capacity, *result); break;
            case 13: dispatch<13>(mode, request, layers, layer_capacity, *result); break;
            case 14: dispatch<14>(mode, request, layers, layer_capacity, *result); break;
            case 15: dispatch<15>(mode, request, layers, layer_capacity, *result); break;
            case 16: dispatch<16>(mode, request, layers, layer_capacity, *result); break;
            default: throw std::invalid_argument("TopSpin native frontier supports 1 <= n <= 16");
        }
        return 0;
    } catch (const std::exception& issue) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "%s", issue.what());
        return 1;
    }
}

extern "C" int mgbfs_topspin_traverse_v2(
    uint32_t n, uint32_t k, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity, uint64_t* layers, uint32_t layer_capacity,
    uint64_t* penultimate_ids, uint64_t* terminal_ids, uint32_t terminal_capacity,
    MgbfsTopspinResultV1* result, int (*cancel)(void*), void* context, char* error, size_t error_capacity) {
    return traverse_native(n, k, mode, devices, device_count, warmups, ring_capacity, layers,
        layer_capacity, penultimate_ids, terminal_ids, terminal_capacity, result, cancel, context,
        error, error_capacity, nullptr, nullptr, 0, false);
}

extern "C" int mgbfs_topspin_traverse_v3(
    uint32_t n, uint32_t k, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity, uint64_t* layers, uint32_t layer_capacity,
    uint64_t* penultimate_ids, uint64_t* terminal_ids, uint32_t terminal_capacity,
    MgbfsTopspinResultV1* result, int (*cancel)(void*), void* context, char* error, size_t error_capacity,
    uint64_t* allocated_by_rank, uint64_t* sampled_by_rank, uint32_t metric_capacity) {
    return traverse_native(n, k, mode, devices, device_count, warmups, ring_capacity, layers,
        layer_capacity, penultimate_ids, terminal_ids, terminal_capacity, result, cancel, context,
        error, error_capacity, allocated_by_rank, sampled_by_rank, metric_capacity, true);
}

extern "C" int mgbfs_orbit_traverse_profile_v1(
    uint32_t n, uint32_t k, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity, uint64_t* layers, uint32_t layer_capacity,
    uint64_t* penultimate_ids, uint64_t* terminal_ids, uint32_t terminal_capacity,
    MgbfsTopspinResultV1* result, int (*cancel)(void*), void* context, char* error, size_t error_capacity,
    uint64_t* allocated_by_rank, uint64_t* sampled_by_rank, uint32_t metric_capacity,
    const uint32_t* permutations, uint32_t move_count, uint32_t dihedral,
    const uint32_t* start_tokens, const uint64_t* owner_ends, uint32_t block_stride,
    uint64_t* committed_ns, MgbfsOrbitRankV1* rank_storage, uint32_t stop_at_commit) {
    if (!committed_ns || !rank_storage || dihedral > 1 || stop_at_commit > 1 ||
        (permutations ? (!move_count || (mode != MGBFS_TOPSPIN_DENSE && packed_field_bits(mode) == 1))
                      : (move_count || dihedral)) ||
        (!dihedral && (start_tokens || owner_ends || block_stride)) || (block_stride && !start_tokens)) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "invalid orbit profile parameters");
        return 1;
    }
    // Explicit permutation moves supply the transformations. The old
    // rotation entrypoints use the unit reversal for this same dispatch.
    return traverse_native(n, permutations ? 1u : k, mode, devices, device_count, warmups,
                           ring_capacity, layers, layer_capacity, penultimate_ids, terminal_ids,
                           terminal_capacity, result, cancel, context, error, error_capacity,
                           allocated_by_rank, sampled_by_rank, metric_capacity, true,
                           permutations, move_count, dihedral != 0, start_tokens, owner_ends,
                           committed_ns, block_stride, rank_storage, stop_at_commit != 0);
}

extern "C" int mgbfs_rotation_traverse_v1(
    uint32_t n, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity, uint64_t* layers, uint32_t layer_capacity,
    uint64_t* penultimate_ids, uint64_t* terminal_ids, uint32_t terminal_capacity,
    MgbfsTopspinResultV1* result, int (*cancel)(void*), void* context, char* error, size_t error_capacity,
    uint64_t* allocated_by_rank, uint64_t* sampled_by_rank, uint32_t metric_capacity,
    const uint32_t* permutations, uint32_t move_count) {
    if (!permutations || (mode != MGBFS_TOPSPIN_DENSE && packed_field_bits(mode) == 1) || !move_count) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "invalid rotation traversal parameters");
        return 1;
    }
    return traverse_native(n, 1, mode, devices, device_count, warmups, ring_capacity, layers, layer_capacity,
                           penultimate_ids, terminal_ids, terminal_capacity, result, cancel, context, error,
                           error_capacity, allocated_by_rank, sampled_by_rank, metric_capacity, true,
                           permutations, move_count);
}

extern "C" int mgbfs_dihedral_traverse_v1(
    uint32_t n, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity, uint64_t* layers, uint32_t layer_capacity,
    uint64_t* penultimate_ids, uint64_t* terminal_ids, uint32_t terminal_capacity,
    MgbfsTopspinResultV1* result, int (*cancel)(void*), void* context, char* error, size_t error_capacity,
    uint64_t* allocated_by_rank, uint64_t* sampled_by_rank, uint32_t metric_capacity,
    const uint32_t* permutations, uint32_t move_count) {
    if (!permutations || mode != MGBFS_TOPSPIN_DENSE || !move_count) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "invalid dihedral traversal parameters");
        return 1;
    }
    return traverse_native(n, 1, mode, devices, device_count, warmups, ring_capacity, layers, layer_capacity,
                           penultimate_ids, terminal_ids, terminal_capacity, result, cancel, context, error,
                           error_capacity, allocated_by_rank, sampled_by_rank, metric_capacity, true,
                           permutations, move_count, true);
}

extern "C" int mgbfs_dihedral_multiset_traverse_v1(
    uint32_t n, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity, uint64_t* layers, uint32_t layer_capacity,
    uint64_t* penultimate_ids, uint64_t* terminal_ids, uint32_t terminal_capacity,
    MgbfsTopspinResultV1* result, int (*cancel)(void*), void* context, char* error, size_t error_capacity,
    uint64_t* allocated_by_rank, uint64_t* sampled_by_rank, uint32_t metric_capacity,
    const uint32_t* permutations, uint32_t move_count, const uint32_t* start_tokens) {
    if (!permutations || mode != MGBFS_TOPSPIN_DENSE || !move_count || !start_tokens) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "invalid dihedral multiset traversal parameters");
        return 1;
    }
    return traverse_native(n, 1, mode, devices, device_count, warmups, ring_capacity, layers, layer_capacity,
                           penultimate_ids, terminal_ids, terminal_capacity, result, cancel, context, error,
                           error_capacity, allocated_by_rank, sampled_by_rank, metric_capacity, true,
                           permutations, move_count, true, start_tokens);
}

extern "C" int mgbfs_dihedral_traverse_v2(
    uint32_t n, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity, uint64_t* layers, uint32_t layer_capacity,
    uint64_t* penultimate_ids, uint64_t* terminal_ids, uint32_t terminal_capacity,
    MgbfsTopspinResultV1* result, int (*cancel)(void*), void* context, char* error, size_t error_capacity,
    uint64_t* allocated_by_rank, uint64_t* sampled_by_rank, uint32_t metric_capacity,
    const uint32_t* permutations, uint32_t move_count, const uint32_t* start_tokens,
    const uint64_t* owner_ends, uint64_t* committed_ns) {
    if (!permutations || !move_count || (mode != MGBFS_TOPSPIN_DENSE && packed_field_bits(mode) == 1)) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "invalid dihedral traversal parameters");
        return 1;
    }
    return traverse_native(n, 1, mode, devices, device_count, warmups, ring_capacity, layers, layer_capacity,
                           penultimate_ids, terminal_ids, terminal_capacity, result, cancel, context, error,
                           error_capacity, allocated_by_rank, sampled_by_rank, metric_capacity, true,
                           permutations, move_count, true, start_tokens, owner_ends, committed_ns);
}

extern "C" int mgbfs_dihedral_blocks_v1(
    uint32_t n, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity, uint64_t* layers, uint32_t layer_capacity,
    uint64_t* penultimate_ids, uint64_t* terminal_ids, uint32_t terminal_capacity,
    MgbfsTopspinResultV1* result, int (*cancel)(void*), void* context, char* error, size_t error_capacity,
    uint64_t* allocated_by_rank, uint64_t* sampled_by_rank, uint32_t metric_capacity,
    const uint32_t* permutations, uint32_t move_count, const uint32_t* start_tokens,
    const uint64_t* owner_ends, uint64_t* committed_ns, uint32_t stride) {
    if (!permutations || !move_count || !start_tokens || !stride ||
        (mode != MGBFS_TOPSPIN_DENSE && packed_field_bits(mode) == 1)) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "invalid dihedral block parameters");
        return 1;
    }
    return traverse_native(n, 1, mode, devices, device_count, warmups, ring_capacity, layers, layer_capacity,
                           penultimate_ids, terminal_ids, terminal_capacity, result, cancel, context, error,
                           error_capacity, allocated_by_rank, sampled_by_rank, metric_capacity, true,
                           permutations, move_count, true, start_tokens, owner_ends, committed_ns, stride);
}

extern "C" int mgbfs_topspin_traverse_v1(
    uint32_t n, uint32_t k, uint32_t mode, const uint32_t* devices, uint32_t device_count,
    uint32_t warmups, uint32_t ring_capacity, uint64_t* layers, uint32_t layer_capacity,
    uint32_t* penultimate_ids, uint32_t* terminal_ids, uint32_t terminal_capacity,
    MgbfsTopspinResultV1* result, int (*cancel)(void*), void* context, char* error, size_t error_capacity) {
    try {
        if (k != 4 || (n != 9 && n != 12 && n != 13) ||
            (terminal_capacity && (!penultimate_ids || !terminal_ids)))
            throw std::invalid_argument("TopSpin v1 supports n=9,12,13 with k=4");
        std::vector<uint64_t> previous(terminal_capacity), terminal(terminal_capacity);
        const auto status = mgbfs_topspin_traverse_v2(n, k, mode, devices, device_count, warmups,
            ring_capacity, layers, layer_capacity, previous.data(), terminal.data(), terminal_capacity,
            result, cancel, context, error, error_capacity);
        if (status == 0 && result->penultimate_count != UINT32_MAX)
            for (uint32_t i = 0; i < result->penultimate_count; ++i) penultimate_ids[i] = uint32_t(previous[i]);
        if (status == 0 && result->terminal_count != UINT32_MAX)
            for (uint32_t i = 0; i < result->terminal_count; ++i) terminal_ids[i] = uint32_t(terminal[i]);
        return status;
    } catch (const std::exception& issue) {
        if (result) *result = {};
        if (error && error_capacity) std::snprintf(error, error_capacity, "%s", issue.what());
        return 1;
    }
}

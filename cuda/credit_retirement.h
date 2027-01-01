// Shared checked primitives for exact directed history retirement.
// This header has no CUDA runtime dependency; host and device atomic
// references can execute the same credit transition.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define MGBFS_CREDIT_HD __host__ __device__
#else
#define MGBFS_CREDIT_HD
#endif

enum class MgbfsCreditResult : uint8_t { Remaining, Drained, Overdraw, Invalid };

// No wrapping subtraction. Exactly one successful caller sees Drained
// when all distinct incoming occurrences have been consumed. The atomic
// type supplies load/compare_exchange_weak (std::atomic or cuda::atomic_ref).
template<class Atomic, class UInt>
MGBFS_CREDIT_HD inline MgbfsCreditResult mgbfs_credit_consume(Atomic& credit, UInt count) {
    if (!count) return MgbfsCreditResult::Invalid;
    UInt old = credit.load();
    for (;;) {
        if (old < count) return MgbfsCreditResult::Overdraw;
        const UInt next = old - count;
        if (credit.compare_exchange_weak(old, next))
            return next ? MgbfsCreditResult::Remaining : MgbfsCreditResult::Drained;
    }
}

enum class MgbfsCreditPhase : uint8_t { Idle, Routed, Materialized, Accounted, Terminal };

// Host-side consensus gate. The caller must actually drain owner streams
// and obtain the corresponding global vote before each transition. This
// object cannot certify a CUDA event or a network exchange by itself.
struct MgbfsCreditEpochGate {
    uint64_t next_epoch = 0;
    MgbfsCreditPhase phase = MgbfsCreditPhase::Idle;

    bool stage(uint64_t epoch) {
        if (phase != MgbfsCreditPhase::Idle || epoch != next_epoch) return false;
        phase = MgbfsCreditPhase::Routed;
        return true;
    }
    bool retry_before_accept() {
        if (phase != MgbfsCreditPhase::Routed) {
            phase = MgbfsCreditPhase::Terminal;
            return false;
        }
        phase = MgbfsCreditPhase::Idle;
        return true;
    }
    bool accept_drained() {
        if (phase != MgbfsCreditPhase::Routed) return fail();
        phase = MgbfsCreditPhase::Materialized;
        return true;
    }
    bool credit_drained() {
        if (phase != MgbfsCreditPhase::Materialized) return fail();
        phase = MgbfsCreditPhase::Accounted;
        return true;
    }
    bool commit() {
        if (phase != MgbfsCreditPhase::Accounted || next_epoch == UINT64_MAX) return fail();
        ++next_epoch;
        phase = MgbfsCreditPhase::Idle;
        return true;
    }
    bool fail() {
        phase = MgbfsCreditPhase::Terminal;
        return false;
    }
    bool committed_and_idle() const { return phase == MgbfsCreditPhase::Idle; }
};

// A directed history page can remain in the exact detector even when some
// of its rows have exhausted their credits. Whole-page retirement requires
// zero live credit keys AND release of every independent storage lease.
// Snapshots must be read only after all relevant device streams are drained.
struct MgbfsCreditPageSnapshot {
    uint64_t live_keys = 0;
    uint64_t frontier_leases = 0;
    uint64_t archive_leases = 0;
    uint64_t lookup_leases = 0;
    bool sealed = false;

    bool reclaimable(const MgbfsCreditEpochGate& epoch) const {
        return epoch.committed_and_idle() && sealed && live_keys == 0 &&
               frontier_leases == 0 && archive_leases == 0 && lookup_leases == 0;
    }
};

#undef MGBFS_CREDIT_HD

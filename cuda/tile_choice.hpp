#pragma once
#include <cstdint>

namespace mgbfs::launch {
// One matched, synchronized layer only. Never reuse timing across shapes,
// graph phases, device placements or asynchronous launches.
struct TileChoice {
    struct Sample {
        uint64_t ns, bytes, messages;
    };
    static constexpr unsigned support = 2; // observed endpoints
    static constexpr unsigned trial = 2 * support; // AB then BA
    Sample samples[support + trial]{};
    unsigned seen = 0;
    bool stopped = false, promote = false;
    uint64_t overhead = 0;

    bool measure(uint64_t remaining) const {
        return !stopped && remaining > support + trial - seen;
    }
    bool wider() const {
        return stopped ? promote : seen == support + 1 || seen == support + 2;
    }
    void observe(Sample x, uint64_t remaining_after, uint64_t charge) {
        overhead = overhead > charge ? overhead : charge;
        samples[seen++] = x;
        if (seen == support) {
            // Bayesian bootstrap on two observed times. Each endpoint
            // has one observation. Under independent exchangeable arms,
            // Beta(1,1) gives uniform slow counts 0..2 per arm. Strict
            // wins in both orders require (2,0), posterior gap span/2.
            // Two challenger tiles risk positive loss span/4 each.
            // Conditional sensitivity only, never a timing guarantee.
            const auto a = samples[0].ns, b = samples[1].ns;
            const double span = double(a > b ? a - b : b - a);
            const double outcomes = support + 1;
            const double benefit = remaining_after > trial
                ? (remaining_after - trial) * span / (support * outcomes * outcomes) : 0;
            const double cost = span / support + trial * double(overhead);
            stopped = !a || !b || !(benefit > cost);
        }
        if (seen == support + trial) {
            // Do not credit a lighter exchange to a different block width.
            auto wins = [&](Sample a, Sample b) {
                return b.ns && a.ns > b.ns && a.ns - b.ns > overhead &&
                       b.bytes >= a.bytes && b.messages >= a.messages;
            };
            promote = wins(samples[support], samples[support + 1]) &&
                      wins(samples[support + 3], samples[support + 2]);
            stopped = true;
        }
    }
};
}  // namespace mgbfs::launch

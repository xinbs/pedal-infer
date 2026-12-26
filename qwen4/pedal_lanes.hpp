#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>

namespace pedal::qwen4 {
inline bool trace_lanes() {
    static const bool active = [] {
        const char* p = std::getenv("PEDAL_Q4_LANE_TRACE");
        return p && p[0] == '1' && !p[1];
    }();
    return active;
}

// Serialized samples describe latency at first use, not hardware cache events.
inline uint64_t sample_byte(const uint8_t* p) {
    unsigned aux;
    _mm_lfence();
    const auto start = __rdtscp(&aux);
    _mm_lfence();
    (void)*reinterpret_cast<const volatile uint8_t*>(p);
    const auto end = __rdtscp(&aux);
    _mm_lfence();
    return end - start;
}

struct LaneTrace {
    uint64_t elapsed = 0, waiting = 0, gu = 0, down = 0;
    unsigned batches = 0, gates = 0, histogram[9]{};

    void gate(const uint8_t* blob, int begin, int end) {
        gu += end - begin;
        if ((++gates & 15) != 0) return;
        const unsigned lines = (end - begin) * 17;
        const unsigned offset = ((gates >> 4) * 2654435761u) % lines;
        const auto ticks = sample_byte(blob + 1088 * begin + 64 * offset);
        ++histogram[ticks >= 256 ? 8 : ticks / 32];
    }

    void finish(int lane, uint64_t start) {
        elapsed += __rdtsc() - start;
        if (++batches % 4096) return;
        std::fprintf(stderr, "pedal-qwen4: lane=%d batches=%u gu=%llu down=%llu ticks=%llu wait=%llu "
                     "first=%u,%u,%u,%u,%u,%u,%u,%u,%u\n", lane, batches,
                     (unsigned long long)gu, (unsigned long long)down,
                     (unsigned long long)elapsed, (unsigned long long)waiting,
                     histogram[0], histogram[1], histogram[2], histogram[3], histogram[4],
                     histogram[5], histogram[6], histogram[7], histogram[8]);
    }
};
}

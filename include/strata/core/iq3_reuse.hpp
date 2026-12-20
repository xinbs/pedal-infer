#pragma once
#include <cstdint>

#if defined(_WIN32) && defined(_M_X64) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL)
#define PEDAL_IQ3_REUSE 1
#endif

namespace strata::core {
struct ExpertDispatch;
class ArenaExpertSource;

// This metadata is private to a single, serial verifier. Entry positions
// are exact offsets into the layer's separate, full-precision byte store.
struct Iq3ReuseLayer {
    static constexpr int MaxSlots = 6;
    struct Entry { int expert = -1; uint64_t age = 0; };
    Entry entries[MaxSlots]{};
    uint64_t tick = 0;
    struct Stats {
        uint64_t demand = 0, hits = 0, filled = 0, bypass = 0, full = 0;
        uint64_t bytes = 0, saved = 0;
    };
    using Address = unsigned long long;

    // The baseline plan has one group per distinct expert. A hit always
    // keeps its original destination (staging or a real cache admission).
    // Only misses originally targeting staging can fill a reuse slot.
    void apply(int capacity, Address base, uint64_t size, int count, const int* experts,
               Address* src, Address* dst, Stats& stats) {
        bool used[MaxSlots] = {};
        bool hit[64] = {};
        ++tick;
        stats.demand += count;
        stats.bytes += count * size;
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < capacity; ++j) {
                auto& e = entries[j];
                if (e.expert != experts[i]) continue;
                used[j] = hit[i] = true;
                e.age = tick;
                src[i] = base + j * size;
                ++stats.hits;
                stats.saved += size;
                break;
            }
        }
        for (int i = 0; i < count; ++i) {
            if (hit[i]) continue;
            if (dst[i]) { ++stats.bypass; continue; }
            int slot = -1;
            for (int j = 0; j < capacity; ++j) {
                if (used[j]) continue;
                if (slot == -1 || entries[j].age < entries[slot].age) slot = j;
            }
            if (slot < 0) { ++stats.full; continue; }
            used[slot] = true;
            entries[slot] = {experts[i], tick};
            dst[i] = base + slot * size;
            ++stats.filled;
        }
    }
};

class Iq3Reuse {
public:
    struct State;
    Iq3Reuse() = default;
    ~Iq3Reuse();
    Iq3Reuse(const Iq3Reuse&) = delete;
    Iq3Reuse& operator=(const Iq3Reuse&) = delete;
    bool init(ExpertDispatch&, ArenaExpertSource&, int slots, bool check);
    void begin(int rows);
    void end();
    bool finish_request();
private:
    State* state_ = nullptr;
};
}

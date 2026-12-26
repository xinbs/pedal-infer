#pragma once
#include <cstdint>
#include <cstdlib>

namespace pedal::qwen4 {
// The original Pedal policy assigns bit 0 to partitioning and bit 1 to
// overlapping quantization. Here static slices must also match L3 prefetch.
inline int policy() noexcept {
    static const int mask = [] {
        const char* s = std::getenv("PEDAL_Q4_SCHEDULE");
        if (!s) return 3;
        return s[0] >= '0' && s[0] <= '3' && !s[1] ? s[0] - '0' : 0;
    }();
    return mask;
}

template <class Format>
inline int schedule(const Format& f, int workers) noexcept {
    // Type 23 = IQ4_XS, type 12 = Q4_K. Each worker must own at least
    // one four-row group in both projections before joining the countdown.
    if (f.gu_type != 23 || f.d_type != 12 || f.n_ff != 512 || f.n_embd != 2048 ||
        workers < 2 || workers > 128) return 0;
    return policy();
}

inline int cut(int rows, int i, int workers, int mask) noexcept {
    const int split = int(int64_t(rows) * i / workers);
    return mask & 1 ? (split + 2) & ~3 : split;
}
} // namespace pedal::qwen4

// Called only by the Qwen4 static pool on its AVX2 arithmetic tier.
namespace strata::quant::avx2 {
void pedal_gu_slice(const uint8_t*, const void*, float*, int, int);
void pedal_down_slice(const uint8_t*, const void*, float*, int, int);
void pedal_gu_packed(const uint8_t*, const void*, float*, int, int);
void pedal_down_pair(const uint8_t*, const void*, float*, int, int);
void pedal_gu_decode(const uint8_t*, const void* const*, int, float* const*, int, int, bool);
void pedal_down_aligned(const uint8_t*, const void*, float*, int, int);
}
namespace pedal::qwen4 {
inline int pipeline() {
    static const int mode = [] {
        const char* p = std::getenv("PEDAL_Q4_CPU");
        return p && p[0] >= '1' && p[0] <= '3' && !p[1] ? p[0] - '0' : 0;
    }();
    return mode;
}

inline int prefetch() {
    static const int kind = [] {
        const char* p = std::getenv("PEDAL_Q4_CPU_PF");
        return p && p[0] >= '1' && p[0] <= '2' && !p[1] ? p[0] - '0' : 0;
    }();
    return kind;
}

// Bits select five-lane L3, a shared tile queue, and smaller queue entries.
// The profile checks and format checks in pool.cpp are also required.
inline int four(int workers, bool host) {
    static const int mode = [] {
        const char* p = std::getenv("PEDAL_Q4_FOUR");
        return p && p[0] >= '1' && p[0] <= '7' && p[0] != '4' && p[0] != '5' && !p[1]
                   ? p[0] - '0' : 0;
    }();
    return workers == 4 && host && pipeline() == 3 && prefetch() == 1 ? mode : 0;
}

inline int vector_mode() {
    static const int mode = [] {
        const char* p = std::getenv("PEDAL_Q4_VECTOR");
        return p && p[0] >= '1' && p[0] <= '3' && !p[1] ? p[0] - '0' : 0;
    }();
    return mode;
}

inline int tiles(int mode) {
    static const int pieces = [] {
        const char* p = std::getenv("PEDAL_Q4_TILES");
        if (p && p[0] == '5' && !p[1]) return 5;
        if (p && p[0] == '1' && p[1] == '0' && !p[2]) return 10;
        return 8;
    }();
    if (mode == 3 && vector_mode() == 3) return pieces;
    return (mode & 4) ? 16 : 8;
}

// 4 Gate/Up rows and 16 Down rows each start on a cache-line boundary.
template<int Pieces> inline int tile_cut(int part) {
    return 4 * ((128 * part + Pieces / 2) / Pieces);
}

// Both modes cancel the predictor. Only mode 1 replaces the warming loads.
inline int bandwidth(int workers, bool host) {
    static const int mode = [] {
        const char* p = std::getenv("PEDAL_Q4_BW");
        return p && (p[0] == '1' || p[0] == '2') && !p[1] ? p[0] - '0' : 0;
    }();
    return mode && four(workers, host) == 3 && vector_mode() == 3 ? mode : 0;
}

// Bit 0: singleton IQ4_XS, bit 1: shared IQ4_XS, bit 2: aligned Q4_K.
inline int decode_mode(int mode) {
    static const int bits = [] {
        const char* p = std::getenv("PEDAL_Q4_DECODE");
        if (!p || p[0] < '1' || p[0] > '7' || p[1]) return 0;
        if (std::getenv("PEDAL_Q4_BW") || std::getenv("PEDAL_Q4_EARLY_ROWS") ||
            std::getenv("STRATA_IQ_MT_MIN") || std::getenv("STRATA_NO_IQ256")) return 0;
        return p[0] - '0';
    }();
    return bits && mode == 3 && tiles(mode) == 10 ? bits : 0;
}

template<class F> inline bool matches(const F& f) {
    return f.gu_type == 23 && f.d_type == 12 && f.n_embd == 2048 && f.n_ff == 512 &&
           f.gu_row == 1088 && f.d_row == 288 && f.up_off == 557056 && f.down_off == 1114112 &&
           f.bytes == 1703936 && !f.tail_off && !f.had_gu && !f.had_d;
}
}

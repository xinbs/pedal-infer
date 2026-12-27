#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace pedal {
// Subtract the post-prefill snapshot. The original service prints process-wide
// CPU share including prefill. Host and worker timings can overlap.
template<class Stats>
inline void decode_stats(const Stats& a, const Stats& b, long long generated,
                         long long offered, long long accepted) {
    std::fprintf(stderr,
        "pedal decode: generated=%lld fed=%lld experts=%lld cpu=%lld streamed=%lld "
        "swaps=%lld skipped=%lld offered=%lld accepted=%lld "
        "worker_ms=%.3f route_ms=%.3f head_ms=%.3f engram_ms=%.3f\n",
        generated, b.tokens - a.tokens, b.experts - a.experts, b.cpu_experts - a.cpu_experts,
        b.stream_experts - a.stream_experts, b.swaps - a.swaps, b.skipped - a.skipped,
        offered, accepted, b.cpu_ms - a.cpu_ms, b.gpu_wait_ms - a.gpu_wait_ms,
        b.head_ms - a.head_ms, b.engram_ms - a.engram_ms);
}

// Upstream debug knobs include bypasses that are active even when set to "0".
// Keep them out of the full-quality profile, including direct CLI launches.
inline bool prepare(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--experts") == 0 &&
            (i + 1 == argc || std::strcmp(argv[i + 1], "6") != 0)) {
            std::fprintf(stderr, "pedal-deepseek: --experts must be 6\n");
            return false;
        }
    }
    for (char** e = _environ; e && *e; ++e) {
        if (!_strnicmp(*e, "DS4_", 4) || !_strnicmp(*e, "STRATA_DS4_", 11) ||
            !_strnicmp(*e, "MAYA_DS4_", 9)) {
            std::fprintf(stderr, "pedal-deepseek: remove inherited DS4 engine overrides\n");
            return false;
        }
    }
    return true;
}
}  // namespace pedal

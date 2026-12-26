// Isolated Qwen4 AVX2 row comparison. Run separately from inference.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "pedal_qwen4.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#endif

int main() {
    namespace cpu = strata::kernels::cpu;
    using namespace strata::quant::avx2;
#if defined(_WIN32)
    if (!SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << 16)) return 2;
#endif
    cpu::NativeFmt f;
    std::string error;
    if (!cpu::native_fmt(23, 12, 2048, 512, f, error)) return 3;
    constexpr int total = 96;
    std::mt19937 gen(42);
    std::vector<uint8_t> weights(total * f.bytes + 1);
    for (auto& byte : weights) byte = static_cast<uint8_t>(gen());
    for (int e = 0; e < total; ++e) {
        auto* w = weights.data() + 1 + e * f.bytes;
        for (size_t i = 0; i < f.down_off; i += 136) w[i+1] &= 0x9f;
        for (size_t i = f.down_off; i < f.bytes; i += 144) {
            w[i+1] &= 0x9f;
            w[i+3] &= 0x9f;
        }
    }
    uint8_t inputs[5][292 * 8 + 1];
    const void* act[5];
    for (int t = 0; t < 5; ++t) {
        for (auto& byte : inputs[t]) byte = static_cast<uint8_t>(gen());
        act[t] = inputs[t] + 1;
        for (int k = 0; k < 8; ++k) {
            float scale = .001f * (k + t + 1);
            std::memcpy(inputs[t] + 1 + k * 292, &scale, sizeof(scale));
        }
    }
    float ref[5][2048]{}, result[5][2048]{};
    float* rows[5];
    for (int nt : {0, 1, 2, 3, 4, 5}) for (bool invariant : {false, true}) {
        if (invariant && nt < 2) continue;
        auto run = [&](int e, bool candidate) {
            const auto* w = weights.data() + 1 + e * f.bytes;
            for (int t = 0; t < (nt ? nt : 1); ++t) rows[t] = candidate ? result[t] : ref[t];
            for (int i = 0; i < 10; ++i) {
                const int a = pedal::qwen4::tile_cut<10>(i);
                const int b = pedal::qwen4::tile_cut<10>(i+1);
                if (!nt) (candidate ? pedal_down_aligned : pedal_down_pair)(w, act[0], rows[0], 4*a, 4*b);
                else if (candidate) pedal_gu_decode(w, act, nt, rows, a, b, invariant);
                else if (nt == 1) pedal_gu_packed(w, act[0], rows[0], a, b);
                else if (invariant) cpu::native_gu_rows_invariant(f, w, act, nt, rows, a, b);
                else cpu::native_gu_rows(f, w, act, nt, rows, a, b);
            }
        };
        for (int e = 0; e < total; ++e) {
            run(e, false);
            run(e, true);
            if (std::memcmp(ref, result, sizeof(ref))) {
                std::fprintf(stderr, "Mismatch e=%d nt=%d invariant=%d\n", e, nt, invariant);
                return 4;
            }
        }
        for (int set : {1, total}) {
            std::vector<double> times[2];
            for (int pass = 0; pass < 8; ++pass) {
                const bool candidate = pass % 4 == 1 || pass % 4 == 2;
                auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < total * 2; ++i) run(i % set, candidate);
                auto ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
                times[candidate].push_back(ns / (total * 2 * (nt ? 512 : 2048)));
            }
            for (auto& t : times) std::sort(t.begin(), t.end());
            const double a = (times[0][1] + times[0][2]) / 2;
            const double b = (times[1][1] + times[1][2]) / 2;
            std::printf("%s nt=%d invariant=%d set=%d ns/row=%.3f -> %.3f speed=%+.2f%%\n",
                        nt ? "gu" : "down", nt, invariant, set, a, b, 100 * (a / b - 1));
        }
    }
}

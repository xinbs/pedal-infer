#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <intrin.h>
#include <random>
#include <vector>
#include "ds4_q10_cpu.hpp"

namespace strata::ds4::gguf {
void pedal_original_rows(const uint8_t*, size_t, int, const void* const*, int,
                         float* const*, int, int) noexcept;
}

namespace strata::quant::avx2 {
void pedal_reference(int, float*, const void*, const void*);
void dot_iq1_s_q8_K_opt(int, float*, const void*, const void*);
#ifdef PEDAL_DS_PACKED
void pedal_compare_m(int, float*, float*, const void*, const void*);
bool pedal_grid_ternary();
#endif
}
namespace {
struct Weight { uint16_t d; uint8_t codes[32]; uint16_t high[8]; };
struct Activation { float d; int8_t codes[256]; int16_t sums[16]; };
static_assert(sizeof(Weight) == 50 && sizeof(Activation) == 292);

bool check_q1(std::mt19937& rng, int n) {
    using namespace strata::ds4::gguf;
    constexpr int rows = 257, count = 5;
    const size_t rb = q10_row_bytes(n);
    std::vector<uint8_t> weights(rows * rb), act(n / 32 * 34);
    for (auto& b : weights) b = uint8_t(rng());
    for (size_t i = 1; i < weights.size(); i += 18) weights[i] = uint8_t(0x20 + rng() % 32);
    const size_t stride = (q10_act_lut_bytes(n) + 63) & ~size_t(63);
    std::vector<uint8_t> storage(count * stride + 64);
    auto* base = reinterpret_cast<uint8_t*>((uintptr_t(storage.data()) + 63) & ~uintptr_t(63));
    const void* luts[count];
    float a[count][rows]{}, b[count][rows]{};
    float *ref[count], *opt[count];
    for (int i = 0; i < count; ++i) {
        for (auto& v : act) v = i ? uint8_t(rng()) : 128;
        for (size_t j = 1; j < act.size(); j += 34) act[j] = 0x36;
        luts[i] = base + stride * i;
        q10_prepare_act_lut_avx2(act.data(), n, base + stride * i);
        ref[i] = a[i];
        opt[i] = b[i];
    }
    for (int k = 1; k <= count; ++k) {
        pedal_original_rows(weights.data(), rb, n, luts, k, ref, 0, rows);
        q10_rows_lut_avx2_impl(weights.data(), rb, n, luts, k, opt, 0, rows);
        if (std::memcmp(a, b, sizeof(a))) return false;
    }
    return true;
}
}
int main() {
    using namespace strata::quant::avx2;
    int r[4]{};
    __cpuidex(r, 7, 0);
    if ((r[1] & 0x120) != 0x120) return 77;
    std::mt19937 rng(1214);
#ifdef PEDAL_DS_PACKED
    if (!pedal_grid_ternary()) return 1;
#endif
    if (!check_q1(rng, 2304) || !check_q1(rng, 5120)) {
        std::fprintf(stderr, "Q1_0 AVX2 output mismatch\n");
        return 1;
    }
    for (int blocks : {1, 9, 20}) {
        constexpr int rows = 8192;
        std::vector<Weight> w(rows * blocks);
        std::vector<Activation> a(blocks);
        for (auto& x : w) {
            x.d = 1 + rng() % 0x4000;
            for (auto& code : x.codes) code = uint8_t(rng());
            for (auto& high : x.high) high = uint16_t(rng());
        }
        for (auto& x : a) {
            x.d = (int(rng() % 2001) - 1000) * 0.00001f;
            for (int i = 0; i < 256; ++i) {
                x.codes[i] = int8_t(i % 17 ? rng() : -128);
                x.sums[i / 16] += x.codes[i];
            }
        }
        std::vector<float> ref(rows), opt(rows);
        auto run = [&](auto fn, auto& out) {
            auto start = std::chrono::steady_clock::now();
            for (int k = 0; k < 8; ++k)
                for (int i = 0; i < rows; ++i)
                    fn(blocks * 256, &out[i], &w[i * blocks], a.data());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        };
        double t0 = run(pedal_reference, ref);
        double t1 = run(dot_iq1_s_q8_K_opt, opt);
        for (int i = 0; i < rows; ++i) {
            if (std::bit_cast<uint32_t>(ref[i]) != std::bit_cast<uint32_t>(opt[i])) {
                std::fprintf(stderr, "mismatch at %d blocks row %d\n", blocks, i);
                return 1;
            }
        }
        std::printf("%d blocks, identical, reference %.2f ms, Pedal %.2f ms\n", blocks, t0, t1);
#ifdef PEDAL_DS_PACKED
        // IQ1_M stores its half scale in the high nibbles of four words.
        struct Medium { uint8_t codes[48]; uint16_t scales[4]; };
        static_assert(sizeof(Medium) == 56);
        std::vector<Medium> m(rows * blocks);
        for (auto& z : m) {
            for (auto& v : z.codes) v = uint8_t(rng());
            for (auto& v : z.scales) v = uint16_t(rng());
            z.scales[3] &= 0x3fff;
        }
        for (int i = 0; i < rows; ++i) {
            pedal_compare_m(blocks * 256, &ref[i], &opt[i], &m[i * blocks], a.data());
        }
        if (std::memcmp(ref.data(), opt.data(), rows * sizeof(float))) {
            std::fprintf(stderr, "IQ1_M mismatch at %d blocks\n", blocks);
            return 1;
        }
#endif
    }
}

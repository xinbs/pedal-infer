// Compare identical unaligned IQ4_XS/Q8_K inputs directly, outside model routing.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::quant::avx2 {
void dot_iq4_xs_q8_K_opt(int, float* __restrict, const void* __restrict, const void* __restrict);
void dot_q4_K_q8_K_opt(int, float* __restrict, const void* __restrict, const void* __restrict);
void pedal_q4_k(int, float*, const void*, const void*);
void pedal_iq4_xs(int, float*, const void*, const void*);
}

int main(int argc, char**) {
    using namespace strata::quant::avx2;
    const auto* flag = std::getenv("PEDAL_Q4_XS_AVX2");
    if (!flag || std::strcmp(flag, "1")) return 2;
    constexpr int rows = 32768;
    constexpr size_t stride = 8 * 136;
    std::vector<uint8_t> weights(rows * stride + 128), activations(8 * 292 + 64);
    std::mt19937 rng(9);
    for (auto& b : weights) b = static_cast<uint8_t>(rng());
    for (int i = 0; i < rows; ++i) {
        auto* w = weights.data() + i * stride + (i & 31);
        auto* a = activations.data() + ((i / 32) & 31);
        for (int j = 0; j < 8; ++j) {
            // Finite binary16 and binary32 scales, including both signs.
            w[136*j + 1] &= 0xbb;
            float scale = (int(rng() % 4097) - 2048) / 8192.f;
            std::memcpy(a + 292*j, &scale, 4);
            for (int k = 0; k < 256; ++k)
                a[292*j + 4+k] = i % 16 == 0 ? 128 : static_cast<uint8_t>(rng());
        }
        float ref, got;
        dot_iq4_xs_q8_K_opt(2048, &ref, w, a);
        pedal_iq4_xs(2048, &got, w, a);
        if (std::memcmp(&ref, &got, 4)) {
            std::fprintf(stderr, "mismatch row %d\n", i);
            return 1;
        }
        for (int j = 0; j < 2; ++j) {
            w[144*j + 1] &= 0xbb;
            w[144*j + 3] &= 0xbb;
            for (int k = 0; k < 32; ++k)
                a[292*j + 260+k] = static_cast<uint8_t>(rng());
        }
        dot_q4_K_q8_K_opt(512, &ref, w, a);
        pedal_q4_k(512, &got, w, a);
        if (std::memcmp(&ref, &got, 4)) {
            std::fprintf(stderr, "Q4_K mismatch row %d\n", i);
            return 1;
        }
    }
    std::printf("%d identical IQ4_XS and Q4_K dots\n", rows);
    if (argc == 1) return 0;
    for (int n : {2048, 512}) for (int pass = 0; pass < 8; ++pass) {
        auto fn = (pass % 4 == 1 || pass % 4 == 2) ? pedal_iq4_xs : dot_iq4_xs_q8_K_opt;
        if (n == 512) fn = (pass % 4 == 1 || pass % 4 == 2) ? pedal_q4_k : dot_q4_K_q8_K_opt;
        float out;
        auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < rows*8; ++i)
            fn(n, &out, weights.data() + (i % rows) * (n == 512 ? 288 : stride), activations.data());
        double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t).count();
        std::printf("n=%d %s %.1f ns/row\n", n, (fn == pedal_iq4_xs || fn == pedal_q4_k) ? "Pedal" : "source", ns / (rows*8));
    }
}

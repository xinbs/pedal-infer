#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "pedal_qwen4.hpp"
#include "pedal_transfer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace q4 = pedal::qwen4;

int main(int argc, char** argv) {
    cpu::NativeFmt f;
    std::string error;
    if (argc != 2 || !cpu::native_fmt(23, 12, cpu::H, cpu::FF, f, error)) return 2;
    const int mask = std::atoi(argv[1]);
    const int four = argc == 2 && std::getenv("PEDAL_Q4_FOUR")
                   ? std::atoi(std::getenv("PEDAL_Q4_FOUR")) : 0;
    if (q4::four(3, true) || q4::four(4, false) || q4::four(11, true) ||
        q4::four(4, true) != four) return 13;
    const char* bandwidth = std::getenv("PEDAL_Q4_BW");
    if (const char* decode = std::getenv("PEDAL_Q4_DECODE")) {
        if (q4::decode_mode(four) != std::atoi(decode) || q4::decode_mode(2) ||
            q4::decode_mode(7) || q4::decode_mode(0)) return 18;
    }
    if (const char* pieces = std::getenv("PEDAL_Q4_TILES")) {
        if (q4::tiles(four) != std::atoi(pieces) || q4::tiles(2) != 8 ||
            q4::tiles(7) != 16) return 17;
    }
    if (q4::bandwidth(3, true) || q4::bandwidth(4, false) || q4::bandwidth(11, true) ||
        q4::bandwidth(4, true) != (bandwidth ? std::atoi(bandwidth) : 0)) return 16;
    auto other = f;
    other.gu_type = 20;
    if (q4::schedule(f, 11) != mask || q4::schedule(other, 11) ||
        q4::schedule(f, 1) || q4::schedule(f, 129)) return 3;
    if (!pedal::transfer::supports(f, f.bytes) || pedal::transfer::supports(other, f.bytes) ||
        pedal::transfer::supports(f, f.bytes - 16)) return 8;
    other = f;
    other.down_off += 16;
    if (pedal::transfer::supports(other, f.bytes)) return 9;
    if (!q4::matches(f) || q4::matches(other)) return 10;
    other = f;
    other.d_row += 16;
    if (q4::matches(other)) return 11;
    for (int w = 2; w <= 128; ++w)
        for (int i = 0; i < w; ++i)
            if (q4::cut(512, i, w, mask) >= q4::cut(512, i+1, w, mask)) return 4;

    // Keep all half-precision scales finite, with distinct expert/token inputs.
    std::mt19937 rng(42);
    std::vector<uint8_t> blob(3 * f.bytes);
    for (auto& byte : blob) byte = uint8_t(rng());
    for (int e = 0; e < 3; ++e) {
        auto* b = blob.data() + e * f.bytes;
        for (size_t i = 0; i < f.down_off; i += 136) b[i+1] &= 0x9f;
        for (size_t i = f.down_off; i < f.bytes; i += 144) {
            b[i+1] &= 0x9f;
            b[i+3] &= 0x9f;
        }
    }
    std::vector<std::vector<uint8_t>> act(cpu::MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<float> x(cpu::H);
    for (int t = 0; t < cpu::MAXT; ++t) {
        for (auto& value : x) value = (int(rng() % 201) - 100) / 100.f;
        cpu::native_quant_act(f, x.data(), act[t].data());
    }
    if (q4::vector_mode()) {
        // Exercise signed-byte wrap, both edges of a tile and an odd last row.
        auto bytes = act[0];
        std::vector<float> ref(2048, -17.f), got(ref);
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 256; ++j)
                bytes[i * 292 + 4 + j] = uint8_t((j * 37 + i * 19) & 255);
        using namespace strata::quant::avx2;
        for (int e = 0; e < 3; ++e) {
            const auto* w = blob.data() + e * f.bytes;
            pedal_gu_slice(w, bytes.data(), ref.data(), 1, 512);
            pedal_gu_packed(w, bytes.data(), got.data(), 1, 512);
            if (std::memcmp(ref.data(), got.data(), 2048 * sizeof(float))) return 14;
            pedal_down_slice(w, bytes.data(), ref.data(), 1, 2048);
            pedal_down_pair(w, bytes.data(), got.data(), 1, 2048);
            if (std::memcmp(ref.data(), got.data(), 2048 * sizeof(float))) return 15;
            std::fill(got.begin() + 1, got.end(), -17.f);
            pedal_down_aligned(w, bytes.data(), got.data(), 1, 2048);
            if (std::memcmp(ref.data(), got.data(), 2048 * sizeof(float))) return 19;
        }
        // IQ4_XS shared decode must match both floating-point reduction orders.
        std::vector<uint8_t> weights(f.bytes + 1);
        std::memcpy(weights.data() + 1, blob.data(), f.bytes);
        const auto* w = weights.data() + 1;
        std::vector<uint8_t> unaligned(bytes.size() + 1);
        std::memcpy(unaligned.data() + 1, bytes.data(), bytes.size());
        const void* a[5] = {unaligned.data() + 1, act[1].data(), act[2].data(), act[3].data(), act[4].data()};
        float left[5][512]{}, right[5][512]{};
        float* lhs[5], *rhs[5];
        for (int t = 0; t < 5; ++t) { lhs[t] = left[t]; rhs[t] = right[t]; }
        for (int nt = 1; nt <= 5; ++nt) for (bool invariant : {false, true}) {
            for (int t = 0; t < nt; ++t) std::fill(rhs[t] + 1, rhs[t] + 511, -17.f);
            if (nt == 1) pedal_gu_packed(w, a[0], lhs[0], 1, 511);
            else if (invariant) cpu::native_gu_rows_invariant(f, w, a, nt, lhs, 1, 511);
            else cpu::native_gu_rows(f, w, a, nt, lhs, 1, 511);
            pedal_gu_decode(w, a, nt, rhs, 1, 511, invariant);
            if (std::memcmp(left, right, sizeof(left))) {
                std::fprintf(stderr, "IQ4_XS mismatch nt=%d invariant=%d\n", nt, invariant);
                return 20;
            }
        }
    }
    std::vector<uint16_t> router(256 * cpu::H, 0);
    std::vector<int32_t> resident(256, -1);
    cpu::ExpertPool::L3Prefetch pf;
    pf.fmt = f;
    pf.router = router.data();
    pf.n_embd = cpu::H;
    pf.n_expert = 256;
    pf.nt = 1;
    pf.k = 8;
    pf.top = 2;
    pf.blob = [&](int e) { return blob.data() + (e % 3) * f.bytes; };
    for (int n : {1, 2, 7, cpu::ExpertPool::kMaxSplitMulti + 1}) {
        std::vector<cpu::ExpertJobMulti> jobs(n);
        std::vector<float> out(size_t(n) * cpu::MAXT * cpu::H);
        for (int e = 0; e < n; ++e) {
            auto& job = jobs[e];
            job.blob = blob.data() + (e % 3) * f.bytes;
            job.nt = e % 3 == 0 ? 1 : e % 3 == 1 ? 4 : cpu::MAXT;
            for (int t = 0; t < job.nt; ++t) {
                job.nact[t] = act[t].data();
                job.out[t] = out.data() + (size_t(e) * cpu::MAXT + t) * cpu::H;
            }
        }
        const auto arithmetic = n == 2 || n == 7 ? cpu::NativeArithmetic::WindowInvariant
                                                  : cpu::NativeArithmetic::Default;
        cpu::ExpertPool(3, false).run_split_multi_native(f, jobs.data(), n, arithmetic);
        const auto ref = out;
        for (auto v : ref) if (!std::isfinite(v)) return 5;
        if (std::all_of(ref.begin(), ref.end(), [](float v){ return v == 0; })) return 6;
        for (int w : {3, 4, 11}) for (bool host : {false, true}) {
            cpu::ExpertPool pool(w, false, host);
            pool.set_static_slices(true);
            if (!pool.static_slices()) return 7;
            const int repeats = four && w == 4 && host && n <= 7 ? 12 : 3;
            for (int repeat = 0; repeat < repeats; ++repeat) {
                std::fill(out.begin(), out.end(), 0.f);
                if (repeat && n == 2) {
                    pool.prefetch_next(pf, x.data(), resident.data());
                    if (repeat % 2 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                pool.run_split_multi_native(f, jobs.data(), n, arithmetic);
                if (q4::pipeline() && n == 1 && (pool.ms_multi_down || pool.ms_multi_q)) return 12;
                if (std::memcmp(out.data(), ref.data(), out.size() * sizeof(float))) {
                    std::fprintf(stderr, "mismatch n=%d workers=%d host=%d repeat=%d\n", n, w, host, repeat);
                    return 1;
                }
            }
        }
    }
}

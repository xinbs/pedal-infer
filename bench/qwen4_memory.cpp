// Windows x64, 5900X four-worker profile only. Build with /O2 /std:c++20 /arch:AVX2 /Iqwen4.
// Reports useful read throughput, not controller traffic. Run with the model stopped.
#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#include "pedal_lanes.hpp"
#include <algorithm>
#include <barrier>
#include <chrono>
#include <random>
#include <thread>
#include <vector>

static void pin(int lane) {
    if (!SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << (14 + 2 * lane))) {
        std::fprintf(stderr, "cannot pin lane %d\n", lane);
        std::exit(2);
    }
}

static void latency(size_t bytes) {
    std::vector<uint8_t> data(bytes);
    std::vector<unsigned> order(bytes / 64);
    std::mt19937 rng(42);
    for (unsigned i = 0; i < order.size(); ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<unsigned> samples;
    samples.reserve(65536);
    for (int pass = 0; pass < 2; ++pass) {
        for (unsigned i = 0; i < 65536; ++i) {
            const auto ticks = pedal::qwen4::sample_byte(
                data.data() + 64ULL * order[(pass * 65536 + i) % order.size()]);
            if (pass) samples.push_back((unsigned)ticks);
        }
    }
    std::sort(samples.begin(), samples.end());
    std::printf("latency KiB=%zu ticks_p10=%u p50=%u p90=%u\n",
                bytes / 1024, samples[6553], samples[32768], samples[58982]);
}

__declspec(noinline) static uint64_t stream_read(const uint64_t* p, size_t words) {
    __m256i sums[4]{};
    for (size_t i = 0; i < words; i += 16) {
        for (int j = 0; j < 4; ++j)
            sums[j] = _mm256_add_epi64(sums[j], _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(p + i + j * 4)));
    }
    auto r = _mm256_add_epi64(_mm256_add_epi64(sums[0], sums[1]), _mm256_add_epi64(sums[2], sums[3]));
    alignas(32) uint64_t result[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(result), r);
    return result[0] + result[1] + result[2] + result[3];
}

static void bandwidth(int lanes, size_t bytes) {
    using Clock = std::chrono::steady_clock;
    constexpr int passes = 11;
    std::barrier sync(lanes);
    std::vector<std::thread> workers;
    std::vector<double> rates;
    for (int lane = 0; lane < lanes; ++lane) workers.emplace_back([&, lane] {
        pin(lane);
        std::vector<uint64_t> buffer(bytes / 8, lane + 1);
        for (int i = 0; i < passes; ++i) {
            sync.arrive_and_wait();
            const auto start = Clock::now();
            sync.arrive_and_wait();
            const auto sum = stream_read(buffer.data(), buffer.size());
            sync.arrive_and_wait();
            const auto end = Clock::now();
            if (sum != (lane + 1) * buffer.size()) std::exit(3);
            if (!lane && i >= 2)
                rates.push_back(bytes * lanes / std::chrono::duration<double, std::nano>(end-start).count());
        }
    });
    for (auto& worker : workers) worker.join();
    std::sort(rates.begin(), rates.end());
    std::printf("stream lanes=%d MiB=%zu GB/s min=%.2f median=%.2f max=%.2f\n",
                lanes, bytes * lanes >> 20, rates.front(), rates[4], rates.back());
}

int main() {
    pin(1);
    for (size_t kib : {16, 256, 8192, 262144}) latency(kib << 10);
    for (int n : {1, 4, 5}) {
        bandwidth(n, 4ULL << 20);
        bandwidth(n, 128ULL << 20);
    }
}

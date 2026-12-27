// Standalone resident row experiment. Keep activation quantization on the CPU.
// The service uses the same row kernels. No weights or prompts required.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <intrin.h>
#include "ds4_q10_cpu.hpp"
#include "ds4_gguf_cpu.hpp"
#include "hot_rows.cuh"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

namespace {
void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(2);
}


void scale_bytes(uint8_t* p, std::mt19937& rng) {
    const uint16_t s = uint16_t((rng() & 0x8000) | (0x1800 + rng()%0x2400));
    std::memcpy(p, &s, 2);
}

bool run(int type, int n, int rows, uint64_t* grid, std::mt19937& rng) {
    using namespace strata::ds4::gguf;
    const bool iq = type != 41;
    const int bytes = type == 19 ? 50 : type == 29 ? 56 : type == 16 ? 66 : type == 17 ? 74 : 18;
    const int rb = iq ? n/256*bytes : n/128*18;
    const int ab = iq ? n/256*292 : n/32*34;
    std::vector<uint8_t> w(rows*rb);
    for (auto& b : w) b = uint8_t(rng());
    for (int i = 0; i < int(w.size()); i += bytes) {
        if (type != 29) scale_bytes(&w[i], rng);
        else {
            uint16_t h;
            scale_bytes(reinterpret_cast<uint8_t*>(&h), rng);
            for (int j = 0; j < 4; ++j) {
                auto& v = w[i+49+2*j];
                v = uint8_t((v & 15) | (((h >> (4*j)) & 15) << 4));
            }
        }
    }
    uint8_t *dw, *dx, *x;
    float *dy, *y;
    check(cudaMalloc(&dw, w.size()));
    check(cudaMalloc(&dx, ab));
    check(cudaMalloc(&dy, rows*sizeof(float)));
    check(cudaMallocHost(&x, ab));
    check(cudaMallocHost(&y, rows*sizeof(float)));
    check(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    auto submit = [&] {
        check(cudaMemcpyAsync(dx, x, ab, cudaMemcpyHostToDevice));
        if (type == 16) mixed_rows<16><<<(rows+15)/16,128>>>(dw,dx,grid,n,rows,dy);
        else if (type == 17) mixed_rows<17><<<(rows+15)/16,128>>>(dw,dx,grid,n,rows,dy);
        else if (type == 29) mixed_rows<29><<<(rows+15)/16,128>>>(dw,dx,grid,n,rows,dy);
        else if (iq) iq_rows<<<(rows+15)/16,128>>>(dw,dx,grid,n,rows,dy);
        else q1_rows<<<(rows+127)/128,128>>>(dw,dx,n,rows,dy);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(y, dy, rows*sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaStreamSynchronize(nullptr));
    };
    std::vector<float> ref(rows);
    int mismatches = 0;
    for (int trial = 0; trial < 4; ++trial) {
        for (int j = 0; j < ab; ++j) x[j] = trial ? uint8_t(rng()) : 128;
        if (iq) {
            for (int k = 0; k < ab; k += 292) {
                const float d = float(int(rng()%2001)-1000)*0.00001f;
                std::memcpy(x+k, &d, 4);
                for (int j = 0; j < 16; ++j) {
                    int16_t sum = 0;
                    for (int p = 0; p < 16; ++p) sum += int8_t(x[k+4+16*j+p]);
                    std::memcpy(x+k+260+2*j, &sum, 2);
                }
            }
            IqCpu fm;
            std::string err;
            if (!iq_cpu_fmt(type, type, rows, n, fm, err) || fm.d_row != rb || fm.h_bytes != ab)
                std::exit(2);
            const void* input[] = {x};
            float* dst[] = {ref.data()};
            iq_cpu_down(fm, w.data(), input, 1, dst, 0, rows);
        } else {
            for (int k = 0; k < ab; k += 34) scale_bytes(x+k, rng);
            std::vector<uint8_t> scratch(q10_act_lut_bytes(n)+64);
            void* lut = reinterpret_cast<void*>((uintptr_t(scratch.data())+63)&~uintptr_t(63));
            q10_prepare_act_lut_avx2(x,n,lut);
            const void* tables[] = {lut};
            float* dst[] = {ref.data()};
            q10_rows_lut_avx2_impl(w.data(),rb,n,tables,1,dst,0,rows);
        }
        submit();
        for (int r = 0; r < rows; ++r)
            mismatches += std::memcmp(y+r, ref.data()+r, sizeof(float)) != 0;
    }
    std::vector<double> timings;
    for (int i = 0; i < 35; ++i) {
        const auto start = std::chrono::steady_clock::now();
        submit();
        if (i >= 4) timings.push_back(std::chrono::duration<double,std::micro>(
                                 std::chrono::steady_clock::now()-start).count());
    }
    std::sort(timings.begin(),timings.end());
    std::printf("%s %dx%d mismatches %d/%d, median pinned round trip %.1f us\n",
                type == 19 ? "IQ1_S" : type == 17 ? "IQ2_XS" : type == 16 ? "IQ2_XXS" :
                type == 29 ? "IQ1_M" : "Q1_0",rows,n,mismatches,4*rows,timings[15]);
    check(cudaFreeHost(y)); check(cudaFreeHost(x));
    check(cudaFree(dy)); check(cudaFree(dx)); check(cudaFree(dw));
    return mismatches == 0;
}
}

int main() {
    // A fully resident layer still needs all CPU rows for verification,
    // but none for real dispatch. A miss keeps the original ordering.
    pedal::hybrid::Split split{};
    if (split.count(6) != 6) return 1;
    split.n = 6;
    if (split.count(6) != 6) return 1;
    split.dispatch = true;
    if (split.count(6) != 0) return 1;
    split.n = 4;
    split.cpu = 2;
    if (split.count(6) != 2) return 1;
    int regs[4]{}, devices = 0;
    __cpuidex(regs,7,0);
    if ((regs[1]&0x120)!=0x120 || cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
    std::mt19937 rng(1214);
    uint64_t* grid;
    check(cudaMalloc(&grid, grid_words * sizeof(uint64_t)));
    check(cudaMemcpy(grid,iq1s_grid,sizeof(iq1s_grid),cudaMemcpyHostToDevice));
    check(cudaMemcpy(grid+iq2xxs_offset,iq2xxs_grid,sizeof(iq2xxs_grid),cudaMemcpyHostToDevice));
    check(cudaMemcpy(grid+iq2xs_offset,iq2xs_grid,sizeof(iq2xs_grid),cudaMemcpyHostToDevice));
    bool ok = true;
    for (int type : {41,19,16,17,29}) {
        ok &= run(type,5120,4608,grid,rng);
        ok &= run(type,2304,5120,grid,rng);
    }
    check(cudaFree(grid));
    return ok ? 0 : 1;
}

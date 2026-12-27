#pragma once
#include "hybrid.hpp"
#include <cuda_fp16.h>
namespace {
__device__ float half_scale(const uint8_t* p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}

// A single owner per output preserves the AVX2 lookup kernel's 32-element FMA chain.
__global__ void q1_rows(const uint8_t* w, const uint8_t* x, int n, int rows, float* out, const pedal::hybrid::Task* task = nullptr, int part = 0) {
    if (task) {
        int k = blockIdx.y;
        if (k >= task->count) return;
        w = task->matrix[k];
        x = task->x[part ? k : 0];
        out += k * pedal::hybrid::width;
    }
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    w += row * (n / 128) * 18;
    float sum = 0.f;
    for (int b = 0; b < n / 128; ++b, w += 18) {
        const float dw = half_scale(w);
        #pragma unroll
        for (int g = 0; g < 4; ++g, x += 34) {
            int dot = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned bits = (w[2 + 4*g + j/2] >> (4*(j%2))) & 15;
                // Expand the four low bits to signed byte coefficients {-1, +1}.
                const unsigned ones = (bits * 0x204081u) & 0x01010101u;
                const unsigned signs = __vsub4(ones << 1, 0x01010101u);
                const auto* a = x + 2 + 4*j;
                const unsigned bytes = a[0] | (unsigned(a[1])<<8) | (unsigned(a[2])<<16) | (unsigned(a[3])<<24);
                dot = __dp4a(int(signs), int(bytes), dot);
            }
            sum = __fmaf_rn(__fmul_rn(dw, half_scale(x)), float(dot), sum);
        }
    }
    out[row] = sum;
}

// Each group of eight threads reproduces one AVX2 result. VPSIGNB wraps -(-128).
__global__ void iq_rows(const uint8_t* w, const uint8_t* x, const uint64_t* grid,
                        int n, int rows, float* out, const pedal::hybrid::Task* task = nullptr, int part = 0) {
    if (task) {
        int k = blockIdx.y;
        if (k >= task->count) return;
        w = task->matrix[k];
        x = task->x[part ? k : 0];
        out += k * pedal::hybrid::width;
    }
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = tid / 8, lane = tid % 8;
    if (row >= rows) return;
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    w += row * (n / 256) * 50;
    float accum = 0.f, correction = 0.f;
    for (int b = 0; b < n / 256; ++b, w += 50, x += 292) {
        const auto* hi = reinterpret_cast<const uint16_t*>(w + 34);
        int sum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned h = hi[j];
            const unsigned id = w[2 + 4*j + lane/2] | (((h >> (3*(lane/2))) & 7) << 8);
            const unsigned code = unsigned(grid[id] >> (32*(lane%2)));
            const unsigned a = reinterpret_cast<const unsigned*>(x + 4)[8*j+lane];
            const unsigned wrap = __vcmpeq4(a, 0x80808080u) & __vcmpeq4(code, 0xffffffffu);
            int dot = __dp4a(int(code), int(a), 0) - 32*__popc(wrap);
            sum += dot * int(1 + ((h >> 11) & 14));
        }
        const auto* totals = reinterpret_cast<const int16_t*>(x + 260);
        const unsigned h = hi[lane];
        const int scale = int(1 + ((h >> 11) & 14)) * (h & 32768 ? -1 : 1);
        int delta = (totals[2*lane] + totals[2*lane+1]) * scale;
        for (int i = 4; i; i /= 2) delta += __shfl_xor_sync(mask, delta, i, 8);
        const float d = __fmul_rn(*reinterpret_cast<const float*>(x), half_scale(w));
        accum = __fmaf_rn(d, float(sum), accum);
        correction = __fadd_rn(correction, __fmul_rn(d, float(delta)));
    }
    for (int i = 4; i; i /= 2) accum = __fadd_rn(accum, __shfl_xor_sync(mask, accum, i, 8));
    if (!lane) out[row] = __fadd_rn(accum, __fmul_rn(0.125f, correction));
}

// Additional 1214 projections. Keep the CPU's four signed products per AVX2
// lane, including the signed-byte negation of -128 and the final reduction.
constexpr int iq2xxs_offset = 2048, iq2xs_offset = iq2xxs_offset + 256;
constexpr int grid_words = iq2xs_offset + 512;
__device__ unsigned sign_bytes(unsigned a, unsigned negative) {
    return __vsub4(a ^ negative, negative);
}
template<int Type>
__global__ void mixed_rows(const uint8_t* w, const uint8_t* x, const uint64_t* grid,
                           int n, int rows, float* out,
                           const pedal::hybrid::Task* task = nullptr, int part = 0) {
    if (task) {
        const int k = blockIdx.y;
        if (k >= task->count) return;
        w = task->matrix[k];
        x = task->x[part ? k : 0];
        out += k * pedal::hybrid::width;
    }
    constexpr int bytes = Type == 29 ? 56 : Type == 16 ? 66 : 74;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = tid / 8, lane = tid % 8, group = lane / 2;
    if (row >= rows) return;
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    w += row * (n / 256) * bytes;
    float accum = 0.f, bias = 0.f;
    for (int b = 0; b < n / 256; ++b, w += bytes, x += 292) {
        int dot = 0, correction = 0;
        const auto* scales = reinterpret_cast<const uint16_t*>(w + 48);
        float d;
        if constexpr (Type == 29) {
            unsigned h = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) h |= (scales[j] >> 12) << (4*j);
            d = __half2float(__ushort_as_half(h));
        } else d = half_scale(w);
        d = __fmul_rn(d, *reinterpret_cast<const float*>(x));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = 4*j + group;
            const unsigned a = reinterpret_cast<const unsigned*>(x + 4)[8*j+lane];
            if constexpr (Type == 29) {
                const unsigned hi = w[32+q/2] >> (4*(q%2));
                const unsigned idx = w[q] | ((hi & 7) << 8);
                const unsigned code = unsigned(grid[idx] >> (32*(lane%2)));
                const unsigned wrap = __vcmpeq4(a, 0x80808080u) & __vcmpeq4(code, 0xffffffffu);
                const int scale = 1 + 2 * ((scales[j/2] >> (3*(2*(j%2)+lane/4))) & 7);
                dot += scale * (__dp4a(int(code), int(a), 0) - 32*__popc(wrap));
                const unsigned delta = sign_bytes(a, hi & 8 ? ~0u : 0u);
                correction += scale * __dp4a(int(delta), 0x01010101, 0);
            } else {
                unsigned signs, idx, level;
                if constexpr (Type == 16) {
                    auto p = w + 2 + j*8;
                    const unsigned h = unsigned(p[4]) | (unsigned(p[5])<<8) |
                                       (unsigned(p[6])<<16) | (unsigned(p[7])<<24);
                    signs = (h >> (7*group)) & 127;
                    idx = iq2xxs_offset + p[group];
                    level = h >> 28;
                } else {
                    const unsigned h = reinterpret_cast<const uint16_t*>(w+2)[q];
                    signs = h >> 9;
                    idx = iq2xs_offset + (h & 511);
                    level = (w[66+j] >> (4*(lane/4))) & 15;
                }
                signs |= (__popc(signs) & 1) << 7;
                const unsigned bits = (signs >> (4*(lane%2))) & 15;
                const unsigned negative = __vcmpeq4((bits * 0x204081u) & 0x01010101u, 0x01010101u);
                const auto code = unsigned(grid[idx] >> (32*(lane%2)));
                dot += int(2*level+1) * __dp4a(int(code),int(sign_bytes(a,negative)),0);
            }
        }
        accum = __fmaf_rn(d,float(dot),accum);
        if constexpr (Type == 29) bias = __fmaf_rn(d,float(correction),bias);
    }
    for (int i = 4; i; i /= 2) {
        accum = __fadd_rn(accum, __shfl_xor_sync(mask,accum,i,8));
        if constexpr (Type == 29) bias = __fadd_rn(bias, __shfl_xor_sync(mask,bias,i,8));
    }
    if (!lane) out[row] = Type == 29 ? __fadd_rn(accum,__fmul_rn(bias,0.125f)) : __fmul_rn(accum,0.125f);
}

}

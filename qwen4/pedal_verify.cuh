// One CTA per routed row. Device hits need no host data. Block zero
// acknowledges the ring even when every row is a hit, so that completion
// of the kernel never lets the next layer overwrite unpublished inputs.
__global__ void pedal_stage_kernel(const volatile uint32_t* flag, uint32_t ring,
        const float4* cpu, const float4* gpu, const int32_t* dst, const int32_t* count, float4* out) {
    const int row = blockIdx.x;
    __shared__ int resident;
    if (threadIdx.x < 32) {
        bool found = false;
        for (int i = threadIdx.x; i < *count; i += 32) found |= dst[i] == row;
        const int hit = __any_sync(0xffffffffu, found);
        if (threadIdx.x == 0) {
            if (!hit || row == 0) {
                while (*flag < ring) __nanosleep(64);
                __threadfence_system();
            }
            resident = hit;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        const int j = row * 512 + i;
        float4 v;
        if (resident) {
            const float4 h = gpu[j];
            v = make_float4(__fadd_rn(0.f, h.x), __fadd_rn(0.f, h.y),
                            __fadd_rn(0.f, h.z), __fadd_rn(0.f, h.w));
        } else {
            asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(cpu + j) : "memory");
        }
        out[j] = v;
    }
}

bool pedal_stage_rows(const uint32_t* flag, uint32_t ring, const float* cpu, const float* gpu,
        const int32_t* dst, const int32_t* count, float* out, int n, void* stream) {
    pedal_stage_kernel<<<n * 8, 256, 0, (cudaStream_t)stream>>>(
        flag, ring, (const float4*)cpu, (const float4*)gpu, dst, count, (float4*)out);
    return cudaPeekAtLastError() == cudaSuccess;
}

// Included in strata::kernels. A tile belongs to one token, with eight routed
// rows of 2048 floats. No CPU row (including its padding) may be read until
// the producer has published this layer's ring value.
__global__ void pedal_verify_tile(const volatile uint32_t* flag, uint32_t ring,
        const float4* cpu, const float4* gpu, const int32_t* dst, const int32_t* count,
        const float* weights, const float4* shared, float4* out) {
    constexpr int stride = 2048 / 4;
    const int t = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int start = t * 8 * stride + col;
    __shared__ unsigned mask;
    if (threadIdx.x < 32) {
        unsigned bits = 0;
        for (int i = threadIdx.x; i < *count; i += 32) {
            const int row = dst[i];
            if (row / 8 == t) bits |= 1u << (row % 8);
        }
        for (int delta = 16; delta; delta >>= 1)
            bits |= __shfl_down_sync(0xffffffffu, bits, delta);
        if (threadIdx.x == 0) mask = bits;
    }
    __syncthreads();
    // Only device-resident results can be staged while the CPU is working.
    float4 rows[8];
    float w[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        w[k] = weights[t * 8 + k];
        if (mask & (1u << k)) {
            const float4 x = gpu[start + k * stride];
            rows[k] = make_float4(__fadd_rn(0.f, x.x), __fadd_rn(0.f, x.y),
                                  __fadd_rn(0.f, x.z), __fadd_rn(0.f, x.w));
        }
    }
    const float4 s = shared[t * stride + col];
    if (threadIdx.x == 0) {
        while (*flag < ring) __nanosleep(64);
        __threadfence_system();
    }
    __syncthreads();
    // Use the same rank order, first rounded multiply and final shared add
    // as native_moe_combine_multi_hits_added. Never sum the hits separately.
    float4 sum;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float4 p;
        if (mask & (1u << k)) p = rows[k];
        else {
            asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                : "=f"(p.x), "=f"(p.y), "=f"(p.z), "=f"(p.w)
                : "l"(cpu + start + k * stride) : "memory");
        }
        if (k == 0) {
            sum = make_float4(__fmul_rn(p.x, w[k]), __fmul_rn(p.y, w[k]),
                              __fmul_rn(p.z, w[k]), __fmul_rn(p.w, w[k]));
        } else {
            sum.x = __fmaf_rn(p.x, w[k], sum.x);
            sum.y = __fmaf_rn(p.y, w[k], sum.y);
            sum.z = __fmaf_rn(p.z, w[k], sum.z);
            sum.w = __fmaf_rn(p.w, w[k], sum.w);
        }
    }
    out[t * stride + col] = make_float4(__fadd_rn(sum.x,s.x), __fadd_rn(sum.y,s.y),
                                        __fadd_rn(sum.z,s.z), __fadd_rn(sum.w,s.w));
}

bool pedal_verify_merge(const uint32_t* flag, uint32_t ring, const float* cpu, const float* gpu,
        const int32_t* dst, const int32_t* count, const float* weights, const float* shared,
        float* out, int n, void* stream) {
    pedal_verify_tile<<<dim3(4, n), 128, 0, (cudaStream_t)stream>>>(flag, ring,
        (const float4*)cpu, (const float4*)gpu, dst, count, weights, (const float4*)shared, (float4*)out);
    return cudaPeekAtLastError() == cudaSuccess;
}

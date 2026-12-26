// Included within strata::kernels by verify_kernels.cu and the standalone test.
// Offsets and strides in uint4 units. Keep the source list immutable until
// both copies complete. Blocks stripe a single expert at a time.
__global__ void pedal_fetch_range_kernel(const unsigned long long* src, const int32_t* count,
        uint4* stage, int stride, int begin, int end, const unsigned long long* dst,
        unsigned long long* ready) {
    for (int k = 0; k < *count; ++k) {
        auto* to = dst[k] ? reinterpret_cast<uint4*>(dst[k]) : stage + k * stride;
        // The prefix completion event publishes both its bytes and this table.
        if (ready && blockIdx.x == 0 && threadIdx.x == 0)
            ready[k] = reinterpret_cast<unsigned long long>(to);
        const auto* from = reinterpret_cast<const uint4*>(src[k]);
        if (to == from) continue;
        for (int i = begin + blockIdx.x * blockDim.x + threadIdx.x; i < end; i += blockDim.x * gridDim.x)
            to[i] = from[i];
    }
}

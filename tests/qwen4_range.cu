#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cmath>
#include <atomic>
#include <thread>
#include <chrono>
namespace strata::kernels {
#include "pedal_range.cuh"
#include "pedal_verify.cuh"
}

#define CHECK(call) do { auto rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(rc)); return 1; } } while (0)

static int check_verify() {
    constexpr int N = 2048, rows = 40;
    uint32_t *flag, *mapped_flag;
    float *cpu, *mapped, *gpu, *weights, *shared, *out;
    int32_t *count, *dst;
    CHECK(cudaHostAlloc(&cpu, rows*N*4, cudaHostAllocMapped));
    CHECK(cudaHostAlloc(&flag, 4, cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer(&mapped_flag, flag, 0));
    CHECK(cudaHostGetDevicePointer(&mapped, cpu, 0));
    CHECK(cudaMalloc(&gpu, rows*N*4));
    CHECK(cudaMalloc(&weights, rows*4));
    CHECK(cudaMalloc(&shared, 5*N*4));
    CHECK(cudaMalloc(&out, (rows*N+8)*4));
    CHECK(cudaMalloc(&dst, rows*4));
    CHECK(cudaMalloc(&count, 4));
    std::vector<float> h(rows*N), c(rows*N), w(rows), s(5*N), ref(rows*N+8), actual(ref);
    for (int i=0; i<rows*N; ++i) {
        h[i] = i%19 ? (i*61%193-97)*0.00213f : -0.f;
        c[i] = i%19 ? (i*71%197-98)*0.0219f : -0.f;
    }
    for (int i=0; i<rows; ++i) w[i] = (i%11+1)*0.0371f;
    for (int i=0; i<5*N; ++i) s[i] = i%19 ? (i%233-116)*0.00341f : -0.f;
    CHECK(cudaMemcpy(gpu, h.data(), rows*N*4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(weights, w.data(), rows*4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(shared, s.data(), 5*N*4, cudaMemcpyHostToDevice));
    for (int n=2; n<=5; ++n) for (int pattern=0; pattern<5; ++pattern) {
        int idx[rows], nh=0;
        bool hit[rows]{};
        for (int i=n*8-1; i>=0; --i) {
            hit[i] = pattern==1 || (pattern>1 && (i+pattern)%pattern != 0);
            if (hit[i]) idx[nh++]=i;
        }
        CHECK(cudaMemcpy(dst,idx,nh*4,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(count,&nh,4,cudaMemcpyHostToDevice));
        std::fill(ref.begin(),ref.end(),-123.45f);
        CHECK(cudaMemcpy(out,ref.data(),ref.size()*4,cudaMemcpyHostToDevice));
        for (int i=0; i<n*N; ++i) {
            const int base=i/N*8;
            float sum=0.f;
            for (int k=base; k<base+8; ++k) {
                int j=k*N+i%N;
                float x=hit[k] ? 0.f+h[j] : c[j];
                sum=k==base ? x*w[k] : std::fma(x,w[k],sum);
            }
            ref[i+4]=sum+s[i];
        }
        std::memset(cpu,0xff,rows*N*4);
        *flag=7;
        if (!strata::kernels::pedal_verify_merge(mapped_flag,8,mapped,gpu,dst,count,weights,shared,out+4,n,nullptr))
            return 3;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        for (int i=0; i<n*8; ++i) if (!hit[i]) std::memcpy(cpu+i*N,c.data()+i*N,N*4);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *reinterpret_cast<volatile uint32_t*>(flag)=8;
        CHECK(cudaMemcpy(actual.data(),out,actual.size()*4,cudaMemcpyDeviceToHost));
        if (std::memcmp(ref.data(), actual.data(), ref.size()*4)) {
            std::fprintf(stderr,"mapped mismatch n=%d hits=%d\n",n,nh);
            return 4;
        }
        std::fill(ref.begin(),ref.end(),-123.45f);
        CHECK(cudaMemcpy(out,ref.data(),ref.size()*4,cudaMemcpyHostToDevice));
        std::memset(cpu,0xff,rows*N*4);
        *flag=9;
        if (!strata::kernels::pedal_stage_rows(mapped_flag,10,mapped,gpu,dst,count,out+4,n,nullptr))
            return 5;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto early = cudaStreamQuery(nullptr);
        for (int i=0; i<n*8; ++i) {
            if (!hit[i]) std::memcpy(cpu+i*N,c.data()+i*N,N*4);
            for (int j=i*N; j<(i+1)*N; ++j) ref[4+j]=hit[i] ? 0.f+h[j] : c[j];
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *reinterpret_cast<volatile uint32_t*>(flag)=10;
        CHECK(cudaMemcpy(actual.data(),out,actual.size()*4,cudaMemcpyDeviceToHost));
        if (early!=cudaErrorNotReady || std::memcmp(ref.data(),actual.data(),ref.size()*4)) {
            std::fprintf(stderr,"staging mismatch n=%d hits=%d early=%d\n",n,nh,int(early));
            return 6;
        }
    }
    CHECK(cudaFree(gpu)); CHECK(cudaFree(weights)); CHECK(cudaFree(shared));
    CHECK(cudaFree(out)); CHECK(cudaFree(dst)); CHECK(cudaFree(count));
    CHECK(cudaFreeHost(cpu)); CHECK(cudaFreeHost(flag));
    std::puts("20 CUDA mapped combine checks passed");
    std::puts("20 CUDA staging checks passed");
    return 0;
}

int main() {
    constexpr int bytes = 1703936, cut = 1114112, total = 7 * bytes;
    using Address = unsigned long long;
    uint8_t *host, *mapped, *gpu;
    int32_t* count;
    Address* plan;
    CHECK(cudaHostAlloc(&host, 2 * bytes, cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer(&mapped, host, 0));
    CHECK(cudaMalloc(&gpu, total));
    CHECK(cudaMalloc(&count, sizeof(int32_t)));
    CHECK(cudaMalloc(&plan, 12 * sizeof(Address)));
    for (int i = 0; i < 2 * bytes; ++i) host[i] = uint8_t((i * 37 + i / 65537) % 251);
    const Address addresses[] = {
        Address(mapped), Address(mapped + bytes), Address(gpu + 4 * bytes), Address(gpu + 5 * bytes),
        0, Address(gpu + 6 * bytes), Address(gpu + 4 * bytes), 0,
    };
    CHECK(cudaMemcpy(plan, addresses, sizeof(addresses), cudaMemcpyHostToDevice));
    std::vector<uint8_t> output(total), expected(total);
    for (int blocks : {8, 20, 32}) for (int n : {0, 1, 4}) {
        CHECK(cudaMemcpy(count, &n, sizeof(n), cudaMemcpyHostToDevice));
        CHECK(cudaMemset(plan + 8, 0, 4 * sizeof(Address)));
        std::memset(expected.data(), 0xff, total);
        std::memcpy(expected.data() + 4 * bytes, host, 2 * bytes);
        CHECK(cudaMemcpy(gpu, expected.data(), total, cudaMemcpyHostToDevice));
        for (int end : {cut, bytes}) {
            strata::kernels::pedal_fetch_range_kernel<<<blocks, 256>>>(plan, count, (uint4*)gpu,
                bytes / 16, end == cut ? 0 : cut / 16, end / 16, plan + 4, end == cut ? plan + 8 : nullptr);
            CHECK(cudaGetLastError());
            Address table[12];
            CHECK(cudaMemcpy(table, plan, sizeof(table), cudaMemcpyDeviceToHost));
            if (std::memcmp(table, addresses, sizeof(addresses))) return 3;
            for (int k = 0; k < 4; ++k) {
                const Address dst = addresses[k+4] ? addresses[k+4] : Address(gpu + k * bytes);
                if (table[k+8] != (k < n ? dst : 0)) return 4;
            }
            CHECK(cudaMemcpy(output.data(), gpu, total, cudaMemcpyDeviceToHost));
            if (n > 0) std::memcpy(expected.data(), host, end);
            if (n > 1) std::memcpy(expected.data() + 6 * bytes, host + bytes, end);
            if (n > 3) std::memcpy(expected.data() + 3 * bytes, host + bytes, end);
            if (output != expected) {
                std::fprintf(stderr, "range mismatch blocks=%d n=%d end=%d\n", blocks, n, end);
                return 2;
            }
        }
    }
    CHECK(cudaFree(plan));
    CHECK(cudaFree(count));
    CHECK(cudaFree(gpu));
    CHECK(cudaFreeHost(host));
    std::puts("18 CUDA range checks passed");
    return check_verify();
}

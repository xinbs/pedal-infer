#include "hot_rows.cuh"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

namespace pedal::hybrid {
namespace {
// Same stream as route publication and wait_seq. A skipped job is released by
// the normal CPU response. A subsequent route cannot overwrite this mailbox
// until both projections and wait_seq have retired.
__global__ void receive(Mail* m, Task* job, const unsigned* response, unsigned seq, int words, int part) {
    const int lane = threadIdx.x;
    if (!lane) {
        while (*(volatile unsigned*)&m->ready != seq && *(volatile const unsigned*)response != seq)
            __nanosleep(200);
        __threadfence_system();
        job->count = *(volatile unsigned*)&m->ready == seq ? m->data.count : 0;
    }
    __syncthreads();
    int n = job->count;
    if (!n) return;
    if (lane < n) job->matrix[lane] = m->data.matrix[lane];
    for (int k = 0; k < (part ? n : 1); ++k) {
        auto src = reinterpret_cast<const unsigned*>(m->data.x[k]);
        auto dst = reinterpret_cast<unsigned*>(job->x[k]);
        for (int j = lane; j < words; j += blockDim.x) dst[j] = src[j];
    }
}
__global__ void signal_done(Mail* m, unsigned seq) {
    __threadfence_system();
    *(volatile unsigned*)&m->done = seq;
}
}
bool Exchange::allocate(size_t total) {
    size_t avail, cap;
    if (cudaMemGetInfo(&avail, &cap) != cudaSuccess || avail < total + (320ull << 20)) {
        std::fprintf(stderr, "pedal hybrid: insufficient headroom, staying on CPU\n");
        return false;
    }
    if ((mode >= 3 && (cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking) != cudaSuccess ||
                       cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming) != cudaSuccess)) ||
        cudaHostAlloc(&mail, 2 * sizeof(Mail), cudaHostAllocMapped) != cudaSuccess ||
        cudaMalloc(&work, sizeof(Task)) != cudaSuccess ||
        cudaMalloc(&grid, grid_words * sizeof(uint64_t)) != cudaSuccess ||
        cudaMemcpy(grid, iq1s_grid, sizeof(iq1s_grid), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(grid + iq2xxs_offset, iq2xxs_grid, sizeof(iq2xxs_grid), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(grid + iq2xs_offset, iq2xs_grid, sizeof(iq2xs_grid), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMalloc(&weights, total) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "pedal hybrid: allocation failed, staying on CPU\n");
        return false;
    }
    std::memset(mail, 0, 2 * sizeof(Mail));
    const char* names[] = {"off", "check", "run", "overlap", "verify"};
    std::fprintf(stderr, "pedal hybrid: %s %zu MiB\n", names[mode], (total + borrowed) >> 20);
    std::fprintf(stderr, "pedal cache: slots=%d extended=%d\n", slots, int(extended));
    return true;
}
Exchange::~Exchange() {
    if (calls) report();
    if (profile && calls) {
        for (auto& stamp : stamps) if (stamp.begin) {
            collect(stamp);
            for (auto e : {stamp.begin, stamp.end, stamp.before, stamp.after}) cudaEventDestroy(e);
        }
        std::fprintf(stderr, "pedal upload: host_ms=%.4f copy_ms=%.4f dependency_ms=%.4f\n",
                     submit_ms, transfer_ms, dependency_ms);
        for (int i = 0; i < layers; ++i) for (int p = 0; p < 2; ++p) {
            const auto& a = timing[i][p];
            if (a.calls) std::fprintf(stderr, "pedal phase %d %d %llu %llu %.5f %.5f %.5f\n",
                                     i, p, a.calls, a.hits, a.cpu, a.wait, a.post);
        }
    }
    if (uploaded) cudaEventDestroy(uploaded);
    if (upload) cudaStreamDestroy(upload);
    if (weights) cudaFree(weights);
    if (grid) cudaFree(grid);
    if (work) cudaFree(work);
    if (mail) cudaFreeHost(mail);
}
void Exchange::collect(Stamp& s) {
    if (!s.active) return;
    float copy, dependency;
    if (cudaEventElapsedTime(&copy, s.begin, s.end) != cudaSuccess ||
        cudaEventElapsedTime(&dependency, s.before, s.after) != cudaSuccess) fail("upload timing");
    transfer_ms += copy;
    dependency_ms += dependency;
    s.active = false;
}
void Exchange::record_upload(int i, cudaStream_t stream, bool begin) {
    auto& s = stamps[i];
    if (begin) {
        if (!s.begin) {
            for (auto e : {&s.begin, &s.end, &s.before, &s.after})
                if (cudaEventCreate(e) != cudaSuccess) fail("timing event");
        }
        // The CPU has acknowledged consumption of the previous update.
        collect(s);
        if (cudaEventRecord(s.begin, upload) != cudaSuccess) fail("upload start");
    } else {
        if (cudaEventRecord(s.after, stream) != cudaSuccess)
            fail("upload finish");
        s.active = true;
    }
}
void Exchange::report() const {
    std::fprintf(stderr, "pedal hybrid stats: layers=%llu gu=%llu down=%llu checked=%llu upload_mib=%llu\n",
                 calls, hits[0], hits[1], checked, traffic.load() >> 20);
}
void Exchange::enqueue(int i, unsigned seq, const unsigned* response, cudaStream_t stream) {
    for (int p = 0; p < 2; ++p) {
        const int type = p ? state[i].down : state[i].gate;
        if (p ? state[i].stride == state[i].gu_bytes : !state[i].gu_bytes) continue;
        const int n = p ? hidden : width, rows = p ? width : 2 * hidden;
        const int words = (type == 41 ? n / 32 * 34 : n / 256 * 292) / 4;
        auto m = mail + p;
        receive<<<1,256,0,stream>>>(m, work, response, seq, words, p);
        const dim3 blocks((rows+15)/16,limit_for(type));
        if (type == 16)
            mixed_rows<16><<<blocks,128,0,stream>>>(nullptr,nullptr,grid,n,rows,m->y[0],work,p);
        else if (type == 17)
            mixed_rows<17><<<blocks,128,0,stream>>>(nullptr,nullptr,grid,n,rows,m->y[0],work,p);
        else if (type == 29)
            mixed_rows<29><<<blocks,128,0,stream>>>(nullptr,nullptr,grid,n,rows,m->y[0],work,p);
        else if (type == 19)
            iq_rows<<<blocks,128,0,stream>>>(nullptr,nullptr,grid,n,rows,m->y[0],work,p);
        else
            q1_rows<<<dim3((rows+127)/128,limit_for(type)),128,0,stream>>>(nullptr,nullptr,n,rows,m->y[0],work,p);
        signal_done<<<1,1,0,stream>>>(m,seq);
        if (cudaPeekAtLastError() != cudaSuccess) fail("dispatch");
    }
}
void Exchange::wait(int part) {
    auto start = std::chrono::steady_clock::now();
    unsigned spins = 0;
    while (*(volatile unsigned*)&mail[part].done != current) {
        if ((++spins & 16383u) == 0) {
            if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(900))
                fail("response timeout");
            std::this_thread::yield();
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}
void Exchange::finish(int part, const Split& r, float* dst, float limit) {
    if (profile && current) {
        auto& a = timing[layer][part];
        ++a.calls;
        a.hits += r.n;
        a.cpu += std::chrono::duration<double,std::milli>(Clock::now()-started).count();
    }
    if (!r.n) return;
    const auto begin = profile ? Clock::now() : Clock::time_point{};
    wait(part);
    const auto ready = profile ? Clock::now() : Clock::time_point{};
    for (int k = 0; k < r.n; ++k) {
        auto v = mail[part].y[k];
        const int n = part ? width : hidden;
        if (!part) for (int j = 0; j < hidden; ++j) {
            float g = v[j], u = v[j+hidden];
            if (limit > 0.f) {
                g = g < limit ? g : limit;
                u = u < -limit ? -limit : (u > limit ? limit : u);
            }
            v[j] = g / (1.f + std::exp(-g)) * u;
        }
        float* out = dst + r.rows[k] * n;
        if (mode == 1 || mode == 4) {
            if (std::memcmp(out, v, n*sizeof(float))) {
                std::fprintf(stderr,"pedal hybrid mismatch at layer %d projection %d\n", layer, part);
                fail("shadow comparison");
            }
            checked += n;
        } else std::memcpy(out, v, n*sizeof(float));
    }
    if (profile) {
        auto& a = timing[layer][part];
        a.wait += std::chrono::duration<double,std::milli>(ready-begin).count();
        a.post += std::chrono::duration<double,std::milli>(Clock::now()-ready).count();
    }
}
}

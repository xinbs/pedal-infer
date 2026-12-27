#pragma once
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <thread>

namespace pedal::hybrid {
constexpr int max_slots = 10, layers = 40, width = 5120, hidden = 2304;
constexpr int max_hot = 6;
struct Task {
    const uint8_t* matrix[max_hot];
    int count;
    alignas(16) uint8_t x[max_hot][6144];
};
struct Mail {
    Task data;
    alignas(64) unsigned ready;
    alignas(64) unsigned done;
    alignas(64) float y[max_hot][width];
};
struct State {
    int gate = 0, down = 0, gu_bytes = 0, stride = 0;
    uint8_t* base = nullptr;
    bool borrowed = false;
    int resident[max_slots];
    // One producer (CPU lane), one consumer (main CUDA submission thread).
    std::atomic<bool> changed{false};
    unsigned issued = 0;
    std::atomic<unsigned> retired{0};
    int wanted[max_slots], votes[384]{}, age = 0;
};
struct Scratch {
    struct Region {
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
    };
    Region rows, ring;
};
struct Ticket {
    std::atomic<unsigned> seq{0};
    int ids[max_slots];
};
struct Split {
    int n = 0, cpu = 0, cold[6], rows[max_hot];
    bool dispatch = false;
    int count(int original) const { return dispatch ? cpu : original; }
};
class Exchange {
    using Clock = std::chrono::steady_clock;
    struct Timing {
        uint64_t calls = 0, hits = 0;
        double cpu = 0, wait = 0, post = 0;
    };
    Timing timing[layers][2]{};
    Clock::time_point started;
    bool profile = false;
    bool extended = false;
    int slots = 7;
    double submit_ms = 0, dependency_ms = 0, transfer_ms = 0;
    struct Stamp {
        cudaEvent_t begin{}, end{}, before{}, after{};
        bool active = false;
    } stamps[layers];
    void record_upload(int layer, cudaStream_t stream, bool begin);
    void collect(Stamp& stamp);
    Mail* mail = nullptr;
    Task* work = nullptr;
    uint64_t* grid = nullptr;
    uint8_t* weights = nullptr;
    cudaStream_t upload = nullptr;
    cudaEvent_t uploaded = nullptr;
    State state[layers];
    Ticket ticket[64];
    unsigned current = 0;
    int layer = -1, mode = 0;
    bool attempted = false;
    uint64_t calls = 0, hits[2]{}, checked = 0;
    std::atomic<uint64_t> traffic{0};
    size_t borrowed = 0;
    bool in_prompt = false;
    int limit_for(int type) const {
        return borrowed && slots >= 10 ? max_hot : (type == 41 ? 3 : 4);
    }
    bool allocate(size_t total);
    void wait(int part);
    void report() const;
public:
    ~Exchange();
    // The inference thread serializes prompts and decode. The warm-up thread
    // is excluded by the model's warm_mu when lending the allocation.
    struct Prompt {
        Exchange& x;
        explicit Prompt(Exchange& owner) : x(owner) {
            x.in_prompt = true;
            if (!x.borrowed) return;
            if (cudaDeviceSynchronize() != cudaSuccess) fail("drain decode");
            int evicted = 0;
            for (auto& c : x.state) if (c.borrowed) {
                for (int j = 0; j < x.slots; ++j) {
                    evicted += c.resident[j] >= 0;
                    c.resident[j] = -1;
                }
            }
            std::fprintf(stderr, "pedal prompt: invalidated=%d\n", evicted);
        }
        ~Prompt() {
            if (x.borrowed && cudaDeviceSynchronize() != cudaSuccess) fail("drain prompt");
            x.in_prompt = false;
        }
    };
    template<class Format, class Workspace>
    bool init(Format format, Workspace workspace) {
        if (in_prompt) return false;
        if (attempted) return weights != nullptr;
        attempted = true;
        const auto* opt = std::getenv("PEDAL_DS_HYBRID");
        if (!opt) return false;
        if (!std::strcmp(opt, "check")) mode = 1;
        else if (!std::strcmp(opt, "run")) mode = 2;
        else if (!std::strcmp(opt, "overlap")) mode = 3;
        else if (!std::strcmp(opt, "verify")) mode = 4;
        else return false;
        if (auto n = std::getenv("PEDAL_DS_HYBRID_SLOTS")) {
            slots = std::atoi(n);
            if (slots < 1 || slots > max_slots) fail("slot count");
        }
        profile = std::getenv("PEDAL_DS_HYBRID_TIMING") != nullptr;
        if (auto opt_all = std::getenv("PEDAL_DS_HYBRID_ALL"))
            extended = !std::strcmp(opt_all, "1");
        size_t total = 0;
        for (int i = 0; i < layers; ++i) {
            State& c = state[i];
            std::fill_n(c.resident, slots, -1);
            c.gate = format(i, 0);
            if (c.gate != format(i, 1)) return false;
            c.down = format(i, 2);
            auto bytes = [this](int t) {
                int block = t == 19 ? 50 : t == 41 ? 36 : 0;
                if (extended && !block) block = t == 16 ? 66 : t == 17 ? 74 : t == 29 ? 56 : 0;
                return block * (width * hidden / 256);
            };
            c.gu_bytes = 2 * bytes(c.gate);
            c.stride = c.gu_bytes + bytes(c.down);
            total += size_t(c.stride) * slots;
        }
        if (!total) return false;
        const char* loan = std::getenv("PEDAL_DS_HYBRID_LOAN");
        if (loan && !std::strcmp(loan, "1")) {
            const Scratch scratch = workspace();
            size_t capacity = 0;
            // Neither region owns its memory. Never span allocations, and
            // keep at least one layer in the private cudaMalloc allocation.
            for (auto region : {scratch.rows, scratch.ring}) {
                if (!region.ptr) continue;
                capacity += region.bytes;
                for (auto& c : state) {
                    const size_t n = size_t(c.stride) * slots;
                    if (!c.borrowed && n && n <= region.bytes && borrowed + n < total) {
                        c.base = region.ptr;
                        c.borrowed = true;
                        region.ptr += n;
                        region.bytes -= n;
                        borrowed += n;
                    }
                }
            }
            std::fprintf(stderr, "pedal loan: workspace=%zu used=%zu private=%zu\n",
                         capacity, borrowed, total - borrowed);
        }
        if (!allocate(total - borrowed)) {
            borrowed = 0;
            return false;
        }
        size_t offset = 0;
        for (auto& c : state) {
            if (c.borrowed) continue;
            c.base = weights + offset;
            offset += size_t(c.stride) * slots;
        }
        return true;
    }
    template<class Read>
    bool prepare(int i, unsigned seq, cudaStream_t stream, Read read) {
        auto& c = state[i];
        if (!c.stride || !seq) return false;
        if (c.changed.load(std::memory_order_acquire) &&
            (!upload || c.issued == c.retired.load(std::memory_order_acquire))) {
            // observe() publishes only after both projections have finished.
            // A separate copy stream can overlap earlier layers of the next token.
            bool copied = false;
            auto begin = profile ? Clock::now() : Clock::time_point{};
            for (int j = 0; j < slots; ++j) {
                int& e = c.resident[j];
                if (std::find(c.wanted, c.wanted + slots, e) == c.wanted + slots) e = -1;
            }
            for (int j = 0; j < slots; ++j) {
                const int e = c.wanted[j];
                if (e < 0 || std::find(c.resident, c.resident + slots, e) != c.resident + slots) continue;
                if (!copied && profile && upload) record_upload(i, stream, true);
                int a = int(std::find(c.resident, c.resident + slots, -1) - c.resident);
                if (a == slots) std::abort();
                auto dst = c.base + a * c.stride;
                for (int p = 0; p < 3; ++p) {
                    int len = p < 2 ? c.gu_bytes / 2 : c.stride - c.gu_bytes;
                    if (!len) continue;
                    if (cudaMemcpyAsync(dst, read(e, p), len, cudaMemcpyHostToDevice,
                                        upload ? upload : stream) != cudaSuccess)
                        fail("weight upload");
                    copied = true;
                    dst += len;
                }
                traffic.fetch_add(c.stride, std::memory_order_relaxed);
                c.resident[a] = e;
            }
            if (copied && profile && upload && (cudaEventRecord(stamps[i].end, upload) != cudaSuccess ||
                                                 cudaEventRecord(stamps[i].before, stream) != cudaSuccess))
                fail("dependency start");
            if (copied && upload && (cudaEventRecord(uploaded, upload) != cudaSuccess ||
                                     cudaStreamWaitEvent(stream, uploaded, 0) != cudaSuccess))
                fail("weight dependency");
            if (copied && profile && upload) record_upload(i, stream, false);
            if (profile) submit_ms += std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
            c.changed.store(false, std::memory_order_release);
        }
        auto& t = ticket[seq % 64];
        c.issued = seq;
        std::copy_n(c.resident, slots, t.ids);
        t.seq.store(seq, std::memory_order_release);
        return true;
    }
    void enqueue(int i, unsigned seq, const unsigned* response, cudaStream_t stream);
    void enter(int i, unsigned seq) {
        layer = i;
        current = seq && ticket[seq % 64].seq.load(std::memory_order_acquire) == seq ? seq : 0;
    }
    void leave() { current = 0; }
    [[noreturn]] static void fail(const char* reason) {
        std::fprintf(stderr, "pedal hybrid failed: %s\n", reason);
        std::fflush(stderr);
        std::abort();
    }
    template<class Entries, class Act>
    Split submit(int i, int part, const Entries& ents, const int* order, Act act, size_t len) {
        Split r{};
        if (!current || layer != i || ents.size() != 6) return r;
        if (profile) started = Clock::now();
        auto& c = state[i];
        auto& t = ticket[current % 64];
        const int type = part ? c.down : c.gate;
        if (part ? c.stride == c.gu_bytes : !c.gu_bytes) return r;
        if (len > 6144 || len % 4) fail("activation shape");
        auto& m = mail[part];
        for (int j = 0; j < 6; ++j) {
            const int k = order ? order[j] : j;
            const auto& en = ents[k];
            if (en.n != 1 || en.tok[0] != 0) fail("unsupported layout");
            const int a = int(std::find(t.ids, t.ids + slots, en.e) - t.ids);
            if (a == slots || r.n >= limit_for(type)) {
                r.cold[r.cpu++] = k;
                continue;
            }
            m.data.matrix[r.n] = c.base + a * c.stride + (part ? c.gu_bytes : 0);
            if (part || !r.n) std::memcpy(m.data.x[r.n], act(en), len);
            r.rows[r.n++] = en.slot0;
        }
        hits[part] += r.n;
        m.data.count = r.n;
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile unsigned*)&m.ready = current;
        r.dispatch = mode != 1 && mode != 4 && r.n > 0;
        return r;
    }
    void finish(int part, const Split& r, float* dst, float limit);
    template<class Entries>
    void observe(const Entries& ents) {
        if (!current || ents.size() != 6) return;
        if (++calls % 2560 == 0) report();
        auto& c = state[layer];
        c.retired.store(current, std::memory_order_release);
        for (auto& e : ents) c.votes[e.e] += 16;
        if (++c.age % 8 != (4 + layer) % 8 || c.changed.load(std::memory_order_acquire)) return;
        int score[384];
        auto& t = ticket[current % 64];
        std::fill_n(c.wanted, slots, -1);
        // With the larger borrowed cache, keep a resident for one extra
        // vote to limit competition between uploads and CPU weight reads.
        const int bonus = borrowed && slots >= 10 ? 64 : 48;
        for (int e = 0; e < 384; ++e) {
            if (!c.votes[e]) continue;
            score[e] = c.votes[e] + (std::find(t.ids, t.ids + slots, e) != t.ids + slots ? bonus : 0);
            c.votes[e] /= 2;
            int j = 0;
            while (j < slots && c.wanted[j] >= 0 && score[c.wanted[j]] >= score[e]) ++j;
            if (j == slots) continue;
            for (int k = slots - 1; k > j; --k) c.wanted[k] = c.wanted[k - 1];
            c.wanted[j] = e;
        }
        c.changed.store(true, std::memory_order_release);
    }
};
}

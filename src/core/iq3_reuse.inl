// Included by expert_source.cpp on Windows CUDA builds only.
#include "strata/core/iq3_reuse.hpp"
namespace strata::core {
struct Iq3Reuse::State {
    static constexpr int Layers = 48;
    ExpertDispatch* drive = nullptr;
    const ArenaExpertSource* arena = nullptr;
    int capacity = 0;
    bool check = false;
    uint8_t* data = nullptr;
    uint64_t bytes[Layers]{}, offset[Layers + 1]{};
    Iq3ReuseLayer layers[Layers]{};
    Iq3ReuseLayer::Stats stats{};

    void patch(ExpertDispatch& d, int count, const int32_t* ids, const int64_t* first, uint64_t size,
               unsigned long long* src, unsigned long long* dst) {
        if (drive != &d || d.src != arena || count <= 0 || count > 40 ||
            d.layers < 0 || d.layers >= Layers || bytes[d.layers] != size || !src || !dst) return;
        int distinct[40];
        for (int i = 0; i < count; ++i) {
            distinct[i] = ids[first[i]];
            if (distinct[i] < 0 || distinct[i] >= 512 || !src[i]) return;
        }
        const auto base = (unsigned long long)(data + offset[d.layers]);
        layers[d.layers].apply(capacity, base, size, count, distinct, src, dst, stats);
    }

    // Used after the final commit of an unmeasured warm-up, never on the hot path.
    bool verify() const {
        std::vector<uint8_t> tmp;
        int checked = 0;
        uint64_t volume = 0;
        for (int l = 0; l < Layers; ++l) {
            tmp.resize(bytes[l]);
            for (int j = 0; j < capacity; ++j) {
                const int e = layers[l].entries[j].expert;
                if (e < 0) continue;
                const auto* raw = arena->blob_at(l, e);
                const auto* ptr = data + offset[l] + j * bytes[l];
                if (!raw || cudaMemcpy(tmp.data(), ptr, tmp.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    std::memcmp(tmp.data(), raw, tmp.size())) return false;
                ++checked;
                volume += tmp.size();
            }
        }
        std::fprintf(stderr, "iq3-reuse checked=%d bytes=%llu\n", checked, (unsigned long long)volume);
        return checked > 0;
    }
};
namespace { thread_local Iq3Reuse::State* reuse_active = nullptr; }
Iq3Reuse::~Iq3Reuse() {
    end();
    if (state_ && state_->data) cudaFree(state_->data);
    delete state_;
}
bool Iq3Reuse::init(ExpertDispatch& d, ArenaExpertSource& arena, int slots, bool check) {
    const auto& layout = kernels::cpu::expert_layout();
    if (state_ || slots < 1 || slots > Iq3ReuseLayer::MaxSlots || !layout.native ||
        layout.n_layers != 48 || layout.fmt.size() != 48 || d.n_expert != 512 ||
        d.src != &arena || !arena.mapped() || !d.host_res || !d.pool || d.usage.size() != 48 * 512 ||
        d.fetch_admit != 2 || d.fs || d.lookahead || d.peer || d.remote_count || !d.plan) return false;
    auto s = std::make_unique<State>();
    s->capacity = slots;
    s->drive = &d;
    s->arena = &arena;
    s->check = check;
    for (int i = 0; i < State::Layers; ++i) {
        const auto& f = layout.fmt[i];
        const uint64_t b = layout.blob_bytes(i);
        if (f.n_embd != 2560 || f.n_ff != 640 || f.had_d || f.tail_off ||
            !(f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22 || f.gu_type == 23) ||
            !(f.d_type == 20 || f.d_type == 42) || !b || (b & 255) || b > (4u << 20)) return false;
        s->bytes[i] = b;
        s->offset[i+1] = s->offset[i] + b * slots;
    }
    size_t free_b = 0, total = 0;
    const size_t size = s->offset[State::Layers];
    if (cudaMemGetInfo(&free_b, &total) != cudaSuccess || free_b < size + (1536ull << 20) ||
        cudaMalloc((void**)&s->data, size) != cudaSuccess) return false;
    std::fprintf(stderr, "iq3-reuse active slots=%d bytes=%llu before=%llu\n", slots,
                 (unsigned long long)size, (unsigned long long)free_b);
    state_ = s.release();
    return true;
}
void Iq3Reuse::begin(int n) {
    if (state_ && n >= 1 && n <= 4) reuse_active = state_;
}
void Iq3Reuse::end() {
    if (state_ && reuse_active == state_) reuse_active = nullptr;
}
bool Iq3Reuse::finish_request() {
    if (!state_) return true;
    auto& s = *state_;
    if (s.check && s.stats.filled) {
        if (!s.verify()) return false;
        s.check = false;
    }
    const auto& a = s.stats;
    std::fprintf(stderr, "iq3-reuse demand=%llu hits=%llu filled=%llu bypass=%llu full=%llu bytes=%llu saved=%llu\n",
                 (unsigned long long)a.demand, (unsigned long long)a.hits, (unsigned long long)a.filled,
                 (unsigned long long)a.bypass, (unsigned long long)a.full, (unsigned long long)a.bytes,
                 (unsigned long long)a.saved);
    s.stats = {};
    for (auto& l : s.layers) l = {};
    return true;
}
}

// Included once by the Qwen4 CUDA expert planner. Only the generic slot
// planner is shared with IQ3. State, eligibility and environment are separate.
#include "pedal_transfer.hpp"
#include "pedal_slots.hpp"
namespace strata::core {
struct PedalTransfer::State {
    static constexpr int Layers = 40;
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
        if (drive != &d || d.src != arena || count <= 0 || count > 64 ||
            d.layers < 0 || d.layers >= Layers || bytes[d.layers] != size || !src || !dst) return;
        int distinct[64];
        for (int i = 0; i < count; ++i) {
            distinct[i] = ids[first[i]];
            if (distinct[i] < 0 || distinct[i] >= 256 || !src[i]) return;
        }
        const auto base = (unsigned long long)(data + offset[d.layers]);
        layers[d.layers].apply(capacity, base, size, count, distinct, src, dst, stats);
        // A hit without a primary admission can read the protected slot in
        // place. The range kernels skip these self-copies. Keep every real
        // main-cache destination, including one supplied on a reuse hit.
        if (pedal::transfer::split())
            for (int i = 0; i < count; ++i)
                if (!dst[i] && src[i] >= base && src[i] < base + size * capacity)
                    dst[i] = src[i];
    }

    // Read back after commit, outside the per-window path.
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
        std::fprintf(stderr, "pedal-qwen4: reuse checked=%d bytes=%llu\n", checked, (unsigned long long)volume);
        return checked > 0;
    }
};
namespace { thread_local PedalTransfer::State* pedal_active = nullptr; }
PedalTransfer::~PedalTransfer() {
    end(true);
    if (state_ && state_->data) cudaFree(state_->data);
    delete state_;
}
bool PedalTransfer::init(ExpertDispatch& d, ArenaExpertSource& arena) {
    const auto& layout = kernels::cpu::expert_layout();
    const int slots = pedal::transfer::slots();
    if (state_ || slots < 0 || slots > Iq3ReuseLayer::MaxSlots || !layout.native ||
        layout.n_layers != State::Layers || layout.fmt.size() != State::Layers || d.n_expert != 256 ||
        d.src != &arena || !arena.mapped() || !d.host_res || !d.pool || d.usage.size() != State::Layers * 256 ||
        d.fetch_admit != 2 || d.fs || d.lookahead || d.peer || d.remote_count || !d.plan ||
        d.plan->pcie_mode != 2) return false;
    auto s = std::make_unique<State>();
    s->capacity = slots;
    s->drive = &d;
    s->arena = &arena;
    s->check = true;
    for (int i = 0; i < State::Layers; ++i) {
        const uint64_t b = layout.blob_bytes(i);
        if (!pedal::transfer::supports(layout.fmt[i], b)) return false;
        s->bytes[i] = b;
        s->offset[i+1] = s->offset[i] + b * slots;
    }
    if (!slots) return true;
    size_t free_b = 0, total = 0;
    const size_t size = s->offset[State::Layers];
    if (cudaMemGetInfo(&free_b, &total) != cudaSuccess || free_b < size + (256ull << 20) ||
        cudaMalloc((void**)&s->data, size) != cudaSuccess) return false;
    std::fprintf(stderr, "pedal-qwen4: reuse active slots=%d bytes=%llu before=%llu\n", slots,
                 (unsigned long long)size, (unsigned long long)free_b);
    state_ = s.release();
    return true;
}
void PedalTransfer::begin() {
    if (state_) pedal_active = state_;
}
void PedalTransfer::end(bool ok) {
    if (state_ && pedal_active == state_) pedal_active = nullptr;
    if (!ok) reset();
}
void PedalTransfer::reset() {
    if (!state_) return;
    state_->stats = {};
    for (auto& layer : state_->layers) layer = {};
}
bool PedalTransfer::finish() {
    if (!state_) return true;
    auto& s = *state_;
    if (s.check && s.stats.filled) {
        if (!s.verify()) return false;
        const char* audit = std::getenv("PEDAL_Q4_REUSE_AUDIT");
        s.check = audit && !std::strcmp(audit, "1");
    }
    const auto& a = s.stats;
    std::fprintf(stderr, "pedal-qwen4: reuse demand=%llu hits=%llu filled=%llu bypass=%llu full=%llu bytes=%llu saved=%llu\n",
                 (unsigned long long)a.demand, (unsigned long long)a.hits, (unsigned long long)a.filled,
                 (unsigned long long)a.bypass, (unsigned long long)a.full, (unsigned long long)a.bytes,
                 (unsigned long long)a.saved);
    reset();
    return true;
}
}

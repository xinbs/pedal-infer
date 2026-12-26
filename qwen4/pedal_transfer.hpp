#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace pedal::transfer {
inline bool split() {
    static const bool enabled = [] {
        const char* s = std::getenv("PEDAL_Q4_SPLIT");
        return s && !std::strcmp(s, "1");
    }();
    return enabled;
}
inline int slots() {
    const char* s = std::getenv("PEDAL_Q4_REUSE");
    return !s || !*s ? 0 : s[0] >= '0' && s[0] <= '6' && !s[1] ? s[0] - '0' : -1;
}
inline int blocks() {
    static const int n = [] {
        const char* s = std::getenv("PEDAL_Q4_FETCH_BLOCKS");
        if (s && !std::strcmp(s, "8")) return 8;
        if (s && !std::strcmp(s, "32")) return 32;
        return 20;
    }();
    return n;
}
inline bool requested() { return split() || slots() != 0; }

template<class F>
inline bool supports(const F& f, uint64_t bytes) {
    return f.gu_type == 23 && f.d_type == 12 && f.n_embd == 2048 && f.n_ff == 512 &&
           !f.had_gu && !f.had_d && !f.tail_off && f.up_off == 557056 && f.down_off == 1114112 &&
           bytes == 1703936;
}
}

namespace strata::core {
struct ExpertDispatch;
class ArenaExpertSource;

class PedalTransfer {
public:
    struct State;
    PedalTransfer() = default;
    ~PedalTransfer();
    PedalTransfer(const PedalTransfer&) = delete;
    PedalTransfer& operator=(const PedalTransfer&) = delete;
    bool init(ExpertDispatch&, ArenaExpertSource&);
    void reset();
    void begin();
    void end(bool ok);
    bool finish();
private:
    State* state_ = nullptr;
};
}

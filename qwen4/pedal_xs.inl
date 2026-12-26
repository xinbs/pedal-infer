// Included inside strata::quant::avx2 after the upstream reference dot.
// One IQ4_XS group contains 16 packed bytes. Decode low and high nibbles
// directly into the two 128-bit halves, without crossing lanes afterwards.
namespace pedal_xs {
inline bool enabled() {
    static const bool on = [] {
        const char* flag = std::getenv("PEDAL_Q4_XS_AVX2");
        if (!flag || flag[0] != '1' || flag[1]) return false;
        std::fprintf(stderr, "pedal-qwen4: IQ4_XS/Q4_K AVX2 active\n");
        return true;
    }();
    return on;
}

template<int I>
inline __m256i group(const uint8_t* w, const uint8_t* a, __m256i table, __m256i scales) {
    const __m256i q = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 8 + 16 * I)));
    const __m256i shifts = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i indices = _mm256_and_si256(_mm256_srlv_epi32(q, shifts), _mm256_set1_epi8(15));
    const __m256i weight = _mm256_shuffle_epi8(table, indices);
    const __m256i scale = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0100 + I * 0x0202));
    // Keep signed byte wrap (-128) and maddubs saturation exactly as in iq4_group.
    return d2_::iq4_group(weight, a + 32 * I, scale);
}

inline __m256i lanes(const uint8_t* w, const uint8_t* a) {
    const __m256i table = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    const __m256i sc = _mm256_broadcastsi128_si256(d2_::iq4_xs_scales(w));
    const auto p = _mm256_add_epi32(group<0>(w,a,table,sc), group<1>(w,a,table,sc));
    const auto q = _mm256_add_epi32(group<2>(w,a,table,sc), group<3>(w,a,table,sc));
    const auto r = _mm256_add_epi32(group<4>(w,a,table,sc), group<5>(w,a,table,sc));
    const auto s = _mm256_add_epi32(group<6>(w,a,table,sc), group<7>(w,a,table,sc));
    return _mm256_add_epi32(_mm256_add_epi32(p, q), _mm256_add_epi32(r, s));
}
} // namespace pedal_xs

void pedal_iq4_xs(int n, float* out, const void* weights, const void* activations) {
    if (n != 2048 || !pedal_xs::enabled()) {
        dot_iq4_xs_q8_K_opt(n, out, weights, activations);
        return;
    }
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* a = static_cast<const uint8_t*>(activations);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < 8; ++i) {
        const auto* x = w + 136 * i;
        const auto* y = a + 292 * i;
        acc = d2_::acc_step(acc, h2f(d2_::ld16(x)) * d2_::ldf(y), pedal_xs::lanes(x, y + 4));
    }
    *out = d2_::tree8(acc);
}

namespace pedal_xs {
// The first eight bytes become scales 0..7 and the next eight the minima.
// Keep the unpacked values in registers instead of spilling eight broadcasts.
inline __m128i metadata(const uint8_t* x) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 4));
    const __m128i low = _mm_and_si128(raw, _mm_set1_epi8(63));
    const __m128i nibbles = _mm_shuffle_epi32(raw, 0xaa);
    const __m128i split = _mm_unpacklo_epi32(nibbles, _mm_srli_epi16(nibbles, 4));
    const __m128i high = _mm_or_si128(_mm_and_si128(split, _mm_set1_epi8(15)),
                                      _mm_and_si128(_mm_srli_epi16(raw, 2), _mm_set1_epi8(48)));
    return _mm_unpacklo_epi32(low, high);
}

template<int I>
inline __m256i pair_data(const uint8_t* w, const uint8_t* a, __m256i sc) {
    const auto packed = d2_::ld256(w + 16 + I * 32);
    const auto mask = _mm256_set1_epi8(15);
    const auto lo = _mm256_and_si256(packed, mask);
    const auto hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
    // A shuffle index with bit 7 set produces the zero high byte of each scale.
    const auto l = _mm256_shuffle_epi8(sc, _mm256_set1_epi16(short(0x8000 + I * 2)));
    const auto h = _mm256_shuffle_epi8(sc, _mm256_set1_epi16(short(0x8001 + I * 2)));
    return _mm256_add_epi32(d2_::madd_group(lo, d2_::ld256(a + I * 64), l),
                            d2_::madd_group(hi, d2_::ld256(a + 32 + I * 64), h));
}

inline void down(const uint8_t* x, const uint8_t* y, __m256& acc, __m256& mins) {
    const auto meta = metadata(x);
    const auto sc = _mm256_broadcastsi128_si256(meta);
    const auto m = _mm256_cvtepu8_epi32(_mm_srli_si128(meta, 8));
    const auto p = _mm256_add_epi32(pair_data<0>(x,y+4,sc), pair_data<1>(x,y+4,sc));
    const auto q = _mm256_add_epi32(pair_data<2>(x,y+4,sc), pair_data<3>(x,y+4,sc));
    const float da = d2_::ldf(y);
    acc = d2_::acc_step(acc, h2f(d2_::ld16(x)) * da, _mm256_add_epi32(p, q));
    mins = d2_::acc_step(mins, h2f(d2_::ld16(x + 2)) * da, d2_::min_lanes4(m, y + 260));
}
} // namespace pedal_xs

void pedal_q4_k(int n, float* out, const void* weights, const void* activations) {
    if (n != 512 || !pedal_xs::enabled()) {
        dot_q4_K_q8_K_opt(n, out, weights, activations);
        return;
    }
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* a = static_cast<const uint8_t*>(activations);
    __m256 acc = _mm256_setzero_ps(), mins = _mm256_setzero_ps();
    pedal_xs::down(w, a, acc, mins);
    pedal_xs::down(w + 144, a + 292, acc, mins);
    *out = d2_::tree8(acc) - d2_::tree4_even(mins);
}

namespace pedal_xs {
// For one 256-element activation block, put adjacent groups' low halves
// together, then their high halves. Gate and Up reuse this for a whole tile.
struct alignas(32) PairedAct {
    __m256i low[4], high[4];
};

template<int I>
inline void accumulate_pair(const uint8_t* w, const PairedAct& a, __m256i table,
                            __m256i scales, __m256i& low, __m256i& high) {
    const auto packed = d2_::ld256(w + 8 + I * 32);
    const auto mask = _mm256_set1_epi8(15);
    const auto lo = _mm256_shuffle_epi8(table, _mm256_and_si256(packed, mask));
    const auto hi = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask));
    const auto index = _mm256_set_m128i(_mm_set1_epi16(0x0302 + 0x0404 * I),
                                         _mm_set1_epi16(0x0100 + 0x0404 * I));
    const auto scale = _mm256_shuffle_epi8(scales, index);
    // Keep the reference's signed-byte wrap and saturating pair sums.
    low = _mm256_add_epi32(low, d2_::madd_group(_mm256_sign_epi8(lo, lo),
                            _mm256_sign_epi8(a.low[I], lo), scale));
    high = _mm256_add_epi32(high, d2_::madd_group(_mm256_sign_epi8(hi, hi),
                              _mm256_sign_epi8(a.high[I], hi), scale));
}

inline __m256i packed_lanes(const uint8_t* w, const PairedAct& a) {
    const auto table = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    const auto scales = _mm256_broadcastsi128_si256(d2_::iq4_xs_scales(w));
    __m256i lo = _mm256_setzero_si256(), hi = lo;
    accumulate_pair<0>(w, a, table, scales, lo, hi);
    accumulate_pair<1>(w, a, table, scales, lo, hi);
    accumulate_pair<2>(w, a, table, scales, lo, hi);
    accumulate_pair<3>(w, a, table, scales, lo, hi);
    // Restore all eight reference integer lanes before the first float op.
    return _mm256_add_epi32(_mm256_permute2x128_si256(lo, hi, 0x20),
                            _mm256_permute2x128_si256(lo, hi, 0x31));
}
}

void pedal_gu_packed(const uint8_t* blob, const void* act, float* ff, int begin, int end) {
    static const bool noted = [] { std::fprintf(stderr, "pedal-qwen4: packed IQ4_XS active\n"); return true; }();
    (void)noted;
    const auto* a = static_cast<const uint8_t*>(act);
    pedal_xs::PairedAct blocks[8];
    float da[8];
    for (int k = 0; k < 8; ++k) {
        const auto* y = a + 292 * k;
        da[k] = d2_::ldf(y);
        for (int i = 0; i < 4; ++i) {
            const auto x0 = d2_::ld256(y + 4 + 64 * i);
            const auto x1 = d2_::ld256(y + 36 + 64 * i);
            blocks[k].low[i] = _mm256_permute2x128_si256(x0, x1, 0x20);
            blocks[k].high[i] = _mm256_permute2x128_si256(x0, x1, 0x31);
        }
    }
    for (int r = begin; r < end; ++r) {
        const auto* gate = blob + 1088 * r;
        const auto* up = gate + 557056;
        __m256 g = _mm256_setzero_ps(), u = g;
        for (int k = 0; k < 8; ++k) {
            if (r + 2 < end) {
                const int d = 2176 + k * 128;
                _mm_prefetch(reinterpret_cast<const char*>(gate + d), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(up + d), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(gate + d + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(up + d + 64), _MM_HINT_T0);
            }
            const auto* x = gate + 136 * k;
            const auto* z = up + 136 * k;
            g = d2_::acc_step(g, h2f(d2_::ld16(x)) * da[k], pedal_xs::packed_lanes(x, blocks[k]));
            u = d2_::acc_step(u, h2f(d2_::ld16(z)) * da[k], pedal_xs::packed_lanes(z, blocks[k]));
        }
        const float v = d2_::tree8(g);
        ff[r] = (v / (1.f + std::exp(-v))) * d2_::tree8(u);
    }
}

// Qwen4 singleton rows. Keep the FMA chain local to one row. The next
// row pair is fetched in short bursts between activation blocks.
void pedal_gu_slice(const uint8_t* blob, const void* act, float* ff, int begin, int end) {
    const auto* a = static_cast<const uint8_t*>(act);
    for (int r = begin; r < end; ++r) {
        const auto* gate = blob + 1088 * r;
        const auto* up = gate + 557056;
        __m256 g = _mm256_setzero_ps(), u = g;
        for (int k = 0; k < 8; ++k) {
            if (r + 2 < end) {
                const int d = 2176 + k * 128;
                _mm_prefetch(reinterpret_cast<const char*>(gate + d), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(up + d), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(gate + d + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(up + d + 64), _MM_HINT_T0);
            }
            const auto* y = a + 292 * k;
            const auto* x = gate + 136 * k;
            const auto* z = up + 136 * k;
            const float da = d2_::ldf(y);
            g = d2_::acc_step(g, h2f(d2_::ld16(x)) * da, pedal_xs::lanes(x, y + 4));
            u = d2_::acc_step(u, h2f(d2_::ld16(z)) * da, pedal_xs::lanes(z, y + 4));
        }
        const float v = d2_::tree8(g);
        ff[r] = (v / (1.f + std::exp(-v))) * d2_::tree8(u);
    }
}

void pedal_down_slice(const uint8_t* blob, const void* act, float* out, int begin, int end) {
    const auto* a = static_cast<const uint8_t*>(act);
    for (int r = begin; r < end; ++r) {
        const auto* w = blob + 1114112 + 288 * r;
        if (r + 8 < end) {
            for (int k = 0; k < 288; k += 64)
                _mm_prefetch(reinterpret_cast<const char*>(w + 2304 + k), _MM_HINT_T0);
        }
        __m256 acc = _mm256_setzero_ps(), mins = acc;
        pedal_xs::down(w, a, acc, mins);
        pedal_xs::down(w + 144, a + 292, acc, mins);
        out[r] = d2_::tree8(acc) - d2_::tree4_even(mins);
    }
}

void pedal_down_pair(const uint8_t* blob, const void* act, float* out, int begin, int end) {
    static const bool noted = [] { std::fprintf(stderr, "pedal-qwen4: paired Q4_K active\n"); return true; }();
    (void)noted;
    const auto* a = static_cast<const uint8_t*>(act);
    int r = begin;
    for (; r + 1 < end; r += 2) {
        const auto* w = blob + 1114112 + 288 * r;
        if (r + 9 < end)
            for (int k = 0; k < 576; k += 64)
                _mm_prefetch(reinterpret_cast<const char*>(w + 2304 + k), _MM_HINT_T0);
        __m256 x = _mm256_setzero_ps(), y = x, mx = x, my = x;
        pedal_xs::down(w, a, x, mx);
        pedal_xs::down(w + 288, a, y, my);
        pedal_xs::down(w + 144, a + 292, x, mx);
        pedal_xs::down(w + 432, a + 292, y, my);
        out[r] = d2_::tree8(x) - d2_::tree4_even(mx);
        out[r + 1] = d2_::tree8(y) - d2_::tree4_even(my);
    }
    if (r < end) pedal_down_slice(blob, act, out, r, end);
}

namespace pedal_xs {
// Keep even groups in the lower half and odd groups in the upper half.
// Each vpshufb can now select the pair's signed scale directly.
inline __m256i paired_scales(const uint8_t* x) {
    const auto lo = _mm256_srlv_epi32(_mm256_set1_epi32((int)d2_::ld32(x + 4)),
                                      _mm256_setr_epi32(0,8,16,24,4,12,20,28));
    const auto hi = _mm256_srlv_epi32(_mm256_set1_epi32(d2_::ld16(x + 2)),
                                      _mm256_setr_epi32(0,4,8,12,2,6,10,14));
    const auto raw = _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi32(15)),
        _mm256_slli_epi32(_mm256_and_si256(hi, _mm256_set1_epi32(3)), 4));
    return _mm256_sub_epi32(raw, _mm256_set1_epi32(32));
}

template<int I, int NT>
inline void decode_pair(const uint8_t* x, const PairedAct* a, __m256i table, __m256i scales,
                        __m256i (&low)[NT], __m256i (&high)[NT]) {
    const auto p = d2_::ld256(x + 8 + 32 * I);
    const auto mask = _mm256_set1_epi8(15);
    const auto l = _mm256_shuffle_epi8(table, _mm256_and_si256(p, mask));
    const auto h = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(p, 4), mask));
    const auto al = _mm256_abs_epi8(l), ah = _mm256_abs_epi8(h);
    const auto sc = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0100 + 0x0404 * I));
    for (int t = 0; t < NT; ++t) {
        // Apply the sign to the activation, preserving -128 byte wrap.
        low[t] = _mm256_add_epi32(low[t], d2_::madd_group(al, _mm256_sign_epi8(a[t].low[I], l), sc));
        high[t] = _mm256_add_epi32(high[t], d2_::madd_group(ah, _mm256_sign_epi8(a[t].high[I], h), sc));
    }
}

template<int NT>
inline void project(const uint8_t* w, const PairedAct (&a)[8][NT], const float (&da)[8][NT],
                    bool invariant, bool prefetch, float (&out)[NT]) {
    const auto table = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    __m256 acc[NT]{};
    for (int k = 0; k < 8; ++k) {
        if (prefetch) {
            const auto* p = reinterpret_cast<const char*>(w + 2176 + 128 * k);
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p + 64, _MM_HINT_T0);
            if (k == 7) _mm_prefetch(p + 128, _MM_HINT_T0);
        }
        const auto* x = w + 136 * k;
        const auto sc = paired_scales(x);
        __m256i low[NT]{}, high[NT]{};
        decode_pair<0>(x, a[k], table, sc, low, high);
        decode_pair<1>(x, a[k], table, sc, low, high);
        decode_pair<2>(x, a[k], table, sc, low, high);
        decode_pair<3>(x, a[k], table, sc, low, high);
        const float dx = h2f(d2_::ld16(x));
        for (int t = 0; t < NT; ++t) {
            const auto lanes = _mm256_add_epi32(_mm256_permute2x128_si256(low[t], high[t], 0x20),
                                                _mm256_permute2x128_si256(low[t], high[t], 0x31));
            acc[t] = d2_::acc_step(acc[t], dx * da[k][t], lanes);
        }
    }
    for (int t = 0; t < NT; ++t) {
        if (NT == 1 || invariant) {
            out[t] = d2_::tree8(acc[t]);
        } else {
            // iq_avx2.cpp Default sums adjacent lanes, unlike the singleton dot.
            auto v = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
            v = _mm_hadd_ps(v, v);
            out[t] = _mm_cvtss_f32(_mm_hadd_ps(v, v));
        }
    }
}

template<int NT>
void decode_tile(const uint8_t* blob, const void* const* act, float* const* ff, int begin, int end,
                 bool invariant) {
    static const bool noted = [] {
        std::fprintf(stderr, "pedal-qwen4: IQ4_XS decode nt=%d\n", NT);
        return true;
    }();
    (void)noted;
    PairedAct blocks[8][NT];
    float da[8][NT];
    for (int k = 0; k < 8; ++k) for (int t = 0; t < NT; ++t) {
        const auto* y = static_cast<const uint8_t*>(act[t]) + k * 292;
        da[k][t] = d2_::ldf(y);
        for (int i = 0; i < 4; ++i) {
            const auto x = d2_::ld256(y + 4 + 64 * i), z = d2_::ld256(y + 36 + 64 * i);
            blocks[k][t].low[i] = _mm256_permute2x128_si256(x, z, 0x20);
            blocks[k][t].high[i] = _mm256_permute2x128_si256(x, z, 0x31);
        }
    }
    for (int r = begin; r < end; ++r) {
        const auto* w = blob + 1088 * r;
        float g[NT], u[NT];
        project(w, blocks, da, invariant, r + 2 < end, g);
        project(w + 557056, blocks, da, invariant, r + 2 < end, u);
        for (int t = 0; t < NT; ++t)
            ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}
} // namespace pedal_xs

void pedal_gu_decode(const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                     int begin, int end, bool invariant) {
    switch (nt) {
        case 1: return pedal_xs::decode_tile<1>(blob, act, ff, begin, end, invariant);
        case 2: return pedal_xs::decode_tile<2>(blob, act, ff, begin, end, invariant);
        case 3: return pedal_xs::decode_tile<3>(blob, act, ff, begin, end, invariant);
        case 4: return pedal_xs::decode_tile<4>(blob, act, ff, begin, end, invariant);
        case 5: return pedal_xs::decode_tile<5>(blob, act, ff, begin, end, invariant);
        default: std::abort();  // caller must use native rows for wider groups
    }
}

void pedal_down_aligned(const uint8_t* blob, const void* act, float* out, int begin, int end) {
    static const bool noted = [] {
        std::fprintf(stderr, "pedal-qwen4: aligned Q4_K active\n");
        return true;
    }();
    (void)noted;
    // Hoist the unaligned loads and adjacent bsums out of the entire row loop.
    alignas(32) uint8_t data[2][256];
    __m128i sums[2];
    float da[2];
    for (int k = 0; k < 2; ++k) {
        const auto* a = static_cast<const uint8_t*>(act) + k * 292;
        da[k] = d2_::ldf(a);
        std::memcpy(data[k], a + 4, 256);
        const auto bs = d2_::ld256(a + 260);
        sums[k] = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
    }
    for (int r = begin; r < end; ++r) {
        const auto* w = blob + 1114112 + r * 288;
        if (r + 8 < end)
            for (int i = 0; i < 288; i += 64)
                _mm_prefetch(reinterpret_cast<const char*>(w + 2304 + i), _MM_HINT_T0);
        __m256 acc = _mm256_setzero_ps();
        __m128 mins = _mm_setzero_ps();
        for (int k = 0; k < 2; ++k) {
            const auto* x = w + 144 * k;
            const auto meta = pedal_xs::metadata(x);
            const auto sc = _mm256_broadcastsi128_si256(meta);
            const auto m = _mm_cvtepu8_epi16(_mm_srli_si128(meta, 8));
            const auto* a = data[k];
            const auto p = _mm256_add_epi32(pedal_xs::pair_data<0>(x,a,sc), pedal_xs::pair_data<1>(x,a,sc));
            const auto q = _mm256_add_epi32(pedal_xs::pair_data<2>(x,a,sc), pedal_xs::pair_data<3>(x,a,sc));
            acc = d2_::acc_step(acc, h2f(d2_::ld16(x)) * da[k], _mm256_add_epi32(p, q));
            const auto sum = _mm_cvtepi32_ps(_mm_madd_epi16(m, sums[k]));
            mins = _mm_fmadd_ps(_mm_set1_ps(h2f(d2_::ld16(x + 2)) * da[k]), sum, mins);
        }
        out[r] = d2_::tree8(acc) - d2_::tree4(mins);
    }
}

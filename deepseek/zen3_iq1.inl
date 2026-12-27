// Included in Strata's AVX2 TU. Same Q8_K sign semantics, lane order and
// float contractions as dot_iq1_s_q8_K. BMI2 is checked before registration.
static __forceinline __m256i pedal_grid(const uint8_t* codes, unsigned high) {
    const uint64_t idx = _pdep_u64(d2_::ld32(codes), 0x00ff00ff00ff00ffULL)
                       | _pdep_u64(high, 0x0700070007000700ULL);
    return _mm256_set_epi64x(iq1s_grid[idx >> 48], iq1s_grid[(idx >> 32) & 2047],
                             iq1s_grid[(idx >> 16) & 2047], iq1s_grid[idx & 2047]);
}

void dot_iq1_s_q8_K_opt(int n, float* result, const void* weights, const void* acts) {
    const auto* w = static_cast<const block_iq1_s*>(weights);
    const auto* a = static_cast<const block_q8_K*>(acts);
    __m256 acc = _mm256_setzero_ps();
    float correction = 0;
    for (int i = 0; i < n / 256; ++i) {
        // Eight signed odd scales. Each correction uses two adjacent Q8 sums.
        const __m128i high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qh));
        const __m128i scale = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(high, 11),
                                            _mm_set1_epi16(14)), _mm_set1_epi16(1));
        const __m128i signs = _mm_or_si128(_mm_srai_epi16(high, 15), _mm_set1_epi16(1));
        const __m128i signed_scale = _mm_sign_epi16(scale, signs);
        const __m256i sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[i].bsums));
        const __m128i pairs = _mm_hadd_epi16(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
        __m128i c = _mm_madd_epi16(pairs, signed_scale);
        c = _mm_add_epi32(c, _mm_srli_si128(c, 8));
        c = _mm_add_epi32(c, _mm_srli_si128(c, 4));

        __m256i even = _mm256_setzero_si256(), odd = even;
        // Expose the four independent codebook lookups to the Zen 3 scheduler.
        // Keep the same signed-byte products, integer lanes and FP32 FMA order.
        const auto pair = [&](int j) {
            const auto* q = reinterpret_cast<const __m256i*>(a[i].qs + j * 32);
            const unsigned h0 = w[i].qh[j], h1 = w[i].qh[j + 1];
#ifdef PEDAL_DS_PACKED
            // The IQ1 grid is ternary. PSIGNB applies its sign and zeroes,
            // including the original -128 wrap. Each int16 lane sums at
            // most 8 * 2 * 128 * 15 = 30720 before widening.
            const auto x = _mm256_sign_epi8(_mm256_loadu_si256(q), pedal_grid(w[i].qs + j * 4, h0));
            const auto y = _mm256_sign_epi8(_mm256_loadu_si256(q + 1), pedal_grid(w[i].qs + j * 4 + 4, h1));
            const auto sx = _mm256_set1_epi8(char(1 + ((h0 >> 11) & 14)));
            const auto sy = _mm256_set1_epi8(char(1 + ((h1 >> 11) & 14)));
            even = _mm256_add_epi16(even, _mm256_maddubs_epi16(sx, x));
            odd  = _mm256_add_epi16(odd, _mm256_maddubs_epi16(sy, y));
#else
            const auto x = mul_add_epi8(pedal_grid(w[i].qs + j * 4, h0), _mm256_loadu_si256(q));
            const auto y = mul_add_epi8(pedal_grid(w[i].qs + j * 4 + 4, h1), _mm256_loadu_si256(q + 1));
            even = _mm256_add_epi32(even, _mm256_madd_epi16(x, _mm256_set1_epi16(1 + ((h0 >> 11) & 14))));
            odd  = _mm256_add_epi32(odd,  _mm256_madd_epi16(y, _mm256_set1_epi16(1 + ((h1 >> 11) & 14))));
#endif
        };
#ifdef PEDAL_DS_UNROLL
        pair(0);
        pair(2);
        pair(4);
        pair(6);
#else
        for (int j = 0; j < 8; j += 2) pair(j);
#endif
        const float d = a[i].d * h2f(w[i].d);
#ifdef PEDAL_DS_PACKED
        const auto lanes = _mm256_madd_epi16(_mm256_add_epi16(even, odd), _mm256_set1_epi16(1));
#else
        const auto lanes = _mm256_add_epi32(even, odd);
#endif
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(lanes), acc);
        correction += d * _mm_cvtsi128_si32(c);
    }
    *result = hsum_float_8(acc) + IQ1S_DELTA * correction;
}

void pedal_reference(int n, float* result, const void* weights, const void* acts) {
    dot_iq1_s_q8_K(n, result, weights, acts);
}

#ifdef PEDAL_DS_PACKED
void pedal_compare_m(int n, float* ref, float* opt, const void* w, const void* a) {
    dot_iq1_m_q8_K(n, ref, w, a);
    pedal_iq1_m(n, opt, w, a);
}

bool pedal_grid_ternary() {
    for (auto word : iq1s_grid)
        for (int j = 0; j < 8; ++j) {
            int x = int8_t(word >> (8 * j));
            if (x < -1 || x > 1) return false;
        }
    return true;
}
#endif

static bool pedal_bmi2() {
    int r[4]{};
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 8)) != 0;
}

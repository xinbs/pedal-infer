// Reconstruct signed 16-bit lookup results before reducing. Four signed
// int8 activations per lookup, eight lookups per output, at most 4096 in
// magnitude. All additions are exact. The original FP32 FMA chain follows.
const __m256i h0 = _mm256_shuffle_epi8(l_hi_02, n02);
const __m256i h1 = _mm256_shuffle_epi8(l_hi_13, n13);
const __m256i h2 = _mm256_shuffle_epi8(l_hi_46, n46);
const __m256i h3 = _mm256_shuffle_epi8(l_hi_57, n57);
const __m256i l0 = _mm256_shuffle_epi8(l_lo_02, n02);
const __m256i l1 = _mm256_shuffle_epi8(l_lo_13, n13);
const __m256i l2 = _mm256_shuffle_epi8(l_lo_46, n46);
const __m256i l3 = _mm256_shuffle_epi8(l_lo_57, n57);
const __m256i a = _mm256_add_epi16(
    _mm256_add_epi16(_mm256_unpacklo_epi8(l0, h0), _mm256_unpacklo_epi8(l1, h1)),
    _mm256_add_epi16(_mm256_unpacklo_epi8(l2, h2), _mm256_unpacklo_epi8(l3, h3)));
const __m256i c = _mm256_add_epi16(
    _mm256_add_epi16(_mm256_unpackhi_epi8(l0, h0), _mm256_unpackhi_epi8(l1, h1)),
    _mm256_add_epi16(_mm256_unpackhi_epi8(l2, h2), _mm256_unpackhi_epi8(l3, h3)));
const __m128i sum0_16 = _mm_add_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
const __m128i sum1_16 = _mm_add_epi16(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));

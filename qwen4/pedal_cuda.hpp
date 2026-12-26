#pragma once
#include "strata/kernels/iq_kernels.hpp"

namespace strata::kernels {
bool pedal_stage_rows(const uint32_t*, uint32_t, const float*, const float*, const int32_t*,
                      const int32_t*, float*, int, void*);
bool pedal_verify_merge(const uint32_t*, uint32_t, const float*, const float*, const int32_t*,
                        const int32_t*, const float*, const float*, float*, int, void*);
void pedal_grouped_after(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups, void* down_ready);
void pedal_fetch_range(const unsigned long long*, const int32_t*, uint8_t*, int, int, int,
                       void*, const unsigned long long*, int, unsigned long long*);
}

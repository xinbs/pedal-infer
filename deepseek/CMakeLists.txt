cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_ARCHITECTURES 86-real CACHE STRING "RTX 3080 Ti")
project(pedal_deepseek LANGUAGES CXX CUDA)
include(FetchContent)
include(CTest)
if(NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Use x64 MSVC with CUDA")
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
set(STRATA_CPU_X86 ON)
set(STRATA_ENABLE_CUDA ON)
set(STRATA_BUILD_TESTS ${BUILD_TESTING})
set(STRATA_BUILD_ID pedal-ds1214-20026432573c)
add_compile_definitions(STRATA_VERSION="0.1.94")
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Same pinned archive as Qwen4. Patch only private copies in this build.
FetchContent_Declare(ds_base
  URL "https://codeload.github.com/Niko1221/Strata/tar.gz/20026432573c5bef61c1a5fcfaca02d79dc98886"
  URL_HASH SHA256=9fd53ec8ab49915621437656080cae44fbb39a512f4d2a3d7dd1943dae5e4231
  SOURCE_SUBDIR unused)
FetchContent_MakeAvailable(ds_base)
set(source "${ds_base_SOURCE_DIR}/engine")
set(stage "${CMAKE_CURRENT_BINARY_DIR}/core")
set(ds "${stage}/src/dsv41")
file(COPY "${source}/include" DESTINATION "${stage}")
file(COPY "${source}/src/quant" "${source}/src/platform" "${source}/src/prefill" DESTINATION "${stage}/src"
     PATTERN "dot_avx2.cpp" EXCLUDE)
file(COPY "${source}/src/dsv41" DESTINATION "${stage}/src"
     PATTERN "ds4_main.cpp" EXCLUDE PATTERN "ds4_model.cu" EXCLUDE
     PATTERN "ds4_q10_cpu_avx2.cpp" EXCLUDE PATTERN "ds4_gg_cpu.cpp" EXCLUDE)
file(COPY "${source}/tests/dsv41" DESTINATION "${stage}/tests")
configure_file("${ds_base_SOURCE_DIR}/LICENSE" Strata-LICENSE.txt COPYONLY)
configure_file(pedal_runtime.hpp "${ds}/pedal_runtime.hpp" COPYONLY)
configure_file(zen3_q1.inl "${ds}/zen3_q1.inl" COPYONLY)
configure_file(zen3_iq1.inl "${stage}/src/quant/x86/zen3_iq1.inl" COPYONLY)

function(adapt filename)
  set(original "${source}/src/dsv41/${filename}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
  file(READ "${original}" contents)
  set(i 1)
  while(i LESS ARGC)
    math(EXPR j "${i}+1")
    set(needle "${ARGV${i}}")
    string(FIND "${contents}" "${needle}" pos)
    if(pos EQUAL -1)
      message(FATAL_ERROR "Incompatible ${filename}: ${needle}")
    endif()
    string(REPLACE "${needle}" "${ARGV${j}}" contents "${contents}")
    math(EXPR i "${i}+2")
  endwhile()
  string(PREPEND contents "#include <utility>\n")
  file(CONFIGURE OUTPUT "${ds}/${filename}" CONTENT "@contents@" @ONLY)
endfunction()

option(PEDAL_DS_PACKED "Use packed integer reductions and BMI2 IQ1_M on Zen 3" OFF)
set(iq1m_entry "ENTRY(IQ1_M, Q8_K, iq1_m_q8_K),")
set(iq1m_dispatch "${iq1m_entry}")
set(iq1m_include "")
if(PEDAL_DS_PACKED)
  # Compile the pinned IQ1_M BMI2 branch alongside its plain AVX2 oracle.
  # A global STRATA_MSVC_BMI2 would bypass the runtime CPU check.
  file(READ "${source}/src/quant/x86/x86_dots.inc" dots)
  string(FIND "${dots}" "void dot_iq1_m_q8_K(" first_m)
  string(FIND "${dots}" "void dot_iq2_xxs_q8_K(" last_m)
  if(first_m LESS 0 OR last_m LESS_EQUAL first_m)
    message(FATAL_ERROR "Unsupported IQ1_M source")
  endif()
  math(EXPR size_m "${last_m}-${first_m}")
  string(SUBSTRING "${dots}" ${first_m} ${size_m} iq1m)
  string(REPLACE "void dot_iq1_m_q8_K(" "void pedal_iq1_m(" iq1m "${iq1m}")
  string(REPLACE "defined(STRATA_MSVC_BMI2)" "1" iq1m "${iq1m}")
  file(CONFIGURE OUTPUT "${stage}/src/quant/x86/pedal_iq1_m.inc" CONTENT "@iq1m@" @ONLY)
  set(iq1m_include "#include \"pedal_iq1_m.inc\"\n")
  set(iq1m_dispatch "{avx2::pedal_bmi2() ? avx2::pedal_iq1_m : avx2::dot_iq1_m_q8_K, Type::IQ1_M, Type::Q8_K, Arith::Avx2, Isa::Avx2, \"pedal_iq1_m\"},")
endif()
adapt(../quant/x86/dot_avx2.cpp
  "#include \"tier_common.hpp\"" "#include <intrin.h>\n#include \"tier_common.hpp\""
  "}  // namespace avx2" "${iq1m_include}#include \"zen3_iq1.inl\"\n}  // namespace avx2"
  "${iq1m_entry}" "${iq1m_dispatch}"
  "ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),"
  "{avx2::pedal_bmi2() ? avx2::dot_iq1_s_q8_K_opt : avx2::dot_iq1_s_q8_K, Type::IQ1_S, Type::Q8_K, Arith::Avx2, Isa::Avx2, \"pedal_iq1_s\"},")
# Avoid clearing an already allocated output prefix when pool workers rotate rows.
adapt(ds4_gg_cpu.cpp
  "tmp[t].resize(static_cast<size_t>(r1));"
  "if (tmp[t].size() < static_cast<size_t>(r1)) tmp[t].resize(static_cast<size_t>(r1));")
# Reuse the upstream LUT builder and floating-point reduction. Only replace
# integer lookup reduction and prefetch each third 18-byte weight block.
file(READ "${source}/src/dsv41/ds4_q10_cpu_avx2.cpp" q1_source)
string(FIND "${q1_source}" "                const __m256i hi_sum =" first)
string(FIND "${q1_source}" "                const __m256 sf0 =" last)
if(first LESS 0 OR last LESS_EQUAL first)
  message(FATAL_ERROR "Unsupported Q1_0 reduction")
endif()
math(EXPR count "${last}-${first}")
string(SUBSTRING "${q1_source}" ${first} ${count} reduction)
adapt(ds4_q10_cpu_avx2.cpp
  "${reduction}" "#include \"zen3_q1.inl\"\n"
  "if (b + 4 < nb) {" "if (b % 3 == 0 && b + 8 < nb) {"
  "constexpr size_t kPf = 4u" "constexpr size_t kPf = 8u")
adapt(ds4_main.cpp
  "#include \"ds4_model.hpp\"" "#include \"ds4_model.hpp\"\n#include \"pedal_runtime.hpp\""
  "int main(int argc, char** argv) {" "int main(int argc, char** argv) {\n    if (!pedal::prepare(argc, argv)) return 2;"
  "const auto& s = m.stats();\n        std::fprintf(stderr,"
  "const auto& s = m.stats();\n        pedal::decode_stats(s_dec, s, produced, d_off, d_acc);\n        std::fprintf(stderr,"
  "strata::ds4::Options o;" "strata::ds4::Options o;\n    o.experts = 6;"
  "strata-dsv41 %s build" "pedal-deepseek %s build")
option(PEDAL_DS_ZEN3_TILES "Use measured 1214 six-expert CPU tiles on Zen 3" OFF)
set(gate_tile "(fm.tg == gg::kTypeQ1_0 && ne < 3) ? 32 : 64")
set(down_tile "(fm.td == gg::kTypeQ1_0 && ne < 3) ? 32 : 64")
if(PEDAL_DS_ZEN3_TILES)
  set(single "NH == 1 && ne == 6 && E == 5120 && FF == 2304 && ents.back().slot0 == 5 && ents.back().n == 1")
  set(gate_tile "(${single}) ? (fm.tg == gg::kTypeQ1_0 ? 48 : fm.tg == 19 ? 96 : 64) : (${gate_tile})")
  set(down_tile "(${single}) ? (fm.td == gg::kTypeQ1_0 ? 48 : fm.td == 19 ? 160 : 64) : (${down_tile})")
endif()
adapt(ds4_model.cu
  "#include \"ds4_model.hpp\"" "#include \"ds4_model.hpp\"\nnamespace pedal { void* large_copy(size_t, size_t*, size_t*); }"
  "copy_spare.assign(L.size(), -1);"
  "copy_spare.assign(L.size(), -1);\n        const size_t page_limit = NH == 1 && env_tri(\"PEDAL_DS_PAGES\") == 1 ? (64ULL << 30) : 0;\n        size_t page_budget = page_limit;"
  "base[(size_t) X] = (uint8_t*) (huge ? os::huge_alloc(bytes, &got) : node_map(bytes, X, NH));"
  "if (page_budget) base[(size_t) X] = (uint8_t*) ::pedal::large_copy(bytes, &got, &page_budget);\n                if (!base[(size_t) X]) base[(size_t) X] = (uint8_t*) (huge ? os::huge_alloc(bytes, &got) : node_map(bytes, X, NH));"
  "const bool pin_copies = strata::ds4::copy_pin_default"
  "if (page_limit) std::fprintf(stderr, \"pedal: large pages %zu MiB\\n\", (page_limit - page_budget) >> 20);\n        const bool pin_copies = strata::ds4::copy_pin_default"
  "(fm.tg == gg::kTypeQ1_0) ? 32 : 64" "${gate_tile}"
  "(fm.td == gg::kTypeQ1_0) ? 32 : 64" "${down_tile}"
  "seen[(size_t) l.il]++ == 0 ? spare_of(l)" "std::exchange(seen[(size_t) l.il], 1) == 0 ? spare_of(l)"
  "experts_used = n;" "if (n != 6 || l.k_exp != n) { err = \"Pedal requires all six experts\"; return false; }\n                    experts_used = n;")
option(PEDAL_DS_TRACE "Single GPU, 40-layer single-position decode diagnostics" OFF)
option(PEDAL_DS_ROUTES "Record local single-position 1214 expert routes in diagnostic logs" OFF)
option(PEDAL_DS_HYBRID "Build the experimental 1214 resident CPU/GPU lane" OFF)
if(PEDAL_DS_TRACE OR PEDAL_DS_ROUTES OR PEDAL_DS_HYBRID)
  # Reuse the stream events in the pinned engine. Never synchronize inside a layer.
  file(READ "${ds}/ds4_model.cu" model)
  function(instrument needle replacement)
    string(FIND "${model}" "${needle}" at)
    if(at LESS 0)
      message(FATAL_ERROR "Missing diagnostic hook: ${needle}")
    endif()
    string(REPLACE "${needle}" "${replacement}" model "${model}")
    set(model "${model}" PARENT_SCOPE)
  endfunction()
  if(PEDAL_DS_ROUTES)
    instrument("if (trace_f != nullptr && !l.mtp) {" [=[
    if (T == 1 && !l.mtp && l.k_exp == 6 && g.nl == 40 && l.n_exp == 384) {
        const auto& ids = r.ids[0];
        const size_t bytes = mx_part_bytes(l, 0) + mx_part_bytes(l, 1) + mx_part_bytes(l, 2);
        std::fprintf(stderr, "pedal route %d %zu %d %d %d %d %d %d\n", int(l.il), bytes,
                     int(ids[0]), int(ids[1]), int(ids[2]), int(ids[3]), int(ids[4]), int(ids[5]));
    }
    if (trace_f != nullptr && !l.mtp) {
    ]=])
  endif()
endif()
if(PEDAL_DS_TRACE)
  instrument([=[bool prof_on = std::getenv("DS4_PROF") != nullptr;]=] [=[
    bool prof_on = true;
    std::atomic<bool> trace_single{false};
    struct TraceRow {
        double total[6]{};
        int n = 0;
        void push(const char* kind, int il, int gate, int down, const double* values) {
            for (int i = 0; i < 6; ++i) total[i] += values[i];
            if (++n % 64) return;
            std::fprintf(stderr, "pedal trace %s %d %d %d %d %.6f %.6f %.6f %.6f %.6f %.6f\n",
                         kind, il, n, gate, down, total[0], total[1], total[2], total[3], total[4], total[5]);
            for (double& v : total) v = 0;
        }
    } trace_cpu[40], trace_gpu[40];
  ]=])
  instrument("prof_window = prof_on && T == 1;" [=[
    prof_window = prof_on && T == 1;
    trace_single.store(prof_window && g.nl == 40 && devs.size() == 1 && !par);
  ]=])
  instrument("if (cpulog) t_r2 += now_ms() - tq2;" [=[
    if (cpulog) t_r2 += now_ms() - tq2;
    if (trace_single.load() && unsigned(l.il) < 40 && ne == 6) {
        const double t = now_ms();
        const double v[] = {tp1-tp0, tq1-tp1, tr1-tq1, tq2-tr1, t-tq2, t-tp0};
        trace_cpu[l.il].push("cpu", l.il, int(fm.tg), int(fm.td), v);
    }
  ]=])
  instrument("st.head_ms += now_ms() - th;\n        prof_collect();" [=[
    st.head_ms += now_ms() - th;
    trace_single.store(false);
    prof_collect();
  ]=])
  instrument("double sample_ms[16] = {};" [=[
    double sample_ms[16] = {};
    double layer_times[40][6]{};
    int mark_index = 0;
    bool ordered = !chunk_sample && prof_marks.size() == 240;
  ]=])
  instrument("if (m.stage >= 0 && m.stage < 16) sample_ms[m.stage] += ms;" [=[
    if (m.stage >= 0 && m.stage < 16) sample_ms[m.stage] += ms;
    if (ordered && m.stage != mark_index % 6) ordered = false;
    if (ordered) layer_times[mark_index / 6][m.stage] = ms;
  ]=])
  instrument("last.push_back({m.dev, m.ev});\n                }"
             "last.push_back({m.dev, m.ev});\n                }\n                ++mark_index;")
  instrument("double* total = chunk_sample ? cprof_ms : st.prof_ms;" [=[
    if (ordered && mark_index == 240)
        for (int i = 0; i < 40; ++i) trace_gpu[i].push("gpu", i, 0, 0, layer_times[i]);
    double* total = chunk_sample ? cprof_ms : st.prof_ms;
  ]=])
endif()
if(PEDAL_DS_HYBRID)
  instrument("#include \"ds4_model.hpp\"" "#include \"ds4_model.hpp\"\n#include \"hybrid.hpp\"")
  instrument("struct Model::Impl {" "struct Model::Impl {\n    ::pedal::hybrid::Exchange exchange;")
  instrument("uint8_t* own = nullptr;" "uint8_t* own = nullptr;\n    size_t pedal_own_bytes = 0;")
  # With zero native GPU slots the engine otherwise splits the same prompt
  # allocation in two on the fallback path inside place_experts().
  instrument("const bool borrow_on = file_experts" [=[
        const char* loan_requested = std::getenv("PEDAL_DS_HYBRID_LOAN");
        const bool pedal_contiguous = loan_requested && !std::strcmp(loan_requested, "1") &&
                                      devs.size() == 1 && o.vram_experts == 0;
        const bool borrow_on = !pedal_contiguous && file_experts]=])
  instrument("lay_chunk(c, chunk, c.own, part);" [=[
                c.pedal_own_bytes = lay_chunk(c, chunk, c.own, part);
                if (part != 3) c.pedal_own_bytes = 0;
  ]=])
  instrument("std::lock_guard<std::mutex> warm_lk(warm_mu);" [=[
        std::lock_guard<std::mutex> warm_lk(warm_mu);
        ::pedal::hybrid::Exchange::Prompt pedal_prompt(exchange);
  ]=])
  instrument("const unsigned sq = wp.seq[l.il];" [=[
            const unsigned sq = wp.seq[l.il];
            static_assert(kRing == 64);
            const bool pedal_dispatch = T == 1 && moe_token_path && !o.decode_graphs &&
                !l.mtp && l.il >= 0 && l.il < 40 && nm == 1 && devs.size() == 1 && NH == 1 &&
                g.nl == 40 && g.dim == 5120 && g.ff == 2304 && l.n_exp == 384 && l.k_exp == 6 &&
                copy_mode && !store && l.ram.size() == 384 && lane_class(l.il) < 0 &&
                std::all_of(l.ram.begin(), l.ram.end(), [](int a) { return a >= 0; }) &&
                exchange.init([&](int i, int p) { return gg::expert_type(L[i].lay, p); },
                    [&]() -> ::pedal::hybrid::Scratch {
                        if (chunks.size() != 1 || !chunks[0] || chunks[0]->borrow) return {};
                        flow_used.store(true);
                        std::lock_guard<std::mutex> lock(warm_mu);
                        auto& c = *chunks[0];
                        return {{c.own, c.pedal_own_bytes}, {c.ring, size_t(c.ring_n) * c.ring_stride}};
                    }) &&
                exchange.prepare(l.il, sq, s, [&](int e, int p) { return mx_part_ptr(l, e, p, 0); });
  ]=])
  instrument("if (lead) wait_seq(&resps[slot].seq, sq, s);" [=[
                if (pedal_dispatch) exchange.enqueue(l.il, sq, &resps[slot].seq, s);
                if (lead) wait_seq(&resps[slot].seq, sq, s);
  ]=])
  instrument("cpu_experts(l, &r.x[0][0], ents, (size_t) kMaxDim, po);" [=[
                    exchange.enter(li, next);
                    cpu_experts(l, &r.x[0][0], ents, (size_t) kMaxDim, po);
                    exchange.observe(ents);
                    exchange.leave();
  ]=])
  instrument("double tq1 = now_ms(); if (cpulog) t_q1 += tq1 - tp1;" [=[
        double tq1 = now_ms(); if (cpulog) t_q1 += tq1 - tp1;
        auto gu_split = exchange.submit(l.il, 0, ents, ord,
            [&](const Ent& en) { return x_act(en, 0); }, fm.act_bytes);
  ]=])
  instrument("double tq2 = now_ms(); if (cpulog) t_q2 += tq2 - tr1;" [=[
        double tq2 = now_ms(); if (cpulog) t_q2 += tq2 - tr1;
        auto down_split = exchange.submit(l.il, 1, ents, ord,
            [&](const Ent& en) { return aq + (size_t)(kWin + en.slot0) * E * 4; }, fm.h_bytes);
  ]=])
  string(FIND "${model}" "void cpu_experts_iq(" begin)
  string(FIND "${model}" "struct StoreHold {" end)
  math(EXPR len "${end} - ${begin}")
  string(SUBSTRING "${model}" 0 ${begin} prefix)
  string(SUBSTRING "${model}" ${end} -1 suffix)
  string(SUBSTRING "${model}" ${begin} ${len} model)
  if(PEDAL_DS_PACKED)
    # When only part of the six experts remains, balance the Down pass
    # across twelve workers. Keep Q1_0's native groups of 16 rows.
    instrument("const int RB_D =" "const int base_down_rows =")
    instrument(", DB = (Eh + RB_D - 1) / RB_D;" ";")
    instrument("fm.h_bytes);" [=[fm.h_bytes);
        int RB_D = base_down_rows;
        if (down_split.dispatch && down_split.cpu && Eh == 5120 && o.cpu_threads == 12 &&
            fm.td != gg::kTypeQ1_0 && ((Eh + RB_D - 1) / RB_D * down_split.cpu) % 12) {
            RB_D = fm.td == 19 ? 144 : 72;
        }
        const int DB = (Eh + RB_D - 1) / RB_D;
    ]=])
  endif()
  foreach(p IN ITEMS G D)
    if(p STREQUAL "G")
      set(split gu_split)
      set(finish "exchange.finish(0, gu_split, c_xhd.data(), lim);")
    else()
      set(split down_split)
      set(finish "exchange.finish(1, down_split, c_yd.data(), lim);")
    endif()
    set(idx "ord != nullptr ? ord[j / ${p}B] : j / ${p}B")
    instrument("${idx}" "${split}.dispatch ? ${split}.cold[j / ${p}B] : (${idx})")
    instrument("run_nodes(ne * ${p}B, f);" "if (${split}.count(ne)) run_nodes(${split}.count(ne) * ${p}B, f);\n        ${finish}")
  endforeach()
  set(model "${prefix}${model}${suffix}")
endif()
if(PEDAL_DS_TRACE OR PEDAL_DS_ROUTES OR PEDAL_DS_HYBRID)
  file(CONFIGURE OUTPUT "${ds}/ds4_model.cu" CONTENT "@model@" @ONLY)
endif()
add_subdirectory("${ds}" engine)
if(PEDAL_DS_PACKED)
  set_property(SOURCE "${stage}/src/quant/x86/dot_avx2.cpp" TARGET_DIRECTORY strata_quant
               APPEND PROPERTY COMPILE_DEFINITIONS PEDAL_DS_PACKED)
endif()
if(PEDAL_DS_ZEN3_TILES)
  set_property(SOURCE "${stage}/src/quant/x86/dot_avx2.cpp" TARGET_DIRECTORY strata_quant
               APPEND PROPERTY COMPILE_DEFINITIONS PEDAL_DS_UNROLL)
endif()
target_sources(strata-dsv41 PRIVATE pages.cpp)
if(PEDAL_DS_HYBRID)
  target_sources(strata-dsv41 PRIVATE hybrid.cu)
  target_include_directories(strata-dsv41 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
target_link_libraries(strata-dsv41 PRIVATE advapi32)
set_property(SOURCE "${ds}/ds4_q10_cpu_avx2.cpp" TARGET_DIRECTORY strata_dsv41_host
  APPEND PROPERTY OBJECT_DEPENDS "${ds}/zen3_q1.inl")
set_property(SOURCE "${stage}/src/quant/x86/dot_avx2.cpp" TARGET_DIRECTORY strata_quant
  APPEND PROPERTY OBJECT_DEPENDS "${stage}/src/quant/x86/zen3_iq1.inl")
set_target_properties(strata-dsv41 PROPERTIES OUTPUT_NAME pedal-deepseek)
add_custom_target(pedal-deepseek DEPENDS strata-dsv41)
set_property(SOURCE "${ds}/ds4_main.cpp" TARGET_DIRECTORY strata-dsv41
  APPEND PROPERTY OBJECT_DEPENDS "${ds}/pedal_runtime.hpp")

if(BUILD_TESTING)
  # Compile a private copy of the original Q1_0 TU as a bitwise oracle.
  set(oracle "${source}/src/dsv41/ds4_q10_cpu_avx2.cpp")
  set_source_files_properties("${oracle}" PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
    COMPILE_DEFINITIONS "q10_rows_lut_avx2_impl=pedal_original_rows;q10_prepare_act_lut_avx2=pedal_original_lut;q10_rows_avx2_impl=pedal_original_impl;q10_dot_q8_0_avx2=pedal_original_dot")
  add_executable(pedal_iq1_test zen3_test.cpp "${oracle}")
  if(PEDAL_DS_PACKED)
    target_compile_definitions(pedal_iq1_test PRIVATE PEDAL_DS_PACKED)
  endif()
  target_include_directories(pedal_iq1_test PRIVATE "${ds}")
  target_link_libraries(pedal_iq1_test PRIVATE strata_dsv41_host strata_quant)
  add_test(NAME pedal_iq1_test COMMAND pedal_iq1_test)
  add_executable(pedal_hot_test hot_test.cu)
  target_include_directories(pedal_hot_test PRIVATE "${ds}" "${stage}/include")
  target_link_libraries(pedal_hot_test PRIVATE strata_dsv41_host strata_quant)
  add_test(NAME pedal_hot_test COMMAND pedal_hot_test)
  set_tests_properties(pedal_hot_test PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(pedal_iq1_test PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME pedal_reject_five COMMAND strata-dsv41 --experts 5 --version)
  add_test(NAME pedal_reject_skip COMMAND strata-dsv41 --version)
  set_tests_properties(pedal_reject_skip PROPERTIES ENVIRONMENT "DS4_SKIP_CPU=0")
  set_tests_properties(pedal_reject_five pedal_reject_skip PROPERTIES WILL_FAIL TRUE)
  add_test(NAME pedal_version COMMAND strata-dsv41 --version)
  set_tests_properties(pedal_version PROPERTIES PASS_REGULAR_EXPRESSION "pedal-deepseek 0.1.94")
endif()

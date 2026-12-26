cmake_minimum_required(VERSION 3.24)
project(pedal_qwen4 LANGUAGES CXX)
include(FetchContent)
set(revision 20026432573c5bef61c1a5fcfaca02d79dc98886)
FetchContent_Declare(qwen4_base
    URL "https://codeload.github.com/Niko1221/Strata/tar.gz/${revision}"
    URL_HASH SHA256=9fd53ec8ab49915621437656080cae44fbb39a512f4d2a3d7dd1943dae5e4231
    SOURCE_SUBDIR unused)
FetchContent_MakeAvailable(qwen4_base)
set(base "${qwen4_base_SOURCE_DIR}/engine")
set(stage "${CMAKE_BINARY_DIR}/core")
file(COPY "${base}/" DESTINATION "${stage}" PATTERN "src/kernels/cpu/pool.cpp" EXCLUDE
    PATTERN "src/kernels/cuda/verify_kernels.cu" EXCLUDE PATTERN "src/kernels/cuda/iq_kernels.cu" EXCLUDE
    PATTERN "src/core/verify.cpp" EXCLUDE PATTERN "src/core/expert_source.cpp" EXCLUDE PATTERN "src/core/mtp.cpp" EXCLUDE
    PATTERN "src/program/generate.cpp" EXCLUDE PATTERN "src/quant/x86/dot_avx2.cpp" EXCLUDE)
include(adapt.cmake)
set(STRATA_GEOMETRY q4_lite CACHE STRING "" FORCE)
set(STRATA_ENABLE_CUDA ON CACHE BOOL "" FORCE)
set(STRATA_NATIVE_EXPERTS ON CACHE BOOL "" FORCE)
set(STRATA_PORTABLE ON CACHE BOOL "" FORCE)
set(STRATA_BUILD_INKLING2 OFF CACHE BOOL "" FORCE)
set(STRATA_WINDOW_MAX_T 8 CACHE STRING "Single-stream verification window")
set(STRATA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CMAKE_CUDA_ARCHITECTURES 86-real CACHE STRING "GPU target")
add_subdirectory("${stage}" engine EXCLUDE_FROM_ALL)
set_property(SOURCE "${stage}/src/kernels/cpu/pool.cpp" TARGET_DIRECTORY strata_kernels_cpu
    APPEND PROPERTY OBJECT_DEPENDS "${stage}/include/pedal_cpu.inl;${stage}/include/pedal_lanes.hpp;${stage}/src/kernels/cpu/pedal_qwen4.hpp")
set_property(SOURCE "${stage}/src/quant/x86/dot_avx2.cpp" TARGET_DIRECTORY strata_quant
    APPEND PROPERTY OBJECT_DEPENDS "${stage}/src/quant/x86/pedal_xs.inl")
# Some localized MSVC/Ninja combinations miss /showIncludes dependencies.
# Never reuse a planner object built against an older slot or audit policy.
set_property(SOURCE "${stage}/src/core/expert_source.cpp" TARGET_DIRECTORY strata_engine
    APPEND PROPERTY OBJECT_DEPENDS "${stage}/include/pedal_transfer.inl;${stage}/include/pedal_transfer.hpp;${stage}/include/pedal_slots.hpp")
set_property(SOURCE "${stage}/src/core/verify.cpp" TARGET_DIRECTORY strata_engine
    APPEND PROPERTY OBJECT_DEPENDS "${stage}/include/pedal_transfer.hpp;${stage}/include/pedal_cuda.hpp")
set_property(SOURCE "${stage}/src/program/generate.cpp" TARGET_DIRECTORY strata
    APPEND PROPERTY OBJECT_DEPENDS "${stage}/include/pedal_transfer.hpp")
set_property(SOURCE "${stage}/src/kernels/cuda/verify_kernels.cu" TARGET_DIRECTORY strata_kernels
    APPEND PROPERTY OBJECT_DEPENDS "${stage}/include/pedal_range.cuh;${stage}/include/pedal_verify.cuh")
set(PEDAL_BIN_DIR "${CMAKE_BINARY_DIR}" CACHE PATH "Directory for the Pedal Qwen4 executable")
set_target_properties(strata PROPERTIES OUTPUT_NAME pedal-qwen4 RUNTIME_OUTPUT_DIRECTORY "${PEDAL_BIN_DIR}")
add_custom_target(pedal-qwen4-bin ALL DEPENDS strata)
enable_testing()
add_executable(pedal_slot_check ../src/core/iq3_reuse_test.cpp)
target_include_directories(pedal_slot_check PRIVATE ../include)
target_compile_features(pedal_slot_check PRIVATE cxx_std_17)
add_dependencies(pedal-qwen4-bin pedal_slot_check)
add_test(NAME parity-slots COMMAND pedal_slot_check)
add_executable(pedal_xs_check ../tests/qwen4_xs.cpp)
target_compile_features(pedal_xs_check PRIVATE cxx_std_20)
set_property(TARGET pedal_xs_check PROPERTY MSVC_RUNTIME_LIBRARY MultiThreaded)
target_link_libraries(pedal_xs_check PRIVATE strata_quant)
add_dependencies(pedal-qwen4-bin pedal_xs_check)
add_test(NAME parity-xs COMMAND pedal_xs_check)
set_tests_properties(parity-xs PROPERTIES ENVIRONMENT "PEDAL_Q4_XS_AVX2=1")
add_executable(pedal_q4_parity ../tests/qwen4_parity.cpp)
target_compile_features(pedal_q4_parity PRIVATE cxx_std_20)
set_property(TARGET pedal_q4_parity PROPERTY MSVC_RUNTIME_LIBRARY MultiThreaded)
target_include_directories(pedal_q4_parity PRIVATE "${CMAKE_CURRENT_LIST_DIR}"
    "$<TARGET_PROPERTY:strata_kernels_cpu,INCLUDE_DIRECTORIES>")
target_compile_definitions(pedal_q4_parity PRIVATE "$<TARGET_PROPERTY:strata_kernels_cpu,COMPILE_DEFINITIONS>")
target_link_libraries(pedal_q4_parity PRIVATE strata_kernels_cpu)
add_executable(pedal_q4_decode_bench EXCLUDE_FROM_ALL ../bench/qwen4_decode.cpp)
target_compile_features(pedal_q4_decode_bench PRIVATE cxx_std_20)
set_property(TARGET pedal_q4_decode_bench PROPERTY MSVC_RUNTIME_LIBRARY MultiThreaded)
target_include_directories(pedal_q4_decode_bench PRIVATE "$<TARGET_PROPERTY:pedal_q4_parity,INCLUDE_DIRECTORIES>")
target_compile_definitions(pedal_q4_decode_bench PRIVATE "$<TARGET_PROPERTY:pedal_q4_parity,COMPILE_DEFINITIONS>")
target_link_libraries(pedal_q4_decode_bench PRIVATE strata_kernels_cpu)
add_dependencies(pedal-qwen4-bin pedal_q4_parity)
foreach(mask RANGE 0 3)
    add_test(NAME parity-${mask} COMMAND pedal_q4_parity ${mask})
    set_tests_properties(parity-${mask} PROPERTIES ENVIRONMENT "PEDAL_Q4_SCHEDULE=${mask};STRATA_ROW_PF=2048")
endforeach()
foreach(path RANGE 1 3)
    math(EXPR pf "${path} - 1")
    add_test(NAME parity-cpu-${path} COMMAND pedal_q4_parity 0)
    set_tests_properties(parity-cpu-${path} PROPERTIES TIMEOUT 25
        ENVIRONMENT "PEDAL_Q4_SCHEDULE=0;STRATA_ROW_PF=2048;PEDAL_Q4_CPU=${path};PEDAL_Q4_CPU_PF=${pf}")
endforeach()
foreach(mode IN ITEMS 1 2 3 6 7)
    add_test(NAME parity-four-${mode} COMMAND pedal_q4_parity 0)
    set_tests_properties(parity-four-${mode} PROPERTIES TIMEOUT 25
        ENVIRONMENT "PEDAL_Q4_SCHEDULE=0;STRATA_ROW_PF=2048;PEDAL_Q4_CPU=3;PEDAL_Q4_CPU_PF=1;PEDAL_Q4_FOUR=${mode}")
endforeach()
foreach(mode RANGE 1 3)
    add_test(NAME parity-vector-${mode} COMMAND pedal_q4_parity 0)
    set_tests_properties(parity-vector-${mode} PROPERTIES TIMEOUT 25
        ENVIRONMENT "PEDAL_Q4_SCHEDULE=0;STRATA_ROW_PF=2048;PEDAL_Q4_CPU=3;PEDAL_Q4_CPU_PF=1;PEDAL_Q4_FOUR=3;PEDAL_Q4_VECTOR=${mode}")
endforeach()
foreach(mode RANGE 1 2)
    add_test(NAME parity-bandwidth-${mode} COMMAND pedal_q4_parity 0)
    set_tests_properties(parity-bandwidth-${mode} PROPERTIES TIMEOUT 25
        ENVIRONMENT "PEDAL_Q4_SCHEDULE=0;STRATA_ROW_PF=2048;PEDAL_Q4_CPU=3;PEDAL_Q4_CPU_PF=1;PEDAL_Q4_FOUR=3;PEDAL_Q4_VECTOR=3;PEDAL_Q4_BW=${mode}")
endforeach()
foreach(pieces IN ITEMS 5 10)
    add_test(NAME parity-lanes-${pieces} COMMAND pedal_q4_parity 0)
    set_tests_properties(parity-lanes-${pieces} PROPERTIES TIMEOUT 25
        ENVIRONMENT "PEDAL_Q4_SCHEDULE=0;STRATA_ROW_PF=2048;PEDAL_Q4_CPU=3;PEDAL_Q4_CPU_PF=1;PEDAL_Q4_FOUR=3;PEDAL_Q4_VECTOR=3;PEDAL_Q4_TILES=${pieces};PEDAL_Q4_LANE_TRACE=1")
endforeach()
foreach(mode RANGE 1 7)
    add_test(NAME parity-decode-${mode} COMMAND pedal_q4_parity 0)
    set_tests_properties(parity-decode-${mode} PROPERTIES TIMEOUT 25
        ENVIRONMENT "PEDAL_Q4_SCHEDULE=0;STRATA_ROW_PF=2048;PEDAL_Q4_CPU=3;PEDAL_Q4_CPU_PF=1;PEDAL_Q4_FOUR=3;PEDAL_Q4_VECTOR=3;PEDAL_Q4_TILES=10;PEDAL_Q4_DECODE=${mode}")
endforeach()

# Always patch pristine inputs. Avoid touching the download cache and avoid
# invalidating other CUDA translation units on incremental builds.
find_package(Git REQUIRED)
set(overlay "${CMAKE_CURRENT_BINARY_DIR}/overlay")
set(patch "${CMAKE_CURRENT_LIST_DIR}/engine.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch}")
set(files src/kernels/cpu/pool.cpp src/program/generate.cpp src/quant/x86/dot_avx2.cpp src/core/mtp.cpp
    src/kernels/cuda/verify_kernels.cu src/kernels/cuda/iq_kernels.cu src/core/verify.cpp src/core/expert_source.cpp)
foreach(path IN LISTS files)
    configure_file("${base}/${path}" "${overlay}/${path}" COPYONLY)
endforeach()
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
        "${GIT_EXECUTABLE}" apply --no-index --whitespace=error "${patch}" "${CMAKE_CURRENT_LIST_DIR}/transfer.patch"
    WORKING_DIRECTORY "${overlay}"
    COMMAND_ERROR_IS_FATAL ANY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/transfer.patch")
foreach(file pedal_cuda.hpp pedal_transfer.hpp pedal_transfer.inl pedal_range.cuh pedal_verify.cuh pedal_cpu.inl pedal_lanes.hpp)
    configure_file("${CMAKE_CURRENT_LIST_DIR}/${file}" "${stage}/include/${file}" COPYONLY)
endforeach()
configure_file("${CMAKE_CURRENT_LIST_DIR}/../include/strata/core/iq3_reuse.hpp"
               "${stage}/include/pedal_slots.hpp" COPYONLY)
foreach(path IN LISTS files)
    file(SHA256 "${base}/${path}" original)
    file(SHA256 "${overlay}/${path}" adapted)
    if(original STREQUAL adapted)
        message(FATAL_ERROR "Pedal patch not applied to ${path}")
    endif()
    configure_file("${overlay}/${path}" "${stage}/${path}" COPYONLY)
endforeach()
configure_file("${CMAKE_CURRENT_LIST_DIR}/pedal_qwen4.hpp"
               "${stage}/src/kernels/cpu/pedal_qwen4.hpp" COPYONLY)
configure_file("${CMAKE_CURRENT_LIST_DIR}/pedal_xs.inl"
               "${stage}/src/quant/x86/pedal_xs.inl" COPYONLY)

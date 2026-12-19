cmake_minimum_required(VERSION 3.14)

if(NOT EXISTS "${TEST_EXE}" OR NOT SKIP_MARKER OR NOT SWEEP MATCHES "^(bounds|full)$")
    message(FATAL_ERROR "Set TEST_EXE to the built test-vulkan-q8-wmma executable, SKIP_MARKER and SWEEP (bounds or full)")
endif()

# The canary counts below are written for the 40-CU Radeon 8060S; any other device, or none, skips.
set(target_device "Radeon 8060S")
set(no_device_status 2)
execute_process(COMMAND "${TEST_EXE}" --device RESULT_VARIABLE status OUTPUT_VARIABLE device ERROR_VARIABLE device)
string(STRIP "${device}" device)
if(status STREQUAL "${no_device_status}" OR (status STREQUAL "0" AND NOT device MATCHES "${target_device}"))
    # SKIP_REGULAR_EXPRESSION turns the marker into a skip; CMake before 3.16 lacks it and fails the test instead
    message(FATAL_ERROR "${SKIP_MARKER}: ${device}")
elseif(NOT status STREQUAL "0")
    message(FATAL_ERROR "device probe exited with ${status}: ${device}")
endif()
message(STATUS "${device}")

string(RANDOM LENGTH 16 nonce)
set(work "${CMAKE_CURRENT_BINARY_DIR}/q8-wmma-${nonce}")
file(MAKE_DIRECTORY "${work}")

function(fail reason)
    file(REMOVE_RECURSE "${work}")
    message(FATAL_ERROR "${reason}")
endfunction()

function(run_arm m k n mode expected)
    if(mode STREQUAL "default")
        unset(ENV{GGML_VK_Q8_0_WMMA_PW})
    else()
        set(ENV{GGML_VK_Q8_0_WMMA_PW} 0)
    endif()
    set(output "${work}/${mode}.f32")
    file(REMOVE "${output}")
    execute_process(COMMAND "${TEST_EXE}" ${m} ${k} ${n} "${output}"
                    RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE log)
    string(REGEX MATCHALL "ggml_vulkan: Q8_0 WMMA producer waves engaged \\(" canaries "${log}")
    list(LENGTH canaries count)
    if(NOT status STREQUAL "0" OR NOT count EQUAL expected OR NOT EXISTS "${output}")
        fail("M=${m} K=${k} N=${n} ${mode}: exit ${status}, expected ${expected} PW canaries, got ${count}\n${log}")
    endif()
    # Two independently initialized matmuls in this process; compare both complete F32 outputs.
    math(EXPR expected_bytes "2 * ${m} * ${n} * 4")
    file(SIZE "${output}" bytes)
    if(NOT bytes EQUAL expected_bytes)
        fail("M=${m} K=${k} N=${n} ${mode}: expected ${expected_bytes} output bytes, got ${bytes}")
    endif()
endfunction()

function(check_case m k n)
    # 40 CUs: all widths through 32 split, as do 8 or 18 row tiles through N=64.
    # W17 also excludes M=1024 below N=32; above N=64 PW is never eligible.
    set(expected 0)
    if((m EQUAL 4096 OR m EQUAL 6912) AND n GREATER 32 AND n LESS_EQUAL 64)
        set(expected 1)
    endif()
    run_arm(${m} ${k} ${n} off 0)
    run_arm(${m} ${k} ${n} default ${expected})
    execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "${work}/off.f32" "${work}/default.f32"
                    RESULT_VARIABLE status)
    if(NOT status STREQUAL "0")
        fail("M=${m} K=${k} N=${n}: raw F32 Vulkan results differ with producer waves off vs default")
    endif()
    message(STATUS "M=${m} K=${k} N=${n}: byte-identical, PW canaries off/default=0/${expected}")
endfunction()

function(run_full_sweep)
    foreach(m IN ITEMS 4096 6912 2304 1024)
        foreach(k IN ITEMS 2304 4096 6912)
            foreach(n IN ITEMS 56 64 48 33 32 31 24 17 65 128)
                check_case(${m} ${k} ${n})
            endforeach()
        endforeach()
    endforeach()
endfunction()

# Both sides of each bound: PW at N 33 and 64 but not 32 or 65, PW only at M 4096/6912, the dense tile from N 17
# for M 2048-16384 but from N 32 below that, and no dense tile above M 16384 at any width.
function(run_bound_cases)
    foreach(shape IN ITEMS 4096:2304:33 4096:2304:64 6912:6912:56 4096:2304:32 4096:2304:65 2304:2304:56
                           4096:2304:17 1024:2304:32 1024:2304:31 16384:2304:128 16512:2304:128)
        string(REPLACE ":" ";" mkn "${shape}")
        check_case(${mkn})
    endforeach()
endfunction()

# Each set starts with an engaging case, so unsupported devices fail before the negative controls run.
if(SWEEP STREQUAL "full")
    run_full_sweep()
else()
    run_bound_cases()
endif()
file(REMOVE_RECURSE "${work}")

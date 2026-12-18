# Build the DSP companions with upstream Clang and LLD while CMake targets Android.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
include(htp/sources.cmake)
set(dsp_src "${CMAKE_CURRENT_SOURCE_DIR}/llvm")
set(htp "${CMAKE_CURRENT_SOURCE_DIR}/htp")
set(cc "${GGML_HEXAGON_LLVM}/bin/clang")
set(ld "${GGML_HEXAGON_LLVM}/bin/ld.lld")
if(NOT EXISTS "${cc}" OR NOT EXISTS "${ld}")
    message(FATAL_ERROR "GGML_HEXAGON_LLVM must contain bin/clang and bin/ld.lld")
endif()

list(TRANSFORM HTP_C_SOURCES PREPEND "${htp}/")
list(APPEND HTP_C_SOURCES "${dsp_src}/control.c")

# Reuse the empty link stub source for Clang's target flag check.
set(empty_src "${CMAKE_CURRENT_BINARY_DIR}/empty.c")
if(NOT EXISTS "${empty_src}")
    file(WRITE "${empty_src}" "")
endif()

function(build_htp_llvm_skel version)
    set(arch -target hexagon -mcpu=hexagon${version} -fPIC)
    set(hvx -mhvx -mhvx-length=128B -mhmx -mhvx-ieee-fp)
    if(version STREQUAL "v79")
        list(APPEND hvx -mhvx-qfloat=legacy -DHTP_LLVM_LEGACY_QFLOAT=1)
    endif()
    execute_process(COMMAND "${cc}" ${arch} ${hvx} -ffreestanding -fsyntax-only "${empty_src}"
        RESULT_VARIABLE status ERROR_VARIABLE reason)
    if(NOT status EQUAL 0)
        if(version IN_LIST device_archs)
            message(FATAL_ERROR "Cannot build Hexagon ${version}: ${reason}")
        endif()
        return()
    endif()

    set(dsp_dir "${CMAKE_CURRENT_BINARY_DIR}/llvm-${version}")
    set(skel libggml-htp-${version}.so)
    # Supply just the declarations needed by the freestanding C sources.
    foreach(header assert math stdio stdlib string qurt qurt_futex qurt_thread qurt_hvx
                   qurt_memory HAP_farf HAP_perf HAP_mem HAP_power HAP_dcvs HAP_ps
                   HAP_compute_res HAP_etm_config remote)
        file(GENERATE OUTPUT "${dsp_dir}/include/${header}.h" CONTENT "#include \"platform.h\"\n")
    endforeach()
    set(objects)
    foreach(source IN LISTS HTP_C_SOURCES)
        get_filename_component(stem "${source}" NAME_WE)
        set(obj "${dsp_dir}/${stem}.o")
        add_custom_command(OUTPUT "${obj}"
            COMMAND "${cc}" ${arch} ${hvx}
                    -DGGML_HTP_LLVM=1 -DGGML_HTP_SONAME="${skel}" -ffreestanding -fno-stack-protector -O2 -G0 -DNDEBUG -std=gnu11
                    "-I${dsp_src}/dsp" "-I${dsp_src}" "-I${dsp_dir}/include" "-I${dsp_src}/fastrpc"
                    "-I${htp}" "-I${CMAKE_CURRENT_SOURCE_DIR}" "-I${CMAKE_CURRENT_SOURCE_DIR}/.."
                    "-I${CMAKE_CURRENT_SOURCE_DIR}/../../include" -include platform.h
                    -MMD -MF "${obj}.d" -c "${source}" -o "${obj}"
            DEPENDS "${source}" "${cc}" DEPFILE "${obj}.d" VERBATIM)
        list(APPEND objects "${obj}")
    endforeach()

    # These empty link inputs only record DT_NEEDED names for the firmware loader.
    # Do not install them or put them in the Android library output folder.
    add_custom_command(OUTPUT "${dsp_dir}/empty.o"
        COMMAND "${cc}" ${arch} -c "${empty_src}" -o "${dsp_dir}/empty.o"
        DEPENDS "${empty_src}" "${cc}" VERBATIM)
    foreach(soname libc.so libgcc.so)
        add_custom_command(OUTPUT "${dsp_dir}/${soname}"
            COMMAND "${ld}" -shared -soname "${soname}" "${dsp_dir}/empty.o" -o "${dsp_dir}/${soname}"
            DEPENDS "${dsp_dir}/empty.o" "${ld}" VERBATIM)
        list(APPEND objects "${dsp_dir}/${soname}")
    endforeach()
    # Keep compiler checks out of the Android output directory. Only the
    # device-tested revisions below get a deployable name and install rule.
    set(checked "${dsp_dir}/companion.elf")
    add_custom_command(OUTPUT "${checked}"
        COMMAND "${ld}" -shared -Bsymbolic --hash-style=sysv -z max-page-size=4096 --no-rosegment
                -z norelro -z separate-loadable-segments -soname "${skel}" ${objects} -o "${dsp_dir}/linked.elf"
        COMMAND "${Python3_EXECUTABLE}" "${htp}/htp-swiv.py" -i "${dsp_dir}/linked.elf" -o "${checked}"
        DEPENDS ${objects} "${ld}" "${htp}/htp-swiv.py" VERBATIM)
    add_custom_target(htp-llvm-check-${version} DEPENDS "${checked}")
    add_dependencies(htp-llvm-check-all htp-llvm-check-${version})

    if(version IN_LIST device_archs)
        set(output "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${skel}")
        add_custom_command(OUTPUT "${output}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
            COMMAND "${CMAKE_COMMAND}" -E copy "${checked}" "${output}"
            DEPENDS "${checked}" VERBATIM)
        add_custom_target(htp-llvm-${version} DEPENDS "${output}")
        add_dependencies(ggml-hexagon htp-llvm-${version})
        install(FILES "${output}" TYPE LIB)
    endif()
endfunction()

# This is the single release list for building, installing and host lookup.
# Promote a revision here only after testing on a matching device.
set(device_archs v69 v79)
add_custom_target(htp-llvm-check-all)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${cc}")

# FastRPC ARCH_VER identifies numeric revisions only. Do not silently map
# compiler variants such as v71t onto a different processor.
execute_process(COMMAND "${cc}" --target=hexagon --print-supported-cpus
    OUTPUT_VARIABLE cpu_list ERROR_VARIABLE cpu_list RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Cannot enumerate LLVM Hexagon CPUs: ${cpu_list}")
endif()
string(REGEX MATCHALL "hexagonv[0-9]+[a-zA-Z0-9_-]*" cpus "${cpu_list}")
list(FILTER cpus INCLUDE REGEX "^hexagonv[0-9]+$")
list(TRANSFORM cpus REPLACE "^hexagon" "")
list(REMOVE_DUPLICATES cpus)

foreach(version IN LISTS device_archs)
    if(NOT version IN_LIST cpus)
        message(FATAL_ERROR "LLVM lacks required Hexagon target ${version}")
    endif()
endforeach()

foreach(version IN LISTS cpus)
    build_htp_llvm_skel(${version})
endforeach()

message(STATUS "hexagon: shipping LLVM companions: ${device_archs}")
list(TRANSFORM device_archs REPLACE "^v" "" OUTPUT_VARIABLE device_ids)
list(JOIN device_ids "," arch_ids)
target_compile_definitions(ggml-hexagon PRIVATE "GGML_HTP_LLVM_ARCHS=${arch_ids}")

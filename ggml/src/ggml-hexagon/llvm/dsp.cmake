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

function(build_htp_llvm_skel version)
    set(dsp_dir "${CMAKE_CURRENT_BINARY_DIR}/llvm-${version}")
    set(skel libggml-htp-${version}.so)
    set(arch -target hexagon -mcpu=hexagon${version} -fPIC)
    set(hvx -mhvx -mhvx-length=128B -mhmx)
    if(version STREQUAL "v79")
        list(APPEND hvx -mhvx-qfloat=legacy)
    endif()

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
            COMMAND "${cc}" ${arch} ${hvx} -mhvx-ieee-fp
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
    file(GENERATE OUTPUT "${dsp_dir}/empty.c" CONTENT "/* No host code. */\n")
    add_custom_command(OUTPUT "${dsp_dir}/empty.o"
        COMMAND "${cc}" ${arch} -c "${dsp_dir}/empty.c" -o "${dsp_dir}/empty.o"
        DEPENDS "${dsp_dir}/empty.c" "${cc}" VERBATIM)
    foreach(soname libc.so libgcc.so)
        add_custom_command(OUTPUT "${dsp_dir}/${soname}"
            COMMAND "${ld}" -shared -soname "${soname}" "${dsp_dir}/empty.o" -o "${dsp_dir}/${soname}"
            DEPENDS "${dsp_dir}/empty.o" "${ld}" VERBATIM)
        list(APPEND objects "${dsp_dir}/${soname}")
    endforeach()
    set(output "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${skel}")
    add_custom_command(OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        COMMAND "${ld}" -shared -Bsymbolic --hash-style=sysv -z max-page-size=4096 --no-rosegment
                -z norelro -z separate-loadable-segments -soname "${skel}" ${objects} -o "${dsp_dir}/${skel}"
        COMMAND "${Python3_EXECUTABLE}" "${htp}/htp-swiv.py" -i "${dsp_dir}/${skel}" -o "${output}"
        DEPENDS ${objects} "${ld}" "${htp}/htp-swiv.py" VERBATIM)
    add_custom_target(htp-llvm-${version} DEPENDS "${output}")
    add_dependencies(ggml-hexagon htp-llvm-${version})
    install(FILES "${output}" TYPE LIB)
endfunction()

build_htp_llvm_skel(v69)
build_htp_llvm_skel(v79)

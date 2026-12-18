cmake_minimum_required(VERSION 3.22.1)
if (POLICY CMP0147)
    # Parallel build custom build steps
    cmake_policy(SET CMP0147 NEW)
endif()

if (GGML_STATIC AND GGML_VULKAN_SHADERC_SHARED AND UNIX AND NOT APPLE AND NOT CYGWIN)
    message(FATAL_ERROR "GGML_STATIC uses -static and cannot link a shared Shaderc wrapper. Disable GGML_VULKAN_SHADERC_SHARED or GGML_STATIC.")
endif()

find_package(Vulkan REQUIRED)
# clang-cl's checked STL iterators break the Vulkan backend in Debug builds.
# Set the flag here so the separately built Shaderc library uses the same STL ABI.
if (MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    string(APPEND CMAKE_CXX_FLAGS " -D_ITERATOR_DEBUG_LEVEL=0")
endif()

include(cmake/shaderc.cmake)
ggml_vk_add_shaderc()

if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # Parallel build object files
    add_definitions(/MP)
endif()

# Add options to disable cooperative matrix support
option(GGML_VULKAN_DISABLE_COOPMAT "Disable VK_KHR_cooperative_matrix support" OFF)
option(GGML_VULKAN_DISABLE_COOPMAT2 "Disable VK_NV_cooperative_matrix2 support" OFF)

function(detect_host_compiler)
    if (CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
        find_program(HOST_C_COMPILER NAMES cl gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES cl g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    else()
        find_program(HOST_C_COMPILER NAMES gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    endif()
    set(HOST_C_COMPILER "${HOST_C_COMPILER}" PARENT_SCOPE)
    set(HOST_CXX_COMPILER "${HOST_CXX_COMPILER}" PARENT_SCOPE)
endfunction()

ggml_add_backend_library(ggml-vulkan
                         ggml-vulkan.cpp
                         ../../include/ggml-vulkan.h
                         ggml-vulkan-types.h
                         ggml-vulkan-push-constants.h
                         ggml-vulkan-common.h
                         ggml-vulkan-buffers.cpp
                         ggml-vulkan-comm.cpp
                         ggml-vulkan-debug.cpp
                        )

# hide symbols, so dlclosed duplicate copies cannot interpose them
set_target_properties(ggml-vulkan PROPERTIES
                      CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN ON)

target_link_libraries(ggml-vulkan PRIVATE Vulkan::Vulkan)
target_include_directories(ggml-vulkan
    PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}
        ../../../vendor

)
if (ANDROID)
    # The Android NDK ships only the C Vulkan headers (vulkan/vulkan.h). The
    # ggml Vulkan backend additionally needs the C++ bindings
    # (vulkan/vulkan.hpp), which the NDK does not provide. Fetch a pinned,
    # header-only copy so the Android Vulkan build works out of the box.
    include(FetchContent)
    # SOURCE_SUBDIR points at a directory without a CMakeLists.txt so that
    # FetchContent only downloads the headers and does NOT add_subdirectory()
    # their project (Vulkan-Headers would otherwise re-declare the
    # Vulkan::Headers target already created by find_package(Vulkan)).
    FetchContent_Declare(
        vulkan_headers
        GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
        GIT_TAG        vulkan-sdk-1.4.350.1
        GIT_SHALLOW    TRUE
        SOURCE_SUBDIR  headers-only-no-build
    )
    FetchContent_MakeAvailable(vulkan_headers)
    # The NDK has no spirv/unified1/spirv.hpp either. Use the copy of the pinned Shaderc build, also with GGML_VULKAN_SHADERC_SHARED.
    target_include_directories(ggml-vulkan PRIVATE
        "${vulkan_headers_SOURCE_DIR}/include"
        $<TARGET_PROPERTY:ggml-vulkan::shaderc,INTERFACE_INCLUDE_DIRECTORIES>)
endif()

if (FORCE_GGML_VK_PERF_LOGGER)
  add_compile_definitions(FORCE_GGML_VK_PERF_LOGGER)
endif()

if (GGML_VULKAN_CHECK_RESULTS)
    add_compile_definitions(GGML_VULKAN_CHECK_RESULTS)
    # the result-checking path computes a CPU reference graph via
    # ggml_graph_compute_with_ctx(), which is defined in ggml-cpu
    target_link_libraries(ggml-vulkan PRIVATE ggml-cpu)
endif()

if (GGML_VULKAN_DISABLE_COOPMAT)
    message(STATUS "VK_KHR_cooperative_matrix support disabled by GGML_VULKAN_DISABLE_COOPMAT")
    add_compile_definitions(GGML_VULKAN_DISABLE_COOPMAT)
endif()

if (GGML_VULKAN_DISABLE_COOPMAT2)
    message(STATUS "VK_NV_cooperative_matrix2 support disabled by GGML_VULKAN_DISABLE_COOPMAT2")
    add_compile_definitions(GGML_VULKAN_DISABLE_COOPMAT2)
endif()

if (GGML_VULKAN_DEBUG)
    add_compile_definitions(GGML_VULKAN_DEBUG)
endif()

if (GGML_VULKAN_BUILD_ADRENO_SHADERS)
    add_compile_definitions(GGML_VULKAN_BUILD_ADRENO_SHADERS)
endif()
list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -DGGML_VULKAN_BUILD_ADRENO_SHADERS=${GGML_VULKAN_BUILD_ADRENO_SHADERS})

if (GGML_VULKAN_MEMORY_DEBUG)
    add_compile_definitions(GGML_VULKAN_MEMORY_DEBUG)
endif()

if (GGML_VULKAN_SHADER_DEBUG_INFO)
    add_compile_definitions(GGML_VULKAN_SHADER_DEBUG_INFO)
endif()

if (GGML_VULKAN_VALIDATE)
    add_compile_definitions(GGML_VULKAN_VALIDATE)
endif()

if (GGML_VULKAN_RUN_TESTS)
    add_compile_definitions(GGML_VULKAN_RUN_TESTS)
    # the test path also calls ggml_graph_compute_with_ctx() (ggml-cpu)
    target_link_libraries(ggml-vulkan PRIVATE ggml-cpu)
endif()

# Set up toolchain for host compilation whether cross-compiling or not
if (CMAKE_CROSSCOMPILING)
    if (GGML_VULKAN_SHADERS_GEN_TOOLCHAIN)
        set(HOST_CMAKE_TOOLCHAIN_FILE ${GGML_VULKAN_SHADERS_GEN_TOOLCHAIN})
    else()
        detect_host_compiler()
        if (NOT HOST_C_COMPILER OR NOT HOST_CXX_COMPILER)
            message(FATAL_ERROR "Host compiler not found")
        else()
            message(STATUS "Host compiler: ${HOST_C_COMPILER} ${HOST_CXX_COMPILER}")
        endif()
        configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cmake/host-toolchain.cmake.in ${CMAKE_BINARY_DIR}/host-toolchain.cmake @ONLY)
        set(HOST_CMAKE_TOOLCHAIN_FILE ${CMAKE_BINARY_DIR}/host-toolchain.cmake)
    endif()
else()
    # For non-cross-compiling, use empty toolchain (use host compiler)
    set(HOST_CMAKE_TOOLCHAIN_FILE "")
endif()

include(ExternalProject)

if (CMAKE_CROSSCOMPILING)
    list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -DCMAKE_TOOLCHAIN_FILE=${HOST_CMAKE_TOOLCHAIN_FILE})
    message(STATUS "vulkan-shaders-gen toolchain file: ${HOST_CMAKE_TOOLCHAIN_FILE}")
endif()

ExternalProject_Add(
    vulkan-shaders-gen
    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/gen
    CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${CMAKE_BINARY_DIR}/$<CONFIG>
               -DCMAKE_INSTALL_BINDIR=.
               -DCMAKE_BUILD_TYPE=$<CONFIG>
               ${VULKAN_SHADER_GEN_CMAKE_ARGS}

    BUILD_COMMAND ${CMAKE_COMMAND} --build . --config $<CONFIG>
    BUILD_ALWAYS  TRUE

    # NOTE: When DESTDIR is set using Makefile generators and
    # "make install" triggers the build step, vulkan-shaders-gen
    # would be installed into the DESTDIR prefix, so it is unset
    # to ensure that does not happen.

    INSTALL_COMMAND ${CMAKE_COMMAND} -E env --unset=DESTDIR
                    ${CMAKE_COMMAND} --install . --config $<CONFIG>
)

set (_ggml_vk_host_suffix $<IF:$<STREQUAL:${CMAKE_HOST_SYSTEM_NAME},Windows>,.exe,>)
set (_ggml_vk_genshaders_dir "${CMAKE_BINARY_DIR}/$<CONFIG>")
set (_ggml_vk_genshaders_cmd "${_ggml_vk_genshaders_dir}/vulkan-shaders-gen${_ggml_vk_host_suffix}")
set (_ggml_vk_header     "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shaders.hpp")
set (_ggml_vk_input_dir  "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders")

file(GLOB _ggml_vk_shader_files CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.comp")
set_source_files_properties(${_ggml_vk_shader_files} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-vulkan PRIVATE ${_ggml_vk_shader_files})

# Because external projects do not provide source-level tracking,
# the vulkan-shaders-gen sources need to be explicitly added to
# ensure that changes will cascade into shader re-generation.

file(GLOB _ggml_vk_shaders_gen_sources
          CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.cpp"
                            "${_ggml_vk_input_dir}/*.h")

set(variants "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shader-variants.cpp")
add_custom_command(
    OUTPUT ${_ggml_vk_header} ${variants}
    COMMAND ${_ggml_vk_genshaders_cmd} ${_ggml_vk_header} ${variants}
    DEPENDS ${_ggml_vk_shaders_gen_sources} vulkan-shaders-gen
    COMMENT "Generate Vulkan shader variant definitions"
    VERBATIM)

set(sources "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shader-sources.cpp")
file(GLOB_RECURSE includes CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.glsl")
add_custom_command(
    OUTPUT ${sources}
    COMMAND ${CMAKE_COMMAND} -DINPUT_DIR=${_ggml_vk_input_dir} -DOUTPUT=${sources}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shader-sources.cmake
    DEPENDS ${_ggml_vk_shader_files} ${includes} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shader-sources.cmake
    COMMENT "Embed Vulkan shader sources"
    VERBATIM)

target_sources(ggml-vulkan PRIVATE ${_ggml_vk_header} ${variants})
target_include_directories(ggml-vulkan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
source_group("Generated Vulkan shaders" FILES ${_ggml_vk_header} ${variants} ${sources})

if (GGML_VULKAN_SHADERC_SHARED)
    # A shared library exports only ggml_vk_compile_shader, so the Shaderc, glslang and SPIRV-Tools symbols cannot clash with other copies in a static link.
    add_library(ggml-vulkan-shaderc SHARED ggml-vulkan-shaderc.cpp ${sources})
    target_compile_definitions(ggml-vulkan-shaderc PRIVATE GGML_VK_SHADERC_BUILD PUBLIC GGML_VK_SHADERC_SHARED)
    set_target_properties(ggml-vulkan-shaderc PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_link_libraries(ggml-vulkan-shaderc PRIVATE ggml-vulkan::shaderc)
    target_link_libraries(ggml-vulkan PRIVATE ggml-vulkan-shaderc)
    install(TARGETS ggml-vulkan-shaderc EXPORT ggml-vulkan-shaderc-targets)
    # ggml-config.cmake includes this file from its own directory
    install(EXPORT ggml-vulkan-shaderc-targets NAMESPACE ggml:: DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/ggml)
else()
    target_sources(ggml-vulkan PRIVATE ggml-vulkan-shaderc.cpp ${sources})
    # For a static lib, a plain PRIVATE link leaks the build-only Shaderc target into the installed ggml-targets export and breaks find_package(ggml). The export links the installed archive instead.
    target_link_libraries(ggml-vulkan PRIVATE
        $<BUILD_INTERFACE:ggml-vulkan::shaderc>
        $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_LIBDIR}/${CMAKE_STATIC_LIBRARY_PREFIX}ggml-vulkan-shaderc-combined${CMAKE_STATIC_LIBRARY_SUFFIX}>)
endif()

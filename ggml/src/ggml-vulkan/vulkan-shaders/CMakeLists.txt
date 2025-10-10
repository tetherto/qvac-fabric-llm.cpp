cmake_minimum_required(VERSION 3.19)
project("vulkan-shaders-gen" C CXX)

option(GGML_VULKAN_BUILD_ADRENO_SHADERS "Build Adreno-specific shader variants" ON)

if (GGML_VULKAN_BUILD_ADRENO_SHADERS)
    add_compile_definitions(GGML_VULKAN_BUILD_ADRENO_SHADERS)
    message(STATUS "Building Adreno-specific shaders")
endif()

set(TARGET vulkan-shaders-gen)
add_executable(${TARGET} vulkan-shaders-gen.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

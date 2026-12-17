cmake_minimum_required(VERSION 3.19)
project(dflow_cuda_lowmem LANGUAGES C CXX)

# Build this example separately so normal Fabric builds need no Python runtime.
get_filename_component(FABRIC_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
set(BUILD_LLAMA OFF CACHE BOOL "" FORCE)
set(FABRIC_BUILD_DIFFUSION ON CACHE BOOL "" FORCE)
set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SD_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(SD_WEBP OFF CACHE BOOL "" FORCE)
set(SD_WEBM OFF CACHE BOOL "" FORCE)
set(SD_CUDA ON CACHE BOOL "" FORCE)
set(GGML_CUDA ON CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CUDA_FORCE_CUBLAS ON CACHE BOOL "" FORCE)
set(GGML_CUDA_GRAPHS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA_FA ON CACHE BOOL "" FORCE)
set(GGML_CUDA_FA_ALL_QUANTS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 17)
add_subdirectory("${FABRIC_SOURCE_DIR}" fabric)

add_library(dflow-native-lowmem SHARED bridge.cpp)
target_include_directories(dflow-native-lowmem PRIVATE
    "${FABRIC_SOURCE_DIR}/engines/diffusion/src"
    "${FABRIC_SOURCE_DIR}/engines/diffusion/include"
    "${FABRIC_SOURCE_DIR}/engines/diffusion/thirdparty")
target_link_libraries(dflow-native-lowmem PRIVATE stable-diffusion ggml-cuda)
set_target_properties(dflow-native-lowmem PROPERTIES
    CXX_VISIBILITY_PRESET default
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-coreml-ffn.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-lora-training.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-load-input.cpp
    llama-model-load.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(
  llama
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/llama>)

target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (LLAMA_COREML)
    target_sources(llama PRIVATE llama-coreml.mm)
    target_compile_definitions(llama PRIVATE LLAMA_USE_COREML)
    target_link_libraries(llama PRIVATE "-framework CoreML" "-framework Foundation")
    set_source_files_properties(llama-coreml.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc" SKIP_UNITY_BUILD_INCLUSION ON)
    set_target_properties(llama PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

if (LLAMA_QWEN_APPLE_STREAMING)
    if (BUILD_SHARED_LIBS OR NOT TARGET ggml-metal OR GGML_BACKEND_DL)
        message(FATAL_ERROR "LLAMA_QWEN_APPLE_STREAMING requires a static Apple build with linked Metal")
    endif()
    target_sources(llama PRIVATE llama-coreml-lin.mm)
    target_compile_definitions(llama PRIVATE LLAMA_QWEN_APPLE_STREAMING GGML_METAL_CUSTOM_OPS)
    target_compile_definitions(ggml-metal PRIVATE GGML_METAL_CUSTOM_OPS LLAMA_QWEN_APPLE_STREAMING)
    target_link_libraries(llama PRIVATE ggml-metal "-framework CoreML" "-framework Foundation" "-framework Metal" "-framework CoreVideo" "-framework CoreGraphics")
    set_source_files_properties(llama-coreml-lin.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc" SKIP_UNITY_BUILD_INCLUSION ON)
    set_target_properties(llama PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
endif()

if (LLAMA_COREML_FFN)
    if (NOT TARGET ggml-metal OR GGML_BACKEND_DL)
        message(FATAL_ERROR "LLAMA_COREML_FFN requires a linked Metal backend (GGML_BACKEND_DL=OFF); use -DLLAMA_COREML_FFN=OFF to build only the Core ML embedding sidecar")
    endif()
    include(${CMAKE_CURRENT_SOURCE_DIR}/llama-coreml-ffn-templates.cmake)
    target_sources(llama PRIVATE llama-coreml-ffn.mm)
    target_compile_definitions(llama PRIVATE LLAMA_USE_COREML_FFN GGML_METAL_CUSTOM_OPS)
    target_compile_definitions(ggml-metal PRIVATE GGML_METAL_CUSTOM_OPS)
    target_link_libraries(llama PRIVATE ggml-metal "-framework CoreML" "-framework Foundation" "-framework Metal")
    set_source_files_properties(llama-coreml-ffn.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc" SKIP_UNITY_BUILD_INCLUSION ON)
    set_target_properties(llama PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
endif()

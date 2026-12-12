# ggml-coreml: CoreML as the ANE front door for GGML_OP_MUL_MAT.
# Apple Silicon only; everything else stays on Metal/CPU.

if (NOT APPLE)
    message(FATAL_ERROR "ggml-coreml requires Apple (macOS 15+, Apple Silicon); leave GGML_COREML=OFF elsewhere")
endif()

ggml_add_backend_library(ggml-coreml
                         ggml-coreml.cpp
                        )

target_link_libraries(ggml-coreml PRIVATE
                      "-framework CoreML"
                      "-framework Foundation"
                      "-framework IOSurface"
                     )

# M1: the CoreML runtime + the numerics/bench harness (Apple-only).

if (APPLE)
    find_library(COREML_FRAMEWORK CoreML)
    find_library(FOUNDATION_FRAMEWORK Foundation)
    add_library(ggml-coreml-runtime OBJECT ggml-coreml-runtime.mm)
    target_link_libraries(ggml-coreml-runtime PRIVATE ${COREML_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
    target_include_directories(ggml-coreml-runtime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    add_executable(ggml-coreml-m1-harness ggml-coreml-m1-harness.mm ggml-coreml-runtime.mm)
    set_source_files_properties(ggml-coreml-runtime.mm PROPERTIES COMPILE_OPTIONS "-x objective-c++")
    target_link_libraries(ggml-coreml-m1-harness PRIVATE ggml ${COREML_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
    target_include_directories(ggml-coreml-m1-harness PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${CMAKE_CURRENT_SOURCE_DIR}/..)   # ggml-quants.h (this ggml keeps the API surface in src/)
endif()

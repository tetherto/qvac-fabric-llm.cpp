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

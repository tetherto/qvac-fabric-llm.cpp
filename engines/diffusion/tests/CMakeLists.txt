include_directories("${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/thirdparty")
add_executable(test-ltx-rope test-ltx-rope.cpp)
target_link_libraries(test-ltx-rope PRIVATE stable-diffusion)
add_test(NAME test-ltx-rope COMMAND test-ltx-rope)
if(GGML_CUDA AND sd_ggml_rope_flux_ext_decl AND NOT SD_USE_UPSTREAM_GGML)
    add_test(NAME test-ltx-rope-cuda COMMAND test-ltx-rope --cuda)
    set_tests_properties(test-ltx-rope-cuda PROPERTIES LABELS "gpu;cuda")
endif()

option(SD_TEST_METAL "sd: register Metal runtime tests (requires a Metal device)" OFF)
if(SD_TEST_METAL)
    if(NOT GGML_METAL OR NOT sd_ggml_rope_flux_decl OR SD_USE_UPSTREAM_GGML)
        message(FATAL_ERROR "SD_TEST_METAL requires the Metal backend and Flux RoPE support")
    endif()
    add_test(NAME test-ltx-rope-metal COMMAND test-ltx-rope --metal)
    set_tests_properties(test-ltx-rope-metal PROPERTIES LABELS "gpu;metal")
endif()

add_executable(test-vae-routing test-vae-routing.cpp)
target_link_libraries(test-vae-routing PRIVATE stable-diffusion)
add_test(NAME test-vae-routing COMMAND test-vae-routing)

add_executable(test-graph-signature test-graph-signature.cpp)
target_link_libraries(test-graph-signature PRIVATE stable-diffusion)
add_test(NAME test-graph-signature COMMAND test-graph-signature)

add_executable(test-measurement-reuse test-measurement-reuse.cpp)
target_include_directories(test-measurement-reuse PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test-measurement-reuse PRIVATE stable-diffusion)
add_test(NAME test-measurement-reuse COMMAND test-measurement-reuse)

add_executable(test-view-pinning test-view-pinning.cpp)
target_include_directories(test-view-pinning PRIVATE "${SD_GGML_SOURCE_DIR}/src")
target_link_libraries(test-view-pinning PRIVATE stable-diffusion)
add_test(NAME test-view-pinning COMMAND test-view-pinning)

add_executable(test-diffusion-fit-params test-fit-params.cpp)
target_include_directories(test-diffusion-fit-params PRIVATE "${PROJECT_SOURCE_DIR}/src" "${SD_GGML_SOURCE_DIR}/src")
target_link_libraries(test-diffusion-fit-params PRIVATE stable-diffusion ${CMAKE_THREAD_LIBS_INIT})
add_test(NAME test-diffusion-fit-params COMMAND test-diffusion-fit-params)

add_executable(test-upscaler-fit test_upscaler_fit.cpp)
target_link_libraries(test-upscaler-fit PRIVATE stable-diffusion)
add_test(NAME test-upscaler-fit COMMAND test-upscaler-fit)

add_executable(test-abot-fit test_abot_fit.cpp)
target_link_libraries(test-abot-fit PRIVATE stable-diffusion)
add_test(NAME test-abot-fit COMMAND test-abot-fit)

add_executable(test-safetensors-metadata test_safetensors_metadata.cpp)
target_include_directories(test-safetensors-metadata PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test-safetensors-metadata PRIVATE stable-diffusion ${CMAKE_THREAD_LIBS_INIT})
add_test(NAME test-safetensors-metadata COMMAND test-safetensors-metadata)

add_executable(test-ltx-vae-temporal test-ltx-vae-temporal.cpp)
target_link_libraries(test-ltx-vae-temporal PRIVATE stable-diffusion)
add_test(NAME test-ltx-vae-temporal COMMAND test-ltx-vae-temporal)

add_executable(test-ltx-vae-decoder-streaming
    test-ltx-vae-decoder-streaming.cpp)
target_link_libraries(test-ltx-vae-decoder-streaming
    PRIVATE stable-diffusion)
add_test(NAME test-ltx-vae-decoder-streaming
    COMMAND test-ltx-vae-decoder-streaming)

add_executable(test-ltx-conditioning test-ltx-conditioning.cpp)
target_link_libraries(test-ltx-conditioning PRIVATE stable-diffusion)
add_test(NAME test-ltx-conditioning COMMAND test-ltx-conditioning)

add_executable(test-lora-validation test-lora-validation.cpp)
target_link_libraries(test-lora-validation PRIVATE stable-diffusion)
add_test(NAME test-lora-validation COMMAND test-lora-validation)

add_executable(test-common-json
    test-common-json.cpp
    ../examples/common/common.cpp
    ../examples/common/log.cpp
    ../examples/common/media_io.cpp
    ../examples/common/media_metadata.cpp
    ../examples/common/generation_metadata.cpp)
target_include_directories(test-common-json PRIVATE
    "${PROJECT_SOURCE_DIR}/examples"
    "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test-common-json
    PRIVATE stable-diffusion zip ${CMAKE_THREAD_LIBS_INIT})
add_test(NAME test-common-json COMMAND test-common-json)

add_executable(test-gguf-comfy-shape test-gguf-comfy-shape.cpp)
target_include_directories(test-gguf-comfy-shape PRIVATE
    "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test-gguf-comfy-shape PRIVATE stable-diffusion)
add_test(NAME test-gguf-comfy-shape COMMAND test-gguf-comfy-shape)

add_executable(test-abot-streaming test-abot-streaming.cpp)
target_link_libraries(test-abot-streaming PRIVATE stable-diffusion ${CMAKE_THREAD_LIBS_INIT})
add_test(NAME test-abot-streaming COMMAND test-abot-streaming)

add_executable(test-vae-name-conversion test-vae-name-conversion.cpp)
target_include_directories(test-vae-name-conversion PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test-vae-name-conversion PRIVATE stable-diffusion ${CMAKE_THREAD_LIBS_INIT})
add_test(NAME test-vae-name-conversion COMMAND test-vae-name-conversion)

add_executable(test-safetensors-convrot test-safetensors-convrot.cpp)
target_include_directories(test-safetensors-convrot PRIVATE
    "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test-safetensors-convrot PRIVATE stable-diffusion zip ${CMAKE_THREAD_LIBS_INIT})
add_test(NAME test-safetensors-convrot COMMAND test-safetensors-convrot)

add_executable(test-qwen-image-21 test_qwen_image_21.cpp)
target_include_directories(test-qwen-image-21 PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test-qwen-image-21 PRIVATE stable-diffusion)
add_test(NAME test-qwen-image-21 COMMAND test-qwen-image-21)

add_executable(test-h3-localops test-h3-localops.cpp)
target_include_directories(test-h3-localops PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test-h3-localops PRIVATE stable-diffusion)
add_test(NAME test-h3-localops COMMAND test-h3-localops)

add_executable(test-group-norm-row-norm test-group-norm-row-norm.cpp)
target_link_libraries(test-group-norm-row-norm PRIVATE stable-diffusion)
add_test(NAME test-group-norm-row-norm COMMAND test-group-norm-row-norm)

add_executable(test-conv-subsample test-conv-subsample.cpp)
target_link_libraries(test-conv-subsample PRIVATE stable-diffusion)
add_test(NAME test-conv-subsample COMMAND test-conv-subsample)

add_executable(test-spatial-transformer-tokens test-spatial-transformer-tokens.cpp)
target_link_libraries(test-spatial-transformer-tokens PRIVATE stable-diffusion)
add_test(NAME test-spatial-transformer-tokens COMMAND test-spatial-transformer-tokens)

add_executable(test-convert-norm-types test-convert-norm-types.cpp)
target_link_libraries(test-convert-norm-types PRIVATE stable-diffusion)
add_test(NAME test-convert-norm-types COMMAND test-convert-norm-types)

add_executable(test-flash-attention-auto test-flash-attention-auto.cpp)
target_include_directories(test-flash-attention-auto PRIVATE "${PROJECT_SOURCE_DIR}/src")
add_test(NAME test-flash-attention-auto COMMAND test-flash-attention-auto)

# CoreML sidecars. Needs fixtures from tests/coreml/make_fixtures.py (coremltools), so it is not an add_test:
#   python tests/coreml/make_fixtures.py build/coreml-fixtures && build/bin/test-coreml build/coreml-fixtures
if(SD_COREML AND NOT SD_BUILD_SHARED_LIBS)
    add_executable(test-coreml coreml/test_coreml.cpp)
    target_include_directories(test-coreml PRIVATE "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/src/core")
    target_link_libraries(test-coreml PRIVATE stable-diffusion)
    set_target_properties(test-coreml PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()

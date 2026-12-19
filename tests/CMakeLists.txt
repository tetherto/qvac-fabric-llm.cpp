find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common + llama-common-test, which also bring llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common llama-common-test)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common + llama-common-test, which also bring llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common llama-common-test)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

# POC vector-index smoke test: no model required, no llama runtime touched.
if (TARGET ggml-vector-index)
    add_executable(test-vector-index test-vector-index.cpp)
    target_compile_features(test-vector-index PRIVATE cxx_std_17)
    # Golden inputs are rebuilt bit for bit: no fused multiply-adds and no
    # fast-math from the toolchain.
    # Same options as ggml-vector-index (ggml/src/ggml-vector-index/CMakeLists.txt).
    set(TEST_VECTOR_INDEX_FP_OPTIONS "")
    if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        set(TEST_VECTOR_INDEX_FP_OPTIONS "/fp:precise")
        if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            list(APPEND TEST_VECTOR_INDEX_FP_OPTIONS "/clang:-ffp-contract=off")
        endif()
    elseif (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set(TEST_VECTOR_INDEX_FP_OPTIONS -fno-fast-math -ffp-contract=off)
    elseif (MSVC)
        set(TEST_VECTOR_INDEX_FP_OPTIONS "/fp:precise")
    endif()
    target_compile_options(test-vector-index PRIVATE ${TEST_VECTOR_INDEX_FP_OPTIONS})
    target_include_directories(test-vector-index PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-vector-index PRIVATE ggml-vector-index)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-vector-index RUNTIME)
    endif()
    llama_test(test-vector-index)

    add_executable(test-vector-index-hooks test-vector-index.cpp)
    target_compile_features(test-vector-index-hooks PRIVATE cxx_std_17)
    target_compile_options(test-vector-index-hooks PRIVATE ${TEST_VECTOR_INDEX_FP_OPTIONS})
    target_include_directories(test-vector-index-hooks PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-vector-index-hooks PRIVATE GGML_VEC_INDEX_TEST_HOOKS)
    target_link_libraries(test-vector-index-hooks PRIVATE ggml-vector-index-test)
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND
        (LLAMA_SANITIZE_THREAD OR GGML_SANITIZE_THREAD))
        target_link_options(test-vector-index-hooks PRIVATE -fno-sanitize-link-c++-runtime)
    endif()
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-vector-index-hooks RUNTIME)
    endif()
    llama_test(test-vector-index-hooks ARGS --internal-hooks)
    if (LLAMA_SANITIZE_THREAD OR GGML_SANITIZE_THREAD)
        set_tests_properties(test-vector-index-hooks PROPERTIES ENVIRONMENT "TSAN_OPTIONS=die_after_fork=0")
    endif()
    # The full suite again, against the hooks build, so checks that need
    # internal access (rotation and golden hashes) run alongside it.
    llama_test(test-vector-index-hooks NAME test-vector-index-hooks-full)

    add_executable(test-vector-index-faults test-vector-index-faults.cpp)
    target_compile_features(test-vector-index-faults PRIVATE cxx_std_17)
    target_link_libraries(test-vector-index-faults PRIVATE ggml-vector-index-test)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-vector-index-faults RUNTIME)
    endif()
    llama_test(test-vector-index-faults)
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling-argmax.cpp  LABEL behavior)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-dflash-draft-vocab.cpp LABEL "main behavior")
    target_include_directories(test-dflash-draft-vocab PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-dflash-loader.cpp LABEL "main behavior")
    target_include_directories(test-dflash-loader PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-dspine.cpp LABEL "main behavior")
    target_include_directories(test-dspine PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-server-checkpoint-pool.cpp LABEL "main behavior")
    target_include_directories(test-server-checkpoint-pool PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-checkpoint-pool PRIVATE server-context)
    llama_build_and_test(test-server-spec-n-auto.cpp)
    target_include_directories(test-server-spec-n-auto PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-spec-n-auto PRIVATE server-context)
    llama_build(test-server-spec-checkpoint.cpp)
    target_include_directories(test-server-spec-checkpoint PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-spec-checkpoint PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_build_and_test(test-kv-cells.cpp)
    target_include_directories(test-kv-cells PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # test-kv-cache is registered above (LABEL behavior); it holds both upstream's and the fork's cases
endif()

llama_build(test-llama-archs.cpp)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # the downstream MTP and Hadamard saver tests reach llama internals that carry no LLAMA_API
    # (llama_model_saver, llama_model::get_tensor, llama_context::get_sched), which llama.dll does not export
    target_compile_definitions(test-llama-archs PRIVATE LLAMA_TEST_INTERNALS)
    llama_test(test-llama-archs NAME test-mtp-shared-cpu ARGS --mtp-shared-cpu)
    llama_test(test-llama-archs NAME test-idx-row-pad ARGS --idx-row-pad)
    if (GGML_CUDA)
        llama_test(test-llama-archs NAME test-mtp-shared ARGS --mtp-shared)
    endif()
endif()
llama_test(test-llama-archs NAME test-glm5-kpool-sequences ARGS --glm5-kpool-sequences)
llama_test(test-llama-archs NAME test-glm5-invalid-metadata ARGS --glm5-invalid-metadata)
llama_test(test-llama-archs NAME test-qsa-one-seq-rows ARGS --qsa-one-seq-rows)
llama_test(test-llama-archs NAME test-qsa-lists-plan ARGS --qsa-lists-plan)
llama_test(test-llama-archs NAME test-qsa-dense-eval-cb ARGS --qsa-dense-eval-cb)
llama_test(test-llama-archs NAME test-rs-seq-cap ARGS --rs-seq-cap --seed 1)
llama_test(test-llama-archs NAME test-qwen4-packed ARGS --qwen4-packed --seed 1)
llama_test(test-llama-archs NAME test-qsa-output-rows ARGS --qsa-output-rows --seed 1)
set_tests_properties(test-qsa-output-rows PROPERTIES ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1")
llama_test(test-llama-archs NAME test-hadamard-contracts ARGS --hadamard-contracts)
llama_test(test-llama-archs NAME test-layer-inp-pos-min ARGS --layer-inp-pos-min)
llama_test(test-llama-archs NAME test-layer-inp-mix ARGS --layer-inp-mix)
llama_test(test-llama-archs NAME test-layer-inp-read-event ARGS --layer-inp-read-event)
llama_test(test-llama-archs NAME test-shexp-gate-up-repack ARGS --shexp-gate-up-repack)
llama_test(test-llama-archs NAME test-tree-verify-support ARGS --tree-verify-support)
llama_test(test-llama-archs NAME test-fit-borrowing-draft ARGS --fit-borrowing-draft)
llama_test(test-llama-archs NAME test-fit-draft-repacked-weights ARGS --fit-draft-repacked-weights)
llama_test(test-llama-archs NAME test-fit-mapped-ranges ARGS --fit-mapped-ranges)
llama_test(test-llama-archs NAME test-cohere-cross-attention-reuse ARGS --cohere-cross-attention-reuse)
llama_test(test-llama-archs NAME test-moe-no-output-ubatches ARGS --moe-no-output-ubatches)
if (LLAMA_BUILD_TOOLS AND GGML_CPU AND NOT CMAKE_CROSSCOMPILING)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if (Python3_Interpreter_FOUND)
        add_test(NAME test-llama-bench-output COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_llama_bench_output.py
            $<TARGET_FILE:llama-bench> $<TARGET_FILE:test-llama-archs>)
    endif()
endif()
llama_test(test-llama-archs NAME test-conv-slot-order ARGS --conv-slot-order)
llama_test(test-llama-archs NAME test-qwen4-rs-inplace ARGS --qwen4-rs-inplace)
set_tests_properties(test-moe-no-output-ubatches PROPERTIES ENVIRONMENT GGML_SCHED_DEBUG_REALLOC=1)
if (NOT GGML_WEBGPU)
    llama_test(test-llama-archs NAME test-qsa-unified-multiseq ARGS --qsa-unified-multiseq --seed 1)
endif()
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")
# a fixed seed, so tests with numeric bounds see the same model weights on every run
set(TEST_MODELS_SEED 1234)

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -s ${TEST_MODELS_SEED} -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Hybrid (recurrent) model for the server speculative checkpoint test
if (TARGET test-server-spec-checkpoint)
    set(HYBRID_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-server-models/hybrid")
    file(MAKE_DIRECTORY "${HYBRID_TARGET_DIR}")
    llama_test(test-llama-archs NAME test-generate-hybrid-target ARGS -a qwen4exp -s 999 -o "${HYBRID_TARGET_DIR}")
    set_tests_properties(test-generate-hybrid-target PROPERTIES FIXTURES_SETUP hybrid-model)
    llama_test(test-server-spec-checkpoint LABEL behavior ARGS
        "${HYBRID_TARGET_DIR}/qwen4exp-dense.gguf" "${SPEC_TARGET_DIR}/llama-dense.gguf")
    set_tests_properties(test-server-spec-checkpoint PROPERTIES FIXTURES_REQUIRED "hybrid-model;speculative-model")
    llama_test(test-server-spec-n-auto NAME test-server-spec-n-auto-mixed LABEL "main behavior"
        ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf")
    set_tests_properties(test-server-spec-n-auto-mixed PROPERTIES FIXTURES_REQUIRED speculative-model)
endif()

if (TARGET test-server-component)
    set(COPY_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/copy-target")
    file(MAKE_DIRECTORY "${COPY_TARGET_DIR}")
    llama_test(test-llama-archs NAME test-generate-copy-target
        ARGS -a qwen4exp -s 999 -o "${COPY_TARGET_DIR}")
    set_tests_properties(test-generate-copy-target PROPERTIES
        FIXTURES_SETUP copy-model ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1")
    llama_test(test-server-component NAME test-server-ngram-copy-replay LABEL behavior
        ARGS --prompt-copy replay "${COPY_TARGET_DIR}/qwen4exp-dense.gguf")
    set_tests_properties(test-server-ngram-copy-replay PROPERTIES
        FIXTURES_REQUIRED copy-model ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1;LLAMA_TRACE=1")
    foreach(case auto-miss n-auto-copy terminal context-limit context-shift probs slots only-copy-slots stateful sampling attached default)
        llama_test(test-server-component NAME test-server-ngram-copy-${case} LABEL behavior
            ARGS --prompt-copy ${case} "${SPEC_TARGET_DIR}/llama-dense.gguf")
        set_tests_properties(test-server-ngram-copy-${case} PROPERTIES
            FIXTURES_REQUIRED speculative-model ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1")
    endforeach()
endif()

# The dummy-model decode tests below get no benefit from many threads, and a
# high thread count makes them collapse on shared CI runners: every graph node
# is a threadpool barrier that needs all n_threads scheduled, so under external
# CPU contention the wall time degrades superlinearly (measured: the save/load
# sweep at 32 threads goes from 41 s idle to ~50 s per model with one competing
# 32-thread load — >90 min for the sweep). --models ignores -t and
# LLAMA_ARG_THREADS: it runs min(hw/2, 4) models at once with (hw/2)/workers
# threads each, so a 48-thread runner gets 4 x 6. TEST_ARG_HARDWARE_CONCURRENCY=8
# pins that to 4 x 1.

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
# TIMEOUT is belt and braces for badly contended runners; the property also
# overrides the CTest default and the ctest --timeout values passed by the
# workflow jobs.
# with the rollback snapshots: the deferred gdn commit (on by default for qwen4exp) has its own run below
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "LLAMA_GDN_DEFERRED=0;GGML_SCHED_DEBUG_REALLOC=1;TEST_ARG_HARDWARE_CONCURRENCY=8"
    TIMEOUT 3600
)

# the recurrent-state cases with the deferred gated delta net commit (qwen35, qwen35moe, qwen4exp)
# its own working directory: the per-model logs would collide with test-llama-context under ctest -j
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-llama-context-gdn-deferred")
llama_test(
    test-llama-context
    NAME test-llama-context-gdn-deferred
    LABEL "main behavior backend"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-llama-context-gdn-deferred"
    ARGS --models "${MODEL_DIR}" --test "rollback|rollback_bound|replay|shared|swap|swap-rollback|deferred-mode|tree"
)
set_tests_properties(test-llama-context-gdn-deferred PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "LLAMA_GDN_DEFERRED=1;GGML_SCHED_DEBUG_REALLOC=1;TEST_ARG_HARDWARE_CONCURRENCY=8"
    TIMEOUT 3600
)

llama_build(test-fit-measured.cpp)
llama_test(
    test-fit-measured
    LABEL main
    ARGS "${MODEL_DIR}/llama-dense.gguf"
)
set_tests_properties(test-fit-measured PROPERTIES FIXTURES_REQUIRED generate-models)
# on qwen3, enabling layer inputs grows the compute buffers
llama_test(
    test-fit-measured
    NAME test-fit-measured-qwen3
    LABEL main
    ARGS "${MODEL_DIR}/qwen3-dense.gguf"
)
set_tests_properties(test-fit-measured-qwen3 PROPERTIES FIXTURES_REQUIRED generate-models)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-conversion-vocab
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_vocab.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build(test-multi-instance-repro.cpp)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-ngram-copy.cpp LABEL behavior)
set_tests_properties(test-ngram-copy PROPERTIES ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1")
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
llama_build_and_test(test-model-load-meta-only.cpp  LABEL behavior)
llama_build_and_test(test-speculative-draft-mismatch.cpp LABEL behavior)
llama_build_and_test(test-speculative-rs-budget.cpp LABEL behavior)
llama_build_and_test(test-ngram-simple.cpp LABEL behavior)
llama_build_and_test(test-spec-draft-rate.cpp LABEL behavior)
llama_build_and_test(test-radv-gfx1151.cpp LABEL behavior)
set_tests_properties(test-radv-gfx1151 PROPERTIES SKIP_RETURN_CODE 77)

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test-mmap-direct-io test-mmap-direct-io.cpp ../src/llama-mmap.cpp ../src/llama-impl.cpp)
    target_include_directories(test-mmap-direct-io PRIVATE ../src ../include)
    target_link_libraries(test-mmap-direct-io PRIVATE ggml)
    target_compile_features(test-mmap-direct-io PRIVATE cxx_std_17)
    target_link_options(test-mmap-direct-io PRIVATE -Wl,--wrap=pread -Wl,--wrap=read -Wl,--wrap=posix_memalign)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-mmap-direct-io RUNTIME)
    endif()
    llama_test(test-mmap-direct-io)

    llama_build_and_test(test-model-load-direct-io.cpp)
    target_include_directories(test-model-load-direct-io PRIVATE ../src ../ggml/src)
    set_tests_properties(test-mmap-direct-io test-model-load-direct-io PROPERTIES SKIP_RETURN_CODE 77)
endif()
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

if (GGML_WEBGPU AND NOT EMSCRIPTEN)
    llama_build_and_test(test-webgpu-trig-range.cpp)
    set_tests_properties(test-webgpu-trig-range PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-webgpu-mul-mat-prec-f32.cpp)
    set_tests_properties(test-webgpu-mul-mat-prec-f32 PROPERTIES SKIP_RETURN_CODE 77)
    # Every WebGPU device that registers must compute; with the Vulkan drivers
    # hidden Dawn offers only its Null adapter, which the backend must refuse,
    # leaving the CPU as the best backend. ggml_backend_load_all() loads the
    # WebGPU backend only when GGML_WEBGPU_AUTOLOAD=1, so both runs opt in.
    llama_build_and_test(test-webgpu-null-adapter.cpp)
    set_tests_properties(test-webgpu-null-adapter PROPERTIES ENVIRONMENT "GGML_WEBGPU_AUTOLOAD=1")
    if (GGML_BACKEND_DL)
        add_dependencies(test-webgpu-null-adapter ggml-webgpu)
    endif()
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        llama_test(test-webgpu-null-adapter NAME test-webgpu-null-adapter-no-driver ARGS --expect-no-device)
        set_tests_properties(test-webgpu-null-adapter-no-driver PROPERTIES ENVIRONMENT
            "GGML_WEBGPU_AUTOLOAD=1;VK_ICD_FILENAMES=/nonexistent/no-vulkan-driver.json;VK_DRIVER_FILES=/nonexistent/no-vulkan-driver.json")
    endif()
    llama_build(test-webgpu-registry.cpp)
    if (GGML_BACKEND_DL)
        target_compile_definitions(test-webgpu-registry PRIVATE TEST_WEBGPU_DL)
        add_dependencies(test-webgpu-registry ggml-webgpu)
        llama_test(test-webgpu-registry
            ARGS "$<TARGET_FILE_DIR:ggml-webgpu>" "$<TARGET_FILE:ggml-webgpu>")
        set_tests_properties(test-webgpu-registry PROPERTIES ENVIRONMENT "GGML_WEBGPU_AUTOLOAD=1")
        llama_test(test-webgpu-registry NAME test-webgpu-registry-no-autoload
            ARGS "$<TARGET_FILE_DIR:ggml-webgpu>" "$<TARGET_FILE:ggml-webgpu>" --no-autoload)
        set_tests_properties(test-webgpu-registry-no-autoload PROPERTIES ENVIRONMENT "GGML_WEBGPU_AUTOLOAD=0")
    else()
        target_link_libraries(test-webgpu-registry PRIVATE ggml-webgpu)
        llama_test(test-webgpu-registry)
    endif()
    set_tests_properties(test-webgpu-registry PROPERTIES SKIP_RETURN_CODE 77)
endif()
llama_build_and_test(test-unified-memory-props.cpp)
if (GGML_METAL)
    # only a Metal build can enumerate a Metal device
    target_compile_definitions(test-unified-memory-props PRIVATE LLAMA_TEST_EXPECT_METAL)
endif()
llama_build_and_test(test-fit-params.cpp)
llama_build_and_test(test-fit-logger.cpp)
if (GGML_RPC)
    llama_build_and_test(test-rpc.cpp LINK ggml)
    set_tests_properties(test-rpc PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

    add_executable(test-rpc-transport test-rpc-transport.cpp ${PROJECT_SOURCE_DIR}/ggml/src/ggml-rpc/transport.cpp ${PROJECT_SOURCE_DIR}/ggml/src/ggml-rpc/log.cpp)
    target_link_libraries(test-rpc-transport PRIVATE ggml-base)
    target_include_directories(test-rpc-transport PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-rpc)
    target_compile_features(test-rpc-transport PRIVATE cxx_std_17)
    if (WIN32)
        target_link_libraries(test-rpc-transport PRIVATE bcrypt ws2_32)
    endif()
    if (GGML_RPC_RDMA AND NOT APPLE AND NOT WIN32)
        # build transport.cpp the way ggml-rpc does: RDMA on, libibverbs loaded at runtime
        target_sources(test-rpc-transport PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-rpc/ibv-drv.cpp)
        target_compile_definitions(test-rpc-transport PRIVATE GGML_RPC_RDMA GGML_RPC_RDMA_DLOPEN)
        target_link_libraries(test-rpc-transport PRIVATE ${CMAKE_DL_LIBS})
    endif()
    llama_test(test-rpc-transport)

    add_executable(test-rpc-server-port test-rpc-server-port.cpp)
    target_link_libraries(test-rpc-server-port PRIVATE ggml)
    target_compile_features(test-rpc-server-port PRIVATE cxx_std_17)
    if (WIN32)
        target_link_libraries(test-rpc-server-port PRIVATE ws2_32)
    endif()
    llama_test(test-rpc-server-port)
    set_tests_properties(test-rpc-server-port PROPERTIES SKIP_RETURN_CODE 77)

    if (NOT GGML_BACKEND_DL AND GGML_CPU AND NOT LLAMA_USE_SYSTEM_GGML)
        # calls the CPU and RPC backends directly and needs the non-public ggml-backend-impl.h
        add_executable(test-rpc-extras test-rpc-extras.cpp)
        target_link_libraries(test-rpc-extras PRIVATE ggml)
        target_include_directories(test-rpc-extras PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
        target_compile_features(test-rpc-extras PRIVATE cxx_std_17)
        llama_test(test-rpc-extras)
    endif()

    add_executable(test-rpc-allreduce test-rpc-allreduce.cpp)
    target_link_libraries(test-rpc-allreduce PRIVATE ggml)
    target_compile_features(test-rpc-allreduce PRIVATE cxx_std_17)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if (Python3_Interpreter_FOUND AND LLAMA_BUILD_TOOLS AND GGML_CPU AND NOT EMSCRIPTEN)
        function(rpc_allreduce_test name)
            add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test_rpc_allreduce.py
                --server $<TARGET_FILE:ggml-rpc-server> ${ARGN})
            set_tests_properties(${name} PROPERTIES TIMEOUT 150 LABELS "rpc")
        endfunction()
        foreach(ranks 2 4 8)
            foreach(wire f32 bf16)
                rpc_allreduce_test(test-rpc-allreduce-${ranks}-${wire}
                    --client $<TARGET_FILE:test-rpc-allreduce> --ranks ${ranks} --wire ${wire})
            endforeach()
        endforeach()
        rpc_allreduce_test(test-rpc-allreduce-port-base
            --client $<TARGET_FILE:test-rpc-allreduce> --ranks 4 --port-base)
        rpc_allreduce_test(test-rpc-allreduce-init-failure
            --client $<TARGET_FILE:test-rpc-allreduce> --ranks 4 --init-failure)
        rpc_allreduce_test(test-rpc-allreduce-disabled
            --client $<TARGET_FILE:test-rpc-allreduce> --ranks 4 --disabled)
        rpc_allreduce_test(test-rpc-local
            --client $<TARGET_FILE:test-rpc> --ranks 2 --wire bf16 --legacy)
    endif()
endif()

# TODO: make this test (and others) not link `libllama` as it is not needed [TAG_TESTS_LLAMA_LINK]
add_executable(test-hexagon-dma-reader test-hexagon-dma-reader.cpp)
llama_test(test-hexagon-dma-reader)

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)
if (GGML_VULKAN)
    llama_build(test-vulkan-q8-wmma.cpp LINK ggml)
    if (GGML_BACKEND_DL)
        add_dependencies(test-vulkan-q8-wmma ggml-vulkan)
    endif()
    # the Vulkan sources and the switch table in docs/build.md must name the same GGML_VK_* variables; the red case reads a source
    # with a name the table lacks
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/vk-env-table-red/unlisted.cpp "const char * e = getenv(\"GGML_VK_UNLISTED_SWITCH\");\n")
    llama_test_cmd(${CMAKE_COMMAND} NAME test-vk-env-table
        ARGS -DSRC_DIR=${PROJECT_SOURCE_DIR}/ggml/src/ggml-vulkan -DDOC=${PROJECT_SOURCE_DIR}/docs/build.md
             -P ${CMAKE_CURRENT_SOURCE_DIR}/test-vk-env-table.cmake)
    llama_test_cmd(${CMAKE_COMMAND} NAME test-vk-env-table-red
        ARGS -DSRC_DIR=${CMAKE_CURRENT_BINARY_DIR}/vk-env-table-red -DDOC=${PROJECT_SOURCE_DIR}/docs/build.md
             -P ${CMAKE_CURRENT_SOURCE_DIR}/test-vk-env-table.cmake)
    set_tests_properties(test-vk-env-table-red PROPERTIES PASS_REGULAR_EXPRESSION "GGML_VK_UNLISTED_SWITCH")
    llama_test(test-backend-ops NAME test-vk-glue-fusions LABEL main
        ARGS -b Vulkan0 -o ATTN_GATE_PACK,PLE_TAP)
    set_tests_properties(test-vk-glue-fusions PROPERTIES SKIP_REGULAR_EXPRESSION "no device named 'Vulkan0'")
    # the loop controller cases with every BF16 weight copy failing to allocate: the F32 weights must still serve.
    # No -b: test-backend-ops fails on a missing device, and a runner without a Vulkan device only skips the CPU
    llama_test(test-backend-ops NAME test-vk-bf16-copy-fail ARGS -o LOOP_CTRL)
    set_tests_properties(test-vk-bf16-copy-fail PROPERTIES ENVIRONMENT "GGML_VK_FORCE_BF16_COPY_FAIL=1")
    # BF16 weights with B past the f16 range and the f16 B route switched off: B stays F32, the result stays finite
    llama_test(test-backend-ops NAME test-vk-bf16-b-f32 LABEL main ARGS -o MUL_MAT -p "b=beyond")
    set_tests_properties(test-vk-bf16-b-f32 PROPERTIES ENVIRONMENT "GGML_VK_BF16_B_F16=0")
    # the register-prefetch MUL_MAT_ID cases and the Q4_K wide tile with the routed route off, which on RADV GFX11 takes their
    # widths from one row per expert; elsewhere this repeats the main cases
    llama_test(test-backend-ops NAME test-vk-mmid-routed-off LABEL vulkan-strix ARGS -o MUL_MAT_ID,MUL_MAT_ID_FUSION
        -p "prefetch=taken|q4_k_wide=1")
    set_tests_properties(test-vk-mmid-routed-off PROPERTIES ENVIRONMENT "GGML_VK_MMID_ROUTED=0")
    # the opt-in wide WMMA mat-vec routes on: they engage on RADV RDNA3 only, elsewhere the cases repeat the default routes
    llama_test(test-backend-ops NAME test-vk-relaxed-numerics LABEL main
        ARGS -b Vulkan0 -o MUL_MAT_WMMA_WIDE,MUL_MAT_WMMA_WIDE_F16,MUL_MAT_WMMA_WIDE_F16_PARITY)
    set_tests_properties(test-vk-relaxed-numerics PROPERTIES ENVIRONMENT "GGML_VK_RELAXED_NUMERICS=1"
        SKIP_REGULAR_EXPRESSION "no device named 'Vulkan0'")
    # the int8 wide route is a quantized-B mat-vec: with MMVQ disabled its cases skip instead of failing as not run, the f16 route's still run
    llama_test(test-backend-ops NAME test-vk-relaxed-numerics-no-mmvq LABEL vulkan-strix
        ARGS -b Vulkan0 -o MUL_MAT_WMMA_WIDE,MUL_MAT_WMMA_WIDE_F16)
    set_tests_properties(test-vk-relaxed-numerics-no-mmvq PROPERTIES ENVIRONMENT "GGML_VK_RELAXED_NUMERICS=1;GGML_VK_DISABLE_MMVQ=1"
        SKIP_REGULAR_EXPRESSION "no device named 'Vulkan0'")
    # producer waves on the 40-CU Radeon 8060S its canary counts are written for; other devices skip. The route
    # bounds run in main, the 120-shape sweep (about 11 minutes) under its own label.
    set(vk_cases_skip_marker VK_CASES_SKIPPED)
    foreach(sweep IN ITEMS bounds full)
        set(name test-vulkan-q8-wmma)
        set(label main)
        if (sweep STREQUAL "full")
            set(name test-vulkan-q8-wmma-sweep)
            set(label vulkan-strix)
        endif()
        llama_test_cmd(${CMAKE_COMMAND} NAME ${name} LABEL ${label}
            ARGS -DTEST_EXE=$<TARGET_FILE:test-vulkan-q8-wmma> -DSKIP_MARKER=${vk_cases_skip_marker} -DSWEEP=${sweep}
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/test-vulkan-q8-wmma.cmake)
        set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION ${vk_cases_skip_marker})
    endforeach()
    # the default-on RADV GFX11 routes with every switch at its default: BF16 as an F16 GEMM, the Q6_K small-K expert mat-vec, the GLU
    # into the mat-vec, the routed MUL_MAT_ID pair and the MoE combine; other devices skip
    llama_test_cmd(${CMAKE_COMMAND} NAME test-vk-gfx11-routes LABEL vulkan-strix
        ARGS -DTEST_EXE=$<TARGET_FILE:test-backend-ops> -DDEVICE_EXE=$<TARGET_FILE:test-vulkan-q8-wmma>
             -DSKIP_MARKER=${vk_cases_skip_marker} -P ${CMAKE_CURRENT_SOURCE_DIR}/test-vk-gfx11-routes.cmake)
    set_tests_properties(test-vk-gfx11-routes PROPERTIES SKIP_REGULAR_EXPRESSION ${vk_cases_skip_marker} RUN_SERIAL TRUE)
    # graph_optimize keeps fusable nodes together (SIGMOID and its MUL, the HC_PRE gate GEMM); a runner without Vulkan0 skips
    llama_build_and_test(test-vulkan-graph-optimize.cpp LINK ggml)
    target_include_directories(test-vulkan-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    set_tests_properties(test-vulkan-graph-optimize PROPERTIES SKIP_RETURN_CODE 77)

    llama_build_and_test(test-vulkan-moe-gate-add.cpp LINK ggml)
    if (GGML_BACKEND_DL)
        add_dependencies(test-vulkan-moe-gate-add ggml-vulkan)
    endif()
    llama_test(test-vulkan-moe-gate-add NAME test-vulkan-moe-gate-add-off)
    set_tests_properties(test-vulkan-moe-gate-add-off PROPERTIES ENVIRONMENT "GGML_VK_FUSE_MOE_GATE_ADD=0")
    set_tests_properties(test-vulkan-moe-gate-add test-vulkan-moe-gate-add-off PROPERTIES SKIP_RETURN_CODE 77)

    # the perf logger over a graph that runs right after a same-device async copy from another backend (a drafter's inputs)
    llama_build_and_test(test-vk-perf-logger-copy.cpp LINK ggml)
    if (GGML_BACKEND_DL)
        add_dependencies(test-vk-perf-logger-copy ggml-vulkan)
    endif()
    set_tests_properties(test-vk-perf-logger-copy PROPERTIES SKIP_RETURN_CODE 77
        ENVIRONMENT "GGML_VK_PERF_LOGGER=1;GGML_VK_ALLOW_CPU_DEVICES=1")
endif()

# graph_optimize's pattern cover, checked on a test device; the entry point exists only in GGML_VULKAN_TEST_HOOKS builds
if (GGML_VULKAN AND GGML_VULKAN_TEST_HOOKS)
    foreach(backend IN ITEMS CPU Vulkan0)
        llama_test_cmd(${CMAKE_COMMAND} NAME test-vk-hc-defer-arms-${backend} LABEL vulkan-strix
            ARGS -DTEST_EXE=$<TARGET_FILE:test-backend-ops> -DBACKEND=${backend}
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/test-hc-defer-arms.cmake)
        set_tests_properties(test-vk-hc-defer-arms-${backend} PROPERTIES RUN_SERIAL TRUE)
    endforeach()
    set_tests_properties(test-vk-hc-defer-arms-Vulkan0 PROPERTIES SKIP_REGULAR_EXPRESSION "no device named 'Vulkan0'")
    llama_build_and_test(test-vk-pipeline-creation.cpp LINK ggml LABEL vulkan)
    if (GGML_BACKEND_DL)
        add_dependencies(test-vk-pipeline-creation ggml-vulkan)
    endif()
    set_tests_properties(test-vk-pipeline-creation PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "GGML_VK_ALLOW_CPU_DEVICES=1")
    if (TARGET ggml-cpu) # the scheduler requires a CPU backend last
        llama_build_and_test(test-vk-submit-sizing.cpp LINK ggml LABEL vulkan)
        if (GGML_BACKEND_DL)
            add_dependencies(test-vk-submit-sizing ggml-vulkan ggml-cpu)
        endif()
        set_tests_properties(test-vk-submit-sizing PROPERTIES SKIP_RETURN_CODE 77
            ENVIRONMENT "GGML_VK_ALLOW_CPU_DEVICES=1;GGML_VK_FIRST_NODES_PER_SUBMIT=16;GGML_VK_MAX_NODES_PER_SUBMIT=100")
    endif()

    # Two processes exercise the wide switch, not a toggle after Vulkan initialized. Keep the
    # large 35B CPU references opt-in; these small heads cover the snapshot boundary and vector gate.
    foreach(on IN ITEMS 0 1)
        llama_test(test-backend-ops NAME test-vk-gdn-wide-${on} LABEL main
            ARGS -b Vulkan0 -o GATED_DELTA_NET_WIDE -p "n_tokens=4097,")
        set_tests_properties(test-vk-gdn-wide-${on} PROPERTIES
            SKIP_REGULAR_EXPRESSION "no device named 'Vulkan0'"
            ENVIRONMENT "GGML_VK_GDN_WIDE=${on};GGML_VK_FUSE_GDN_CACHE=1")
    endforeach()

    function(llama_link_vk_test_device target)
        target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
        if (GGML_BACKEND_DL)
            # Load the test entry point without registering the backend (registration initializes Vulkan).
            target_sources(${target} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-backend-dl.cpp)
            target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
            add_dependencies(${target} ggml-vulkan)
        else()
            target_link_libraries(${target} PRIVATE ggml-vulkan)
        endif()
    endfunction()

    llama_build(test-vk-small-k-select.cpp LINK ggml-base)
    llama_link_vk_test_device(test-vk-small-k-select)
    llama_test(test-vk-small-k-select ARGS $<TARGET_FILE:ggml-vulkan>)

    llama_build(test-vk-cover-check.cpp LINK ggml-base)
    llama_link_vk_test_device(test-vk-cover-check)
    llama_test(test-vk-cover-check ARGS $<TARGET_FILE:ggml-vulkan>)
    set_property(TEST test-vk-cover-check PROPERTY ENVIRONMENT
        GGML_VK_FUSE_SITU=1 GGML_VK_FUSE_SHORT_CONV=1 GGML_VK_FUSE_CONTROL_MIX=1 GGML_VK_FUSE_DEPTH_MIX=1
        GGML_VK_FUSE_L2_CLIP=1 GGML_VK_FUSE_LOOP_CTRL=1)

    # The model needs only the CPU. Linked registries enumerate built-in devices at startup;
    # don't run in that configuration with an accelerator we cannot disable.
    set(vk_order_other_backends ${GGML_AVAILABLE_BACKENDS})
    list(REMOVE_ITEM vk_order_other_backends ggml-cpu ggml-blas ggml-vulkan ggml-cuda)
    if (TARGET ggml-cpu AND (GGML_BACKEND_DL OR NOT vk_order_other_backends) AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
        foreach(target test-llama-archs test-dflash-loader)
            target_sources(${target} PRIVATE test-vk-qwen4-order.cpp)
            target_compile_definitions(${target} PRIVATE LLAMA_TEST_VK_QWEN4_ORDER)
            llama_link_vk_test_device(${target})
            if (GGML_BACKEND_DL)
                target_compile_definitions(${target} PRIVATE LLAMA_TEST_CPU_MODULE="$<TARGET_FILE:ggml-cpu>")
                add_dependencies(${target} ggml-cpu)
            endif()
        endforeach()
        llama_test(test-llama-archs NAME test-vk-qwen4-order ARGS --vk-qwen4-order $<TARGET_FILE:ggml-vulkan>)
        llama_test(test-llama-archs NAME test-vk-qwen4-indexer ARGS --vk-qwen4-indexer $<TARGET_FILE:ggml-vulkan>)
        llama_test(test-llama-archs NAME test-vk-qwen4-hc-gemm ARGS --vk-qwen4-hc-gemm $<TARGET_FILE:ggml-vulkan>)
        llama_test(test-llama-archs NAME test-vk-qwen4-order-identity ARGS --vk-qwen4-order-identity $<TARGET_FILE:ggml-vulkan>)
        llama_test(test-llama-archs NAME test-vk-qwen4-output-deps ARGS --vk-qwen4-output-deps $<TARGET_FILE:ggml-vulkan>)
        llama_test(test-llama-archs NAME test-vk-qwen4-width-order ARGS --vk-qwen4-width-order $<TARGET_FILE:ggml-vulkan>)
        llama_test(test-dflash-loader NAME test-vk-dflash2-order-identity ARGS --vk-dflash2-order-identity $<TARGET_FILE:ggml-vulkan>)
        # Both DFlash2 cases use the loader fixture's temporary GGUF in the working directory.
        set_property(TEST test-dflash-loader test-vk-dflash2-order-identity PROPERTY RESOURCE_LOCK dflash_loader_gguf)
        set_property(TEST test-vk-qwen4-order test-vk-qwen4-indexer test-vk-qwen4-hc-gemm
            test-vk-qwen4-order-identity test-vk-qwen4-output-deps test-vk-qwen4-width-order test-vk-dflash2-order-identity
            PROPERTY ENVIRONMENT GGML_DISABLE_VULKAN=1 GGML_DISABLE_CUDA=1)
    endif()
endif()

llama_build_and_test(test-backend-tensor.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-backend-memory.cpp LINK ggml)
target_include_directories(test-backend-memory PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_test(test-backend-memory NAME test-empty-tensor-buffer-growth ARGS --empty-tensor-buffer-growth)
llama_test(test-backend-memory NAME test-sched-copy-prefix-cpu ARGS --copy-prefix-cpu)
llama_test(test-backend-memory NAME test-sched-copy-prefix-device ARGS --copy-prefix-device)
set_tests_properties(test-sched-copy-prefix-device PROPERTIES SKIP_RETURN_CODE 77)
# a synthetic buffer type with a guard; needs the non-public ggml-backend-impl.h
llama_build_and_test(test-backend-buffer-size.cpp LINK ggml)
target_include_directories(test-backend-buffer-size PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)

llama_build_and_test(test-vulkan-buffer-capacity.cpp LINK ggml)
target_include_directories(test-vulkan-buffer-capacity PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-vulkan-tensor-alignment.cpp LINK ggml)
set_tests_properties(test-vulkan-tensor-alignment PROPERTIES SKIP_RETURN_CODE 77)
llama_build_and_test(test-vulkan-irq-keeper.cpp LINK ggml)
target_include_directories(test-vulkan-irq-keeper PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
set_tests_properties(test-vulkan-irq-keeper PROPERTIES TIMEOUT 120)
llama_build_and_test(test-vulkan-host-memory.cpp LINK ggml)
target_include_directories(test-vulkan-host-memory PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)


llama_build_and_test(test-convrot.cpp LINK ggml)

llama_build(test-im2col-3d.cpp LINK ggml)
if (GGML_CPU)
    llama_test(test-im2col-3d NAME test-im2col-3d-cpu LABEL "main behavior backend" ARGS CPU)
    llama_build_and_test(test-out-prod-cpu.cpp LABEL "main behavior backend" LINK ggml)
endif()
if (GGML_CUDA)
    llama_test(test-im2col-3d NAME test-im2col-3d-cuda LABEL "main behavior backend" ARGS CUDA)
    set_tests_properties(test-im2col-3d-cuda PROPERTIES SKIP_RETURN_CODE 77)
endif()

llama_build(test-hip-scale-residual.cpp LINK ggml)
llama_test(test-hip-scale-residual NAME test-hip-scale-residual-guards ARGS guards)
if (GGML_CPU)
    llama_test(test-hip-scale-residual NAME test-hip-scale-residual-cpu ARGS CPU)
endif()

llama_build(test-hip-fattn-f32.cpp LINK ggml)
llama_test(test-hip-fattn-f32 NAME test-hip-fattn-f32-dispatch ARGS dispatch)
if (GGML_CPU)
    llama_test(test-hip-fattn-f32 NAME test-hip-fattn-f32-cpu ARGS CPU)
endif()


if (GGML_OPENCL)
    find_package(Threads REQUIRED)
    llama_build_and_test(test-opencl-concurrent-upload.cpp LINK ggml Threads::Threads)
endif()

# Vulkan TBQ/PQ copy-to-quant subgroup-size sweep. Spawns itself with different
# GGML_VK_TBQ_COPY_SG_SIZE values to exercise the shader's cross-subgroup stitch
# path on hardware that only exposes one native subgroup size. Auto-skips when no
# GPU backend is available.
llama_build_and_test(test-copy-tbq-subgroups.cpp)

llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-model-load-disk.cpp   LABEL "model behavior")
llama_build_and_test(test-model-load-memory.cpp LABEL "model behavior")
target_include_directories(test-model-load-memory PRIVATE ${PROJECT_SOURCE_DIR}/common_test)
llama_build_and_test(test-model-load-memory-split.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")
# QVAC-21914: ggml-opencl flash-attention q-chunking parity vs the CPU
# backend. Unconditional and self-skipping at runtime when no OpenCL device is
# present (like test-copy-tbq-subgroups above), so it exercises chunking
# wherever OpenCL exists (Adreno devices, desktop OpenCL, PoCL). Does not link
# mtmd, so it is intentionally outside the LLAMA_MTMD block below.
llama_build_and_test(test-opencl-fa-chunking.cpp)

# QVAC-26299: PNG zlib decode in vendor/stb/stb_image.h stays bounded by the
# IHDR size (decompression bomb) and still decodes valid and Adam7 PNGs. Pure
# CPU, compiles its own stb copy with tracking allocators, so it does not need
# mtmd and sits outside the LLAMA_MTMD block below.
llama_build_and_test(test-stb-png-decode-bound.cpp)
target_include_directories(test-stb-png-decode-bound PRIVATE ${PROJECT_SOURCE_DIR}/vendor)

# Readback of views of OpenCL Q1_0 / PQ2_0 weights, which the backend stores converted. Self-skipping like the above.
llama_build_and_test(test-opencl-quant-views.cpp)

# QVAC-23763: the CUDA arch-availability registration guard. Self-skips with 77
# when no CUDA registry is present, which covers non-CUDA builds and DL builds
# whose module scores 0. A static CUDA build without a GPU runs the
# empty-registry check, and CUDA-equipped runners exercise the kept-device path. The virtual-device case catches a
# gross group split, not the one-device case.
llama_build_and_test(test-cuda-arch-registration.cpp)
set_tests_properties(test-cuda-arch-registration PROPERTIES SKIP_RETURN_CODE 77)
llama_test(test-cuda-arch-registration NAME test-cuda-arch-registration-virtual)
set_tests_properties(test-cuda-arch-registration-virtual PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "GGML_CUDA_DEVICES=4")
# Forces physical device 0 to be skipped: all of a one-GPU host, the mixed
# skipped-then-kept case on a two-GPU host.
llama_test(test-cuda-arch-registration NAME test-cuda-arch-registration-skip)
set_tests_properties(test-cuda-arch-registration-skip PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "GGML_CUDA_TEST_SKIP_DEVICES=0")

# QVAC-23763: backend loader checks that need no GPU. Two stub modules stand in
# for CUDA modules: zero-score rejection, attempted-path dedupe and the
# GGML_DISABLE_CUDA guard. Without GGML_BACKEND_DL the loader is compiled out.
if (GGML_BACKEND_DL AND NOT EMSCRIPTEN)
    foreach (stub IN ITEMS zero ok)
        string(TOUPPER ${stub} stub_upper)
        add_library(test-backend-loader-stub-${stub} MODULE test-backend-loader-stub.cpp)
        target_include_directories(test-backend-loader-stub-${stub} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
        target_link_libraries(test-backend-loader-stub-${stub} PRIVATE ggml-base)
        target_compile_definitions(test-backend-loader-stub-${stub} PRIVATE STUB_NAME="STUB_${stub_upper}")
    endforeach()
    target_compile_definitions(test-backend-loader-stub-zero PRIVATE STUB_SCORE=0)
    target_compile_definitions(test-backend-loader-stub-ok   PRIVATE STUB_SCORE=5)

    llama_build_and_test(test-backend-loader.cpp)
    add_dependencies(test-backend-loader test-backend-loader-stub-zero test-backend-loader-stub-ok)
    target_compile_definitions(test-backend-loader PRIVATE
        STUB_ZERO_PATH="$<TARGET_FILE:test-backend-loader-stub-zero>"
        STUB_OK_PATH="$<TARGET_FILE:test-backend-loader-stub-ok>")
    set_tests_properties(test-backend-loader PROPERTIES SKIP_RETURN_CODE 77)

    # Windows only: a third stub imports a DLL built outside the executable's
    # directory, so it loads only when the loader adds %CUDA_PATH%\bin\x64.
    if (WIN32)
        add_library(test-backend-loader-dep SHARED test-backend-loader-dep.cpp)
        set_target_properties(test-backend-loader-dep PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/loader-dep)
        add_library(test-backend-loader-stub-dep MODULE test-backend-loader-stub.cpp)
        target_include_directories(test-backend-loader-stub-dep PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
        target_link_libraries(test-backend-loader-stub-dep PRIVATE ggml-base test-backend-loader-dep)
        target_compile_definitions(test-backend-loader-stub-dep PRIVATE STUB_NAME="STUB_DEP" STUB_SCORE_FROM_DEP)
        add_dependencies(test-backend-loader test-backend-loader-stub-dep)
        target_compile_definitions(test-backend-loader PRIVATE
            STUB_DEP_PATH="$<TARGET_FILE:test-backend-loader-stub-dep>"
            DEP_DLL_PATH="$<TARGET_FILE:test-backend-loader-dep>")
    endif()
endif()

llama_build_and_test(test-laya.cpp)

# XDNA NPU. Self-skipping when no XDNA device is registered; failing when one is listed but does not open.
if (GGML_XDNA)
    # Load, run and free a model several times in one process (#293).
    llama_build_and_test(test-xdna-reload.cpp       LABEL "model")
    # Graphs the backend rewrites, against the CPU backend. Needs the device,
    # no model.
    llama_build_and_test(test-xdna-graph.cpp)
    # Two llama contexts computing at once (-m model.gguf).
    llama_build_and_test(test-xdna-contexts.cpp     LABEL "model")
    # A sequence's state saved and restored around other tokens, and two
    # sequences in one unified cache (-m model.gguf).
    llama_build_and_test(test-xdna-state.cpp        LABEL "model")
    # Every thread's CPU mask unchanged by the pinned host decode (-m model.gguf).
    llama_build_and_test(test-xdna-affinity.cpp     LABEL "model")
    # An embedding model's layer outputs and pooled embeddings against the CPU (-m model.gguf).
    llama_build_and_test(test-xdna-embedding.cpp    LABEL "model")
    # A model's recurrent layers, prefill and decode, against the CPU backend
    # (-m model.gguf; probes/gdn_widen_model.py makes one of 32 value heads).
    llama_build_and_test(test-xdna-gdn.cpp          LABEL "model")
    # A fused decode watched through an eval callback against the unwatched
    # one (-m model.gguf).
    llama_build_and_test(test-xdna-observe.cpp      LABEL "model")
    # A context made after another was freed, while a third stays alive, against
    # the third's tokens (-m model.gguf [-c n_ctx]).
    llama_build_and_test(test-xdna-kv-reuse.cpp     LABEL "model")
    # The host-only backend tests are built with the backend
    # (ggml/src/ggml-xdna/CMakeLists.txt); they need no model and no device.
    foreach(t test-xdna-repack test-xdna-head-rows test-xdna-match test-xdna-mark test-xdna-seq test-xdna-seg-reach
              test-xdna-pfx-row)
        if (TARGET ${t})
            add_test(NAME ${t} COMMAND ${t} ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
        endif()
    endforeach()
    # The committed design tag header against the kernel sources at the default gated layout: Python, no IRON, no device.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if (Python3_Interpreter_FOUND)
        add_test(NAME test-xdna-design-tag
                 COMMAND ${Python3_EXECUTABLE} -I ${PROJECT_SOURCE_DIR}/ggml/src/ggml-xdna/tests/test-xdna-design-tag.py
                         ${GGML_XDNA_GATED_FMT_DEFAULT})
    else()
        message(STATUS "test-xdna-design-tag: no Python 3 interpreter, test not registered")
    endif()
    # The FFN pair and the fused attention layer on the device against the
    # CPU, self-skipping; no model.
    foreach(t test-xdna-pair test-xdna-att-layer)
        if (TARGET ${t})
            add_test(NAME ${t} COMMAND ${t})
        endif()
    endforeach()
endif()

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

# Test sequence token-count memory API
llama_build_and_test(test-memory-seq-token-count.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-memory-seq-token-count PROPERTIES FIXTURES_REQUIRED test-download-model)

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    target_include_directories(test-quantize-fns PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope-flux.cpp LABEL "main behavior backend" LINK ggml)
    find_package(Threads REQUIRED)
    llama_build_and_test(test-cpu-affinity.cpp LINK ggml Threads::Threads)
    set_tests_properties(test-cpu-affinity PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-tbq-init.cpp LINK ggml Threads::Threads)
    target_include_directories(test-tbq-init PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_test(test-tbq-init NAME test-tbq-init-correction)
    set_tests_properties(test-tbq-init PROPERTIES ENVIRONMENT "GGML_TQ_NORM_CORRECTION=0")
    set_tests_properties(test-tbq-init-correction PROPERTIES ENVIRONMENT "GGML_TQ_NORM_CORRECTION=1")
    llama_build_and_test(test-gdn-deferred.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-backend-events.cpp LABEL "main behavior backend" LINK ggml)
    llama_build_and_test(test-graph-leaves.cpp LABEL "main behavior backend" LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
if (LLAMA_MTMD)
    llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)
    llama_build_and_test(test-qwen3tts-stream.cpp LABEL "model behavior" LINK mtmd llama)
    set_tests_properties(test-qwen3tts-stream PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-qwen3tts-reference.cpp LABEL "model behavior" LINK mtmd llama)
    set_tests_properties(test-qwen3tts-reference PROPERTIES SKIP_RETURN_CODE 77)
    if (MTMD_QWEN3TTS_COREML)
        llama_build_and_test(test-qwen3tts-coreml.cpp LABEL "model behavior" LINK mtmd llama)
        set_tests_properties(test-qwen3tts-coreml PROPERTIES SKIP_RETURN_CODE 77)
        llama_build_and_test(test-qwen3tts-speaker-coreml.cpp LABEL "model behavior" LINK mtmd llama)
        set_tests_properties(test-qwen3tts-speaker-coreml PROPERTIES SKIP_RETURN_CODE 77)
        llama_build_and_test(test-qwen3tts-decoder-coreml.cpp LABEL "model behavior" LINK mtmd llama)
        set_tests_properties(test-qwen3tts-decoder-coreml PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # QVAC-21914: clip flash-attention AUTO budget arithmetic (pure CPU).
    llama_build_and_test(test-clip-fa-cutoff.cpp LINK mtmd)
    target_include_directories(test-clip-fa-cutoff PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd)

    # QVAC-23075: legacy projector alias resolution, which must stay gated on general.name.
    # Resolution is inline in mtmd-impl.h, so this one links on every platform.
    llama_build_and_test(test-clip-projector-alias.cpp LINK mtmd)
    target_include_directories(test-clip-projector-alias PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd)

    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        # Same reason as the llama tests above, and as the note at mtmd-subcontext.h's
        # mtmd_fa_effective_min_kv: these reach mtmd_calc_idefics3_sizing and mtmd_model_load,
        # which carry no MTMD_API decoration and so are not exported
        # across the Windows mtmd.dll boundary. They still run on every other platform, and on
        # Windows itself in a static build.

        # QVAC-23075: idefics3-family refined size and slice grid against the reference rule
        # (pure CPU, no model).
        llama_build_and_test(test-mtmd-preproc-sizing.cpp LINK mtmd)
        target_include_directories(test-mtmd-preproc-sizing PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd)

        # QVAC-23075: preprocessing metadata rejected at load, on generated metadata-only mmprojs.
        llama_build_and_test(test-clip-preproc-metadata.cpp LINK mtmd)
        target_include_directories(test-clip-preproc-metadata PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd)

        # Qwen3VL warmup image size, which sizes the compute reserve and mtmd_get_memory_usage,
        # on generated mmprojs: the size on a metadata-only one, and on a tiny weighted one that
        # images filling the bound in other shapes fit the reserve.
        llama_build_and_test(test-mtmd-warmup-size.cpp LINK mtmd)
        target_include_directories(test-mtmd-warmup-size PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd)
        foreach(mode IN ITEMS untiled tiled)
            llama_test(test-mtmd-warmup-size NAME test-mtmd-mergeable-pair-${mode} LABEL behavior
                ARGS ${mode} ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
        endforeach()
    endif()
endif()

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

llama_build_and_test(test-tensor-name-length.cpp)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

if (GGML_OPENCL)
    llama_build_and_test(test-opencl-buffer-type-init.cpp)
    set_tests_properties(test-opencl-buffer-type-init PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-opencl-add-strided-row.cpp)
    set_tests_properties(test-opencl-add-strided-row PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-opencl-mul-mat-sum-range.cpp)
    set_tests_properties(test-opencl-mul-mat-sum-range PROPERTIES
        SKIP_RETURN_CODE 77
        ENVIRONMENT "GGML_OPENCL_KQUANT_MC_GEMV=0;GGML_OPENCL_Q6K_GEMM_COK=0")
endif()

if (GGML_METAL)
    llama_build_and_test(test-metal-glu-alias.cpp)
    set_tests_properties(test-metal-glu-alias PROPERTIES SKIP_RETURN_CODE 77)
    llama_build_and_test(test-metal-conv-1d.cpp LABEL "main behavior backend" LINK ggml)
    set_tests_properties(test-metal-conv-1d PROPERTIES SKIP_RETURN_CODE 77)
    # the deferred gated delta net cases with the opt-in tree verify from carried queries, which the device reads once a
    # process. No -b, as test-vk-bf16-copy-fail: without a Metal device only the CPU is listed, and it is skipped
    llama_test(test-backend-ops NAME test-metal-gdn-tree-q ARGS -o "GATED_DELTA_NET_DEFERRED.*")
    set_tests_properties(test-metal-gdn-tree-q PROPERTIES ENVIRONMENT "GGML_METAL_GDN_TREE_Q=1")
endif()

find_package(Threads REQUIRED)
add_executable(test-hexagon-runtime-info test-hexagon-runtime-info.cpp)
target_compile_features(test-hexagon-runtime-info PRIVATE cxx_std_17)
target_link_libraries(test-hexagon-runtime-info PRIVATE Threads::Threads)
llama_test(test-hexagon-runtime-info)
set_tests_properties(test-hexagon-runtime-info PROPERTIES TIMEOUT 30)

foreach(hexagon_test test-hexagon-runtime-info-device test-hexagon-conv-taps)
    add_executable(${hexagon_test} ${hexagon_test}.cpp)
    target_link_libraries(${hexagon_test} PRIVATE ggml)
    llama_test(${hexagon_test})
    set_tests_properties(${hexagon_test} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endforeach()

set_tests_properties(test-hexagon-conv-taps PROPERTIES ENVIRONMENT "GGML_HEXAGON_DMA64=0")

llama_build_and_test(test-coreml-ffn.cpp LINK llama)
if (LLAMA_COREML_FFN)
    add_executable(test-metal-custom test-metal-custom.mm)
    target_compile_features(test-metal-custom PRIVATE cxx_std_17)
    target_compile_definitions(test-metal-custom PRIVATE GGML_METAL_CUSTOM_OPS)
    target_compile_options(test-metal-custom PRIVATE -fobjc-arc)
    target_link_libraries(test-metal-custom PRIVATE ggml ggml-metal "-framework Foundation" "-framework Metal")
    llama_test(test-metal-custom)
    set_tests_properties(test-metal-custom PROPERTIES SKIP_RETURN_CODE 77)
    # the device reads the variable once at init, so private Metal buffers need their own processes
    llama_test(test-metal-custom NAME test-metal-custom-private-buffers)
    set_tests_properties(test-metal-custom-private-buffers PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "GGML_METAL_SHARED_BUFFERS_DISABLE=1")
    llama_test(test-coreml-ffn NAME test-coreml-ffn-private-buffers)
    set_tests_properties(test-coreml-ffn-private-buffers PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "GGML_METAL_SHARED_BUFFERS_DISABLE=1")
    add_executable(test-coreml-ffn-export test-coreml-ffn-export.cpp)
    target_compile_features(test-coreml-ffn-export PRIVATE cxx_std_17)
    target_include_directories(test-coreml-ffn-export PRIVATE ${PROJECT_BINARY_DIR}/src)
    target_compile_definitions(test-coreml-ffn-export PRIVATE COREML_FFN_TEMPLATE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../src/llama-coreml-ffn-templates")
    target_link_libraries(test-coreml-ffn-export PRIVATE ggml)
    llama_test(test-coreml-ffn-export)
    add_executable(test-coreml-ffn-functions test-coreml-ffn-functions.mm)
    target_compile_features(test-coreml-ffn-functions PRIVATE cxx_std_17)
    target_compile_options(test-coreml-ffn-functions PRIVATE -fobjc-arc)
    target_include_directories(test-coreml-ffn-functions PRIVATE ${PROJECT_BINARY_DIR}/src)
    target_link_libraries(test-coreml-ffn-functions PRIVATE ggml "-framework Foundation" "-framework CoreML")
    llama_test(test-coreml-ffn-functions)
    set_tests_properties(test-coreml-ffn-functions PROPERTIES SKIP_RETURN_CODE 77)
endif()

if (TARGET ggml-cuda)
    get_target_property(ggml_cuda_definitions ggml-cuda COMPILE_DEFINITIONS)
endif()

if (TARGET ggml-cuda AND "GGML_CUDA_H3_FLASH_ATTN" IN_LIST ggml_cuda_definitions)
    if (GGML_CUDA_CUTLASS AND NOT GGML_CUDA_FORCE_MMQ AND NOT GGML_CUDA_FORCE_CUBLAS)
        add_test(NAME test-cuda-h3-cutlass
            COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_H3_FLASH_ATTN
                $<TARGET_FILE:test-cuda-h3-attention> --cutlass $<TARGET_FILE:test-backend-ops>)
        set_tests_properties(test-cuda-h3-cutlass PROPERTIES
            FAIL_REGULAR_EXPRESSION "not supported;can_implement failed;initialize failed" SKIP_RETURN_CODE 77)
    endif()
    add_executable(test-cuda-h3-attention test-cuda-h3-attention.cpp)
    target_link_libraries(test-cuda-h3-attention PRIVATE ggml)
    if (GGML_BACKEND_DL)
        add_dependencies(test-cuda-h3-attention ggml-cuda)
    else()
        target_link_libraries(test-cuda-h3-attention PRIVATE ggml-cuda)
    endif()
    add_test(NAME test-cuda-h3-attention-ggml
        COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_H3_FLASH_ATTN
            $<TARGET_FILE:test-cuda-h3-attention>)
    set_tests_properties(test-cuda-h3-attention-ggml PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME test-cuda-h3-attention-flash
        COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_DISABLE_FUSION
            GGML_CUDA_H3_FLASH_ATTN=1
            $<TARGET_FILE:test-cuda-h3-attention> --flash)
    set_tests_properties(test-cuda-h3-attention-flash PROPERTIES
        ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1" SKIP_RETURN_CODE 77)
    add_test(NAME test-cuda-h3-attention-near-zero-unfused
        COMMAND ${CMAKE_COMMAND} -E env GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_H3_FLASH_ATTN=1
            $<TARGET_FILE:test-cuda-h3-attention> --near-zero)
    set_tests_properties(test-cuda-h3-attention-near-zero-unfused PROPERTIES SKIP_RETURN_CODE 77)
    if (GGML_CUDA_GRAPHS)
        add_test(NAME test-cuda-h3-attention-graphs
            COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_DISABLE_GRAPHS --unset=GGML_CUDA_DISABLE_FUSION
                GGML_CUDA_H3_FLASH_ATTN=1 $<TARGET_FILE:test-cuda-h3-attention> --graphs)
        set_tests_properties(test-cuda-h3-attention-graphs PROPERTIES
            ENVIRONMENT "GGML_CUDA_GRAPH_DEBUG=1" SKIP_RETURN_CODE 77)
    endif()
endif()


if (TARGET ggml-cuda AND NOT GGML_CUDA_FORCE_MMQ AND NOT GGML_CUDA_FORCE_CUBLAS)
    add_executable(test-cuda-h3-projection test-cuda-h3-projection.cpp)
    target_link_libraries(test-cuda-h3-projection PRIVATE ggml)
    if (GGML_BACKEND_DL)
        add_dependencies(test-cuda-h3-projection ggml-cuda)
    else()
        target_link_libraries(test-cuda-h3-projection PRIVATE ggml-cuda)
    endif()

    foreach(projection RANGE 0 3)
        add_test(NAME test-cuda-h3-projection-${projection}
            COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE
                GGML_CUDA_H3_BF16_PROJECTIONS=1 $<TARGET_FILE:test-cuda-h3-projection> ${projection} bf16)
        set_tests_properties(test-cuda-h3-projection-${projection} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    add_test(NAME test-cuda-h3-projection-unset
        COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE --unset=GGML_CUDA_H3_BF16_PROJECTIONS
            $<TARGET_FILE:test-cuda-h3-projection> 3 off)
    add_test(NAME test-cuda-h3-projection-f32-op
        COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE
            GGML_CUDA_H3_BF16_PROJECTIONS=1 $<TARGET_FILE:test-cuda-h3-projection> 3 f32-op)
    set_tests_properties(test-cuda-h3-projection-unset test-cuda-h3-projection-f32-op PROPERTIES SKIP_RETURN_CODE 77)
    foreach(precision IN ITEMS AUTO Auto FP32 FP16 BF16)
        if (precision STREQUAL "AUTO" OR precision STREQUAL "Auto")
            set(expected bf16)
        else()
            set(expected off)
        endif()
        add_test(NAME test-cuda-h3-projection-override-${precision}
            COMMAND ${CMAKE_COMMAND} -E env GGML_CUDA_H3_BF16_PROJECTIONS=1 GGML_CUDA_CUBLAS_COMPUTE_TYPE=${precision}
                $<TARGET_FILE:test-cuda-h3-projection> 3 ${expected})
        set_tests_properties(test-cuda-h3-projection-override-${precision} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    add_test(NAME test-cuda-h3-projection-padded
        COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE
            GGML_CUDA_H3_BF16_PROJECTIONS=1 GGML_CUDA_DISABLE_GRAPHS=1 $<TARGET_FILE:test-cuda-h3-projection> 3 padded)
    set_tests_properties(test-cuda-h3-projection-padded PROPERTIES SKIP_RETURN_CODE 77)

    if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND NOT GGML_CUDA_NO_VMM)
        find_package(CUDAToolkit REQUIRED)
        add_library(test-cuda-h3-projection-oom SHARED test-cuda-h3-projection-oom.cpp)
        target_include_directories(test-cuda-h3-projection-oom PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(test-cuda-h3-projection-oom PRIVATE ${CMAKE_DL_LIBS})
        add_dependencies(test-cuda-h3-projection test-cuda-h3-projection-oom)
        set(h3_oom_reservations 1 2)
        if (NOT GGML_STATIC)
            list(APPEND h3_oom_reservations 3 4)
        endif()
        foreach(reservation IN LISTS h3_oom_reservations)
            add_test(NAME test-cuda-h3-projection-oom-${reservation}
                COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE --unset=GGML_CUDA_TEST_VMM_RESERVE_FAIL
                    GGML_CUDA_H3_BF16_PROJECTIONS=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_TEST_H3_SCRATCH_RESERVATION=${reservation}
                    LD_PRELOAD=$<TARGET_FILE:test-cuda-h3-projection-oom> $<TARGET_FILE:test-cuda-h3-projection> 3 fallback)
            set_tests_properties(test-cuda-h3-projection-oom-${reservation} PROPERTIES SKIP_RETURN_CODE 77)
            if (GGML_CUDA_GRAPHS AND reservation GREATER_EQUAL 3)
                add_test(NAME test-cuda-h3-projection-oom-${reservation}-graphs
                    COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE
                        --unset=GGML_CUDA_TEST_VMM_RESERVE_FAIL --unset=GGML_CUDA_DISABLE_GRAPHS
                        GGML_CUDA_H3_BF16_PROJECTIONS=1 GGML_CUDA_GRAPH_DEBUG=1
                        GGML_TEST_H3_SCRATCH_RESERVATION=${reservation}
                        LD_PRELOAD=$<TARGET_FILE:test-cuda-h3-projection-oom>
                        $<TARGET_FILE:test-cuda-h3-projection> 3 fallback-graphs)
                set_tests_properties(test-cuda-h3-projection-oom-${reservation}-graphs PROPERTIES SKIP_RETURN_CODE 77)
            endif()
        endforeach()
    endif()
endif()

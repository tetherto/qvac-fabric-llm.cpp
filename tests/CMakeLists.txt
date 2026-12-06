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
    llama_build_and_test(test-head-shortlist.cpp LABEL "main behavior")
    target_include_directories(test-head-shortlist PRIVATE ${PROJECT_SOURCE_DIR}/src)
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
    llama_build_and_test(test-server-worker-pool.cpp LABEL "main behavior")
    target_include_directories(test-server-worker-pool PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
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
    if (GGML_CUDA)
        llama_test(test-llama-archs NAME test-mtp-shared ARGS --mtp-shared)
    endif()
endif()
llama_test(test-llama-archs NAME test-glm5-kpool-sequences ARGS --glm5-kpool-sequences)
llama_test(test-llama-archs NAME test-glm5-invalid-metadata ARGS --glm5-invalid-metadata)
llama_test(test-llama-archs NAME test-qsa-one-seq-rows ARGS --qsa-one-seq-rows)
llama_test(test-llama-archs NAME test-hadamard-contracts ARGS --hadamard-contracts)
llama_test(test-llama-archs NAME test-layer-inp-pos-min ARGS --layer-inp-pos-min)
llama_test(test-llama-archs NAME test-fit-borrowing-draft ARGS --fit-borrowing-draft)
llama_test(test-llama-archs NAME test-moe-no-output-ubatches ARGS --moe-no-output-ubatches)
set_tests_properties(test-moe-no-output-ubatches PROPERTIES ENVIRONMENT GGML_SCHED_DEBUG_REALLOC=1)
llama_test(test-llama-archs NAME test-router-src1-prec ARGS --router-src1-prec)
llama_test(test-llama-archs NAME test-q8-src1-prec ARGS --q8-src1-prec)
if (NOT GGML_WEBGPU)
    llama_test(test-llama-archs NAME test-qsa-unified-multiseq ARGS --qsa-unified-multiseq --seed 1)
endif()
llama_test(test-llama-archs NAME test-qwen4-layer-capture LABEL behavior ARGS --qwen4-capture)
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

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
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

# The dummy-model decode tests below get no benefit from many threads, and a
# high thread count makes them collapse on shared CI runners: every graph node
# is a threadpool barrier that needs all n_threads scheduled, so under external
# CPU contention the wall time degrades superlinearly (measured: the save/load
# sweep at 32 threads goes from 41 s idle to ~50 s per model with one competing
# 32-thread load — >90 min for the sweep). --models ignores -t and
# LLAMA_ARG_THREADS: it runs min(hw/2, 4) models at once with (hw/2)/workers
# threads each, so a 48-thread runner gets 4 x 6. TEST_ARG_HARDWARE_CONCURRENCY=8
# pins that to 4 x 1.

# Test context state handling across all architectures, using the generated dummy models. The graph slot cases
# (about 40% of the run) have their own entry, so neither passes TIMEOUT on a slow software Vulkan runner.
set(LLAMA_CONTEXT_GRAPH_SLOT_CASES "graph_slot.*")
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}" --test "(?!${LLAMA_CONTEXT_GRAPH_SLOT_CASES}).*"
)
# abort on graph reallocations that the initial reserve should have covered
# TIMEOUT is belt and braces for badly contended runners; the property also
# overrides the CTest default and the ctest --timeout values passed by the
# workflow jobs.
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1;TEST_ARG_HARDWARE_CONCURRENCY=8"
    TIMEOUT 3600
)

# its own working directory: the per-model logs would collide with test-llama-context under ctest -j
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-llama-context-graph-slots")
llama_test(
    test-llama-context
    NAME test-llama-context-graph-slots
    LABEL "main behavior backend"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-llama-context-graph-slots"
    ARGS --models "${MODEL_DIR}" --test "${LLAMA_CONTEXT_GRAPH_SLOT_CASES}"
)
set_tests_properties(test-llama-context-graph-slots PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1;TEST_ARG_HARDWARE_CONCURRENCY=8"
    TIMEOUT 3600
)

# the recurrent-state cases with the deferred gated delta net commit (qwen35, qwen35moe)
# its own working directory: the per-model logs would collide with test-llama-context under ctest -j
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-llama-context-gdn-deferred")
llama_test(
    test-llama-context
    NAME test-llama-context-gdn-deferred
    LABEL "main behavior backend"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-llama-context-gdn-deferred"
    ARGS --models "${MODEL_DIR}" --test "rollback|replay|shared|share-verify|swap|swap-rollback|deferred-mode"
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
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
llama_build_and_test(test-model-load-meta-only.cpp  LABEL behavior)
llama_build_and_test(test-speculative-draft-mismatch.cpp LABEL behavior)
llama_build_and_test(test-tokenizer-inkling2.cpp LABEL behavior)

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

if (TARGET ggml-base)
    llama_build_and_test(test-openvino-permute.cpp LINK ggml-base)
endif()

add_executable(test-vulkan-fa-gqa test-vulkan-fa-gqa.cpp)
target_link_libraries(test-vulkan-fa-gqa PRIVATE ggml-base)
target_compile_features(test-vulkan-fa-gqa PRIVATE cxx_std_17)
target_include_directories(test-vulkan-fa-gqa PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_test(test-vulkan-fa-gqa)

llama_build(test-vulkan-q8-wmma.cpp LINK ggml)
if (GGML_VULKAN AND GGML_BACKEND_DL)
    add_dependencies(test-vulkan-q8-wmma ggml-vulkan)
endif()

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)
if (GGML_VULKAN_TEST_HOOKS)
    # the Vulkan route cases also assert the statistics only GGML_VULKAN_TEST_HOOKS exports
    target_compile_definitions(test-backend-ops PRIVATE GGML_VULKAN_TEST_HOOKS)
endif()
llama_build(test-vk-mul-mat-row-trim.cpp LINK ggml)
if (GGML_VULKAN)
    if (GGML_BACKEND_DL)
        add_dependencies(test-vk-mul-mat-row-trim ggml-vulkan)
    endif()
    llama_test_cmd(${CMAKE_COMMAND} NAME test-vk-mul-mat-row-trim LABEL vulkan-strix
        ARGS -DTEST_EXE=$<TARGET_FILE:test-vk-mul-mat-row-trim> -P ${CMAKE_CURRENT_SOURCE_DIR}/test-vk-mul-mat-row-trim.cmake)
    llama_build(test-vk-submit-sizing.cpp LINK ggml)
    if (GGML_BACKEND_DL)
        add_dependencies(test-vk-submit-sizing ggml-vulkan)
    endif()
    llama_test(test-vk-submit-sizing LABEL vulkan)
    # The order tests call entry points that only GGML_VULKAN_TEST_HOOKS builds into ggml-vulkan.
    if (GGML_VULKAN_TEST_HOOKS)
        foreach(target IN ITEMS test-vk-moe-tail-order test-vk-graph-order test-vk-cover-check)
            llama_build(${target}.cpp LINK ggml-base)
            target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
            if (GGML_BACKEND_DL)
                # Load the test entry point without registering the backend (registration initializes Vulkan).
                target_sources(${target} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-backend-dl.cpp)
                target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
                add_dependencies(${target} ggml-vulkan)
            else()
                target_link_libraries(${target} PRIVATE ggml-vulkan)
            endif()
        endforeach()
        llama_test(test-vk-graph-order ARGS $<TARGET_FILE:ggml-vulkan>)
        set_property(TEST test-vk-graph-order PROPERTY ENVIRONMENT
            GGML_VK_MMID_PREFETCH=1 GGML_VK_MMID_EPILOGUE=1 GGML_VK_FUSE_SITU=1 GGML_VK_FUSE_MMID_SITU=1
            GGML_VK_FUSE_MMID_MUL_MUL=1 GGML_VK_FUSE_LOOP_CTRL=1 GGML_VK_LOOP_CTRL_TILED=1
            GGML_VK_FUSE_LOOP_CTRL_VIEW=1 GGML_VK_LOOP_CTRL_TILED_VIEW=0
            GGML_VK_FUSE_FA_GATE=1
            GGML_VK_FUSE_CONTROL_MIX=1 GGML_VK_FA_BIAS_COOP=1 GGML_VK_FA_BIAS_SUB=1 GGML_VK_FA_BIAS_FOLD=1 GGML_VK_FA_F16ACC=0)
        llama_test(test-vk-cover-check ARGS $<TARGET_FILE:ggml-vulkan>)
        set_property(TEST test-vk-cover-check PROPERTY ENVIRONMENT
            GGML_VK_FUSE_SITU=1 GGML_VK_FUSE_SHORT_CONV=1 GGML_VK_FUSE_CONTROL_MIX=1 GGML_VK_FUSE_DEPTH_MIX=1
            GGML_VK_FUSE_L2_CLIP=1 GGML_VK_FUSE_LOOP_CTRL=1 GGML_VK_LOOP_CTRL_TILED=1)
        foreach(enabled IN ITEMS 0 1)
            llama_test(test-vk-graph-order NAME test-vk-loop-ctrl-jobs-order-${enabled}
                ARGS $<TARGET_FILE:ggml-vulkan> jobs-${enabled})
            set_property(TEST test-vk-loop-ctrl-jobs-order-${enabled} PROPERTY ENVIRONMENT
                GGML_VK_LOOP_CTRL_JOBS=${enabled} GGML_VK_FUSE_LOOP_CTRL=1 GGML_VK_LOOP_CTRL_TILED=1
                GGML_VK_FUSE_LOOP_CTRL_TILED_NORM=1 GGML_VK_FUSE_LOOP_CTRL_VIEW=1 GGML_VK_FUSE_CONTROL_MIX=1)
            llama_test(test-vk-moe-tail-order NAME test-vk-moe-tail-order-${enabled} ARGS $<TARGET_FILE:ggml-vulkan>)
            set_tests_properties(test-vk-moe-tail-order-${enabled} PROPERTIES ENVIRONMENT
                "GGML_VK_FUSE_MOE_TAIL=${enabled};GGML_VK_FUSE_SHORT_CONV_STATE=1;GGML_VK_FUSE_SHORT_CONV_STATE_ADD=1")
        endforeach()
    endif()
    llama_test_cmd(${CMAKE_COMMAND} NAME test-vk-loop-ctrl-jobs-required
        ARGS -DTEST_EXE=$<TARGET_FILE:test-backend-ops> -P ${CMAKE_CURRENT_SOURCE_DIR}/test-loop-ctrl-jobs-required.cmake)
    # the loop controller cases with every BF16 weight copy failing to allocate: the F32 weights must still serve.
    # No -b: test-backend-ops fails on a missing device, and a runner without a Vulkan device only skips the CPU
    llama_test(test-backend-ops NAME test-vk-bf16-copy-fail ARGS -o LOOP_CTRL)
    set_tests_properties(test-vk-bf16-copy-fail PROPERTIES ENVIRONMENT "GGML_VK_FORCE_BF16_COPY_FAIL=1")
    # a run passes only when cases ran on the device and none failed; no device, or no supported case, skips
    set(vk_cases_device Vulkan0)
    set(vk_cases_skip_marker VK_CASES_SKIPPED)
    foreach(nb IN ITEMS 2 3)
        llama_test_cmd(${CMAKE_COMMAND} NAME test-vk-fa-gqa-merge-streams-nb${nb}
            ARGS -DTEST_EXE=$<TARGET_FILE:test-backend-ops> -DNB=${nb} -DSKIP_MARKER=${vk_cases_skip_marker}
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/test-vulkan-fa-gqa-streams.cmake)
        set_tests_properties(test-vk-fa-gqa-merge-streams-nb${nb} PROPERTIES
            ENVIRONMENT "GGML_VK_FA_DEBUG=1;GGML_VK_FA_GQA_MERGE=2" SKIP_REGULAR_EXPRESSION ${vk_cases_skip_marker})
    endforeach()

    llama_build_and_test(test-vulkan-descriptor-layout.cpp LINK ggml)
    set_tests_properties(test-vulkan-descriptor-layout PROPERTIES SKIP_REGULAR_EXPRESSION ${vk_cases_skip_marker})
    if (GGML_BACKEND_DL)
        add_dependencies(test-vulkan-descriptor-layout ggml-vulkan)
        foreach(backend IN LISTS GGML_AVAILABLE_BACKENDS)
            if (TARGET ${backend} AND backend MATCHES "^ggml-cpu($|-)")
                add_dependencies(test-vulkan-descriptor-layout ${backend})
            endif()
        endforeach()
    endif()

    function(vk_test_cases name format)
        llama_test_cmd(${CMAKE_COMMAND} NAME ${name}
            ARGS -DFORMAT=${format} -DDEVICE=${vk_cases_device} -DSKIP_MARKER=${vk_cases_skip_marker}
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/test-vulkan-cases.cmake -- ${ARGN})
        set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION ${vk_cases_skip_marker})
    endfunction()
    set(vk_ops $<TARGET_FILE:test-backend-ops> -b ${vk_cases_device})
    foreach(enabled IN ITEMS 0 1)
        vk_test_cases(test-vk-loop-ctrl-jobs-${enabled} ops ${vk_ops} -o LOOP_CTRL_TILED_NORM_JOBS)
        set_tests_properties(test-vk-loop-ctrl-jobs-${enabled} PROPERTIES ENVIRONMENT "GGML_VK_LOOP_CTRL_JOBS=${enabled}")
        vk_test_cases(test-vk-moe-tail-${enabled} ops ${vk_ops} -o MOE_TAIL)
        set_tests_properties(test-vk-moe-tail-${enabled} PROPERTIES ENVIRONMENT "GGML_VK_FUSE_MOE_TAIL=${enabled}")
    endforeach()
    foreach(mode IN ITEMS 0 2)
        vk_test_cases(test-vk-fa-gqa-merge-${mode} ops ${vk_ops} -o FLASH_ATTN_EXT -p "gqa_merge=1$")
        set_tests_properties(test-vk-fa-gqa-merge-${mode} PROPERTIES
            ENVIRONMENT "GGML_VK_FA_GQA_MERGE=${mode};GGML_VK_FA_BIAS_SUB=1")
    endforeach()
    vk_test_cases(test-vk-gate-mul-mat-off ops ${vk_ops} -o GATE_MUL_MAT -p "case=self")
    set_tests_properties(test-vk-gate-mul-mat-off PROPERTIES ENVIRONMENT "GGML_VK_FUSE_GATE_MUL_MAT=0")
    vk_test_cases(test-vk-mmv-chunked ops ${vk_ops} -o MUL_MAT -p "mmv_chunked=1$")
    vk_test_cases(test-vk-mmv-chunked-off ops ${vk_ops} -o MUL_MAT -p "mmv_chunked=1$")
    set_tests_properties(test-vk-mmv-chunked-off PROPERTIES ENVIRONMENT "GGML_VK_MMV_CHUNKED=0")
    vk_test_cases(test-vk-dense-f32b ops ${CMAKE_COMMAND} -E env --unset=GGML_VK_DENSE_F32B ${vk_ops} -o MUL_MAT_DENSE_F32B)
    vk_test_cases(test-vk-dense-f32b-off ops ${vk_ops} -o MUL_MAT_DENSE_F32B)
    set_tests_properties(test-vk-dense-f32b-off PROPERTIES ENVIRONMENT "GGML_VK_DENSE_F32B=0")
    # producer waves on the 40-CU Radeon 8060S its canary counts are written for; other devices skip. The route
    # bounds run in main, the 120-shape sweep (about 11 minutes) under its own label.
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
    foreach(down 0 1)
        llama_test_cmd(${CMAKE_COMMAND} NAME test-vk-loop-ctrl-down${down}
            ARGS -DTEST_EXE=$<TARGET_FILE:test-backend-ops> -DBACKEND=Vulkan0 -DDOWN=${down}
                 -DSKIP_MARKER=${vk_cases_skip_marker} -P ${CMAKE_CURRENT_SOURCE_DIR}/test-loop-ctrl-down.cmake)
        set_tests_properties(test-vk-loop-ctrl-down${down} PROPERTIES
            PASS_REGULAR_EXPRESSION "LOOP_CTRL DOWN=${down} verified [1-9][0-9]* cases"
            SKIP_REGULAR_EXPRESSION ${vk_cases_skip_marker})
    endforeach()

    function(test_vk_route name switch target)
        set(format ops)
        if (target STREQUAL "test-llama-archs")
            set(format archs)
        endif()
        vk_test_cases(test-vk-${name} ${format} $<TARGET_FILE:${target}> -b ${vk_cases_device} ${ARGN})
        if (switch)
            set_tests_properties(test-vk-${name} PROPERTIES ENVIRONMENT "${switch}")
        endif()
    endfunction()
    set(gate_args -a inkling2 -s 1)
    test_vk_route(inkling2-gate "" test-llama-archs ${gate_args})
    test_vk_route(inkling2-gate-no-fusion GGML_VK_DISABLE_FUSION=1 test-llama-archs ${gate_args})
    test_vk_route(inkling2-gate-no-optimize GGML_VK_DISABLE_GRAPH_OPTIMIZE=1 test-llama-archs ${gate_args})
    test_vk_route(sigmoid-mul-count "" test-backend-ops -o UNARY_MUL_FUSION -p "type=f32")
    test_vk_route(sigmoid-mul-count-no-fusion GGML_VK_DISABLE_FUSION=1 test-backend-ops -o UNARY_MUL_FUSION -p "type=f32")
    test_vk_route(mmid-situ-skipped-scale "" test-backend-ops -o MMID_SITU -p "skipped_scale=nonfinite|fallback=preserve_unavailable")

    set(row_trim_args -o MUL_MAT_ROW_TRIM -p "n=(33|56|64),k=256,kept_rows=2000,probe=prefix$")
    test_vk_route(row-trim GGML_TEST_REQUIRE_ROW_TRIM=1 test-backend-ops ${row_trim_args})
    test_vk_route(row-trim-off GGML_VK_DISABLE_MUL_MAT_ROW_TRIM=1 test-backend-ops ${row_trim_args})

    set(bucket_args -o MUL_MAT_ID_BUCKET -p "^n=5,m=35,.*scales=0.*bias=0|^n=9,m=35,.*scales=1")
    test_vk_route(mmid-bucket "" test-backend-ops ${bucket_args})
    test_vk_route(mmid-bucket-off GGML_VK_MMID_BUCKET=0 test-backend-ops ${bucket_args})
    test_vk_route(mmid-bucket-no-mmvq GGML_VK_DISABLE_MMVQ=1 test-backend-ops ${bucket_args})
    test_vk_route(mmid-bucket-no-dot GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 test-backend-ops ${bucket_args})
    test_vk_route(mmid-bucket-no-epilogue GGML_VK_MMID_EPILOGUE=0 test-backend-ops ${bucket_args})
    set(scales_args -o MUL_MAT_ID_BUCKET -p "^n=8,m=35,.*scales=2,layout=per_token,")
    test_vk_route(mmid-bucket-no-fusion GGML_VK_DISABLE_FUSION=1 test-backend-ops ${scales_args})
    test_vk_route(mmid-bucket-no-double-mul GGML_VK_FUSE_MMID_MUL_MUL=0 test-backend-ops ${scales_args})

    set(wmma_args -o MUL_MAT_ID -p "n_mats=2,n_used=2,.*wmma=taken")
    test_vk_route(mmid-wmma "" test-backend-ops ${wmma_args})
    test_vk_route(mmid-wmma-off GGML_VK_MMID_WMMA=0 test-backend-ops ${wmma_args})
    test_vk_route(mmid-wmma-no-dot GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 test-backend-ops ${wmma_args})
    test_vk_route(mmid-wmma-no-prefetch GGML_VK_MMID_PREFETCH=0 test-backend-ops ${wmma_args})
    test_vk_route(mmid-wmma-no-coopmat GGML_VK_DISABLE_COOPMAT=1 test-backend-ops ${wmma_args})
endif()

llama_build_and_test(test-backend-tensor.cpp LINK ggml)
llama_test(test-backend-tensor NAME test-tensor-n-set-bounds ARGS --wrapped-set)
llama_test(test-backend-tensor NAME test-tensor-n-get-bounds ARGS --wrapped-get)
if (GGML_VULKAN)
    # a 16-byte staging block splits the batched Vulkan copies of these small tensors across several submits
    llama_test(test-backend-tensor NAME test-vk-tensor-n-small-staging)
    set_tests_properties(test-vk-tensor-n-small-staging PROPERTIES ENVIRONMENT "GGML_VK_SUBALLOCATION_BLOCK_SIZE=16")
    # A driver can leave the expected bytes intact even for an invalid overlapping copy.
    set_tests_properties(test-backend-tensor test-vk-tensor-n-small-staging PROPERTIES
        FAIL_REGULAR_EXPRESSION "VUID-vkCmdCopyBuffer-pRegions-00117;SYNC-HAZARD")
endif()

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-backend-memory.cpp LINK ggml)
# a synthetic buffer type with a guard; needs the non-public ggml-backend-impl.h
llama_build_and_test(test-backend-buffer-size.cpp LINK ggml)
target_include_directories(test-backend-buffer-size PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)

llama_build_and_test(test-vulkan-buffer-capacity.cpp LINK ggml)
target_include_directories(test-vulkan-buffer-capacity PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)

# Host-side shader tests also run in CPU-only builds; neither creates a Vulkan device.
if (NOT CMAKE_CROSSCOMPILING)
    find_program(LLAMA_TEST_GLSLC glslc HINTS "$ENV{VULKAN_SDK}/bin")
    find_package(SPIRV-Headers CONFIG QUIET HINTS "$ENV{VULKAN_SDK}")
    # this directory imports its own target, so it needs the include override ggml-vulkan applies to its copy
    if (GGML_VULKAN_SPIRV_INCLUDE_DIR AND TARGET SPIRV-Headers::SPIRV-Headers)
        set_property(TARGET SPIRV-Headers::SPIRV-Headers PROPERTY INTERFACE_INCLUDE_DIRECTORIES "${GGML_VULKAN_SPIRV_INCLUDE_DIR}")
    endif()
    if (LLAMA_TEST_GLSLC AND TARGET SPIRV-Headers::SPIRV-Headers)
        find_program(LLAMA_TEST_SPIRV_VAL spirv-val HINTS "$ENV{VULKAN_SDK}/bin")
        add_executable(test-vulkan-float-controls test-vulkan-float-controls.cpp)
        target_compile_features(test-vulkan-float-controls PRIVATE cxx_std_17)
        target_include_directories(test-vulkan-float-controls PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
        target_link_libraries(test-vulkan-float-controls PRIVATE SPIRV-Headers::SPIRV-Headers)
        llama_test_cmd(${CMAKE_COMMAND} NAME test-vulkan-float-controls LABEL vulkan
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            ARGS -DTEST_EXE=$<TARGET_FILE:test-vulkan-float-controls> -DGLSLC=${LLAMA_TEST_GLSLC}
                -DSPIRV_VAL=${LLAMA_TEST_SPIRV_VAL} -P ${CMAKE_CURRENT_SOURCE_DIR}/test-vulkan-float-controls.cmake)

        if (UNIX AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.19)
            find_package(Vulkan QUIET)
            find_program(LLAMA_TEST_BASH bash)
            find_program(LLAMA_TEST_NINJA ninja)
            if (Vulkan_FOUND AND LLAMA_TEST_BASH AND LLAMA_TEST_NINJA)
                llama_test_cmd(${CMAKE_COMMAND} NAME test-vulkan-shader-deps LABEL vulkan
                    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                    ARGS -E env GLSLC=${LLAMA_TEST_GLSLC} ${LLAMA_TEST_BASH} ${CMAKE_CURRENT_SOURCE_DIR}/test-vulkan-shader-deps.sh
                        -DCMAKE_MAKE_PROGRAM=${LLAMA_TEST_NINJA} -DVulkan_LIBRARY=${Vulkan_LIBRARY}
                        -DVulkan_INCLUDE_DIR=${Vulkan_INCLUDE_DIR} -DSPIRV-Headers_DIR=${SPIRV-Headers_DIR})
                set_tests_properties(test-vulkan-shader-deps PROPERTIES SKIP_RETURN_CODE 77)
            endif()
        endif()
    endif()
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)


llama_build_and_test(test-convrot.cpp LINK ggml)

llama_build(test-im2col-3d.cpp LINK ggml)
if (GGML_CPU)
    llama_test(test-im2col-3d NAME test-im2col-3d-cpu LABEL "main behavior backend" ARGS CPU)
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
    llama_test(test-hip-fattn-f32 NAME test-cpu-fattn-padding ARGS cpu-padding)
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
    llama_build_and_test(test-graph-leaves.cpp LABEL "main behavior backend" LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
if (LLAMA_MTMD)
    llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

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
    # an expert count without a map0 kernel must run on the mat-vec kernels instead of aborting
    llama_test(test-backend-ops NAME test-metal-mmid-no-map0 ARGS -b MTL0 -o MUL_MAT_ID -p "n_used=3,b=0,m=512,n=32,")
    set_tests_properties(test-metal-mmid-no-map0 PROPERTIES PASS_REGULAR_EXPRESSION "  2/2 tests passed")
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
    add_executable(test-coreml-ffn-export test-coreml-ffn-export.cpp)
    target_compile_features(test-coreml-ffn-export PRIVATE cxx_std_17)
    target_include_directories(test-coreml-ffn-export PRIVATE ${PROJECT_BINARY_DIR}/src)
    target_link_libraries(test-coreml-ffn-export PRIVATE ggml)
    llama_test(test-coreml-ffn-export)
endif()

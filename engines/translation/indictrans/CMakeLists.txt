option(TRANSLATION_INDICTRANS_USE_OPENCL "translation: allow IndicTrans to select registered OpenCL devices by default" OFF)

find_package(sentencepiece CONFIG QUIET)
if (TARGET sentencepiece::sentencepiece)
    set(indictrans_sentencepiece sentencepiece::sentencepiece)
elseif (WIN32)
    find_path(INDICTRANS_SENTENCEPIECE_INCLUDE_DIR NAMES sentencepiece_processor.h REQUIRED)
    find_library(INDICTRANS_SENTENCEPIECE_LIBRARY NAMES sentencepiece REQUIRED)
    add_library(fabric-indictrans-sentencepiece UNKNOWN IMPORTED)
    set_target_properties(fabric-indictrans-sentencepiece PROPERTIES
        IMPORTED_LOCATION "${INDICTRANS_SENTENCEPIECE_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${INDICTRANS_SENTENCEPIECE_INCLUDE_DIR}"
    )
    set(indictrans_sentencepiece fabric-indictrans-sentencepiece)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(INDICTRANS_SENTENCEPIECE REQUIRED IMPORTED_TARGET sentencepiece)
    set(indictrans_sentencepiece PkgConfig::INDICTRANS_SENTENCEPIECE)
endif()

add_library(fabric-indictrans STATIC
    nmt.cpp
    nmt_beam_search.cpp
    nmt_graph_decoder.cpp
    nmt_graph_encoder.cpp
    nmt_loader.cpp
    nmt_loader_parse.cpp
    nmt_state_backend.cpp
    nmt_tokenization.cpp
    nmt_utils.cpp
)
target_include_directories(fabric-indictrans PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(fabric-indictrans PUBLIC cxx_std_20)
target_compile_definitions(fabric-indictrans PRIVATE $<$<PLATFORM_ID:Windows>:NOMINMAX>)
if (TRANSLATION_INDICTRANS_USE_OPENCL)
    target_compile_definitions(fabric-indictrans PRIVATE QVAC_NMTCPP_USE_OPENCL)
endif()
target_link_libraries(fabric-indictrans PUBLIC ggml ${indictrans_sentencepiece})
set_target_properties(fabric-indictrans PROPERTIES POSITION_INDEPENDENT_CODE ON)

if (LLAMA_BUILD_TESTS AND (GGML_CPU OR GGML_CPU_ALL_VARIANTS))
    add_executable(test-indictrans-parity test-indictrans-parity.cpp)
    target_link_libraries(test-indictrans-parity PRIVATE fabric-indictrans)
    translation_add_cpu_module_dependencies(test-indictrans-parity)

    set(INDICTRANS_TEST_MODEL "" CACHE FILEPATH "Path to ggml-indictrans2-en-indic-dist-200M-q4_0.bin for the CPU parity test")
    if (INDICTRANS_TEST_MODEL)
        add_test(NAME test-indictrans-parity COMMAND test-indictrans-parity "${INDICTRANS_TEST_MODEL}")
        set_tests_properties(test-indictrans-parity PROPERTIES TIMEOUT 120)
    endif()
endif()

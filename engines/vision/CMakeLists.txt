option(VISION_BUILD_TESTS "vision: build the C++ inference tests" OFF)
option(VISION_BUILD_FUZZING "vision: build the Clang libFuzzer preprocessing target" OFF)

find_path(VISION_STB_INCLUDE_DIR stb_image_resize2.h PATH_SUFFIXES stb)
if (NOT VISION_STB_INCLUDE_DIR)
    # Same revision as the SDK's stb port. Offline builds can supply the headers.
    include(FetchContent)
    FetchContent_Declare(vision_stb
        URL https://github.com/nothings/stb/archive/f75e8d1cad7d90d72ef7a4661f1b994ef78b4e31.tar.gz
        URL_HASH SHA512=4a733aefb816a366c999663e3d482144616721b26c321ee5dd0dce611a34050b6aef97d46bd2c4f8a9631d83b097491a7ce88607fd9493d880aaa94567a68cce)
    FetchContent_MakeAvailable(vision_stb)
    set(VISION_STB_INCLUDE_DIR "${vision_stb_SOURCE_DIR}")
endif()

add_library(fabric-vision STATIC
    model-interface/GgmlBackend.cpp
    model-interface/ImagePreprocessor.cpp
    model-interface/ModelFit.cpp
    model-interface/ModelFootprint.cpp
    model-interface/bridgedepth/BridgeDepthGraph.cpp
    model-interface/bridgedepth/BridgeDepthModel.cpp
    model-interface/cleanpose/CleanPoseHead.cpp
    model-interface/cleanpose/CleanPoseModel.cpp
    model-interface/cleanpose/CleanPosePoints.cpp
    model-interface/cleanpose/CleanPoseRgb.cpp
    model-interface/megaloc/MegaLocModel.cpp
    model-interface/megaloc/MegaLocPreprocessor.cpp
    model-interface/mobilenet/ClassificationModel.cpp
    model-interface/mobilenet/MobileNetGraph.cpp
    model-interface/rtmdet/RtmDetGraph.cpp
    model-interface/rtmdet/RtmDetMasks.cpp
    model-interface/rtmdet/RtmDetModel.cpp)
if (VISION_WORLDGROUND3D)
    target_sources(fabric-vision PRIVATE
        model-interface/worldground3d/WorldGround3DBackbone.cpp
        model-interface/worldground3d/WorldGround3DCanvas.cpp
        model-interface/worldground3d/WorldGround3DConfig.cpp
        model-interface/worldground3d/WorldGround3DDecode.cpp
        model-interface/worldground3d/WorldGround3DHead.cpp
        model-interface/worldground3d/WorldGround3DHeadGraph.cpp
        model-interface/worldground3d/WorldGround3DModel.cpp
        model-interface/worldground3d/WorldGround3DQuery.cpp)
    target_compile_definitions(fabric-vision PRIVATE VISION_WORLDGROUND3D)
    target_link_libraries(fabric-vision PRIVATE llama-common mtmd)
endif()
target_compile_features(fabric-vision PUBLIC cxx_std_20)
target_include_directories(fabric-vision PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(fabric-vision SYSTEM PRIVATE "${VISION_STB_INCLUDE_DIR}")
target_link_libraries(fabric-vision PUBLIC ggml)
set_target_properties(fabric-vision PROPERTIES POSITION_INDEPENDENT_CODE ON)

if (VISION_BUILD_TESTS)
    find_package(GTest CONFIG REQUIRED)
    add_executable(test-vision
        test/unit/backend_env.cpp
        test/unit/bridgedepth_test.cpp
        test/unit/classification_model_test.cpp
        test/unit/cleanpose_test.cpp
        test/unit/fit_test.cpp
        test/unit/footprint_test.cpp
        test/unit/megaloc_test.cpp
        test/unit/mobilenet_gguf_test.cpp
        test/unit/preprocessor_test.cpp
        test/unit/rtmdet_masks_test.cpp)
    if (VISION_WORLDGROUND3D)
        target_sources(test-vision PRIVATE
            test/unit/worldground3d_test.cpp
            test/unit/worldground3d_decode_test.cpp
            test/unit/worldground3d_detect_test.cpp
            test/unit/worldground3d_head_test.cpp
            test/unit/worldground3d_input_test.cpp)
        target_include_directories(test-vision SYSTEM PRIVATE "${VISION_STB_INCLUDE_DIR}")
        target_link_libraries(test-vision PRIVATE mtmd)
    endif()
    target_compile_definitions(test-vision PRIVATE
        QVAC_VISION_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        QVAC_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/fixtures")
    target_link_libraries(test-vision PRIVATE fabric-vision GTest::gtest_main)
    if (GGML_BACKEND_DL)
        foreach (backend IN LISTS GGML_AVAILABLE_BACKENDS)
            if (backend MATCHES "^ggml-cpu($|-)" AND TARGET "${backend}")
                add_dependencies(test-vision "${backend}")
            endif()
        endforeach()
    endif()
    if (VISION_WORLDGROUND3D)
        # The full bundle can take over 13 minutes on CPU.
        set(reference_tests "WorldGround3D*Reference.*:WorldGround3DFit.*:WorldGround3DModelTest.LoadsTheBundle")
        add_test(NAME test-vision COMMAND test-vision "--gtest_filter=-${reference_tests}")
        add_test(NAME test-vision-worldground3d COMMAND test-vision "--gtest_filter=${reference_tests}")
        set_tests_properties(test-vision-worldground3d PROPERTIES TIMEOUT 1800)
    else()
        add_test(NAME test-vision COMMAND test-vision)
    endif()
    set_tests_properties(test-vision PROPERTIES TIMEOUT 600)
endif()

if (VISION_BUILD_FUZZING)
    if (NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "VISION_BUILD_FUZZING requires Clang with libFuzzer")
    endif()
    # Instrument the decoder itself without imposing libFuzzer on library users.
    add_executable(vision-preprocess-fuzz
        test/fuzz/preprocess_fuzz.cpp
        model-interface/ImagePreprocessor.cpp)
    target_compile_features(vision-preprocess-fuzz PRIVATE cxx_std_20)
    target_include_directories(vision-preprocess-fuzz PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(vision-preprocess-fuzz SYSTEM PRIVATE "${VISION_STB_INCLUDE_DIR}")
    target_compile_options(vision-preprocess-fuzz PRIVATE -fsanitize=fuzzer,address -fno-omit-frame-pointer)
    target_link_options(vision-preprocess-fuzz PRIVATE -fsanitize=fuzzer,address)
endif()

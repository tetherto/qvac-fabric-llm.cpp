cmake_minimum_required(VERSION 3.21)
project(llama-tts-ios LANGUAGES C CXX OBJCXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    message(FATAL_ERROR "Configure with -DCMAKE_SYSTEM_NAME=iOS")
endif()

set(LLAMA_TTS_IOS_TEAM "" CACHE STRING "Apple development team for app signing")
set(LLAMA_TTS_IOS_BUNDLE_ID "io.qvac.llama-tts-bench" CACHE STRING "iOS benchmark app bundle identifier")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
set(GGML_NATIVE OFF CACHE BOOL "")
set(GGML_OPENMP OFF CACHE BOOL "")
set(GGML_METAL ON CACHE BOOL "")
set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "")
set(GGML_METAL_TARGET_OS ios CACHE STRING "")
set(LLAMA_OPENSSL OFF CACHE BOOL "")
set(LLAMA_BUILD_COMMON ON CACHE BOOL "")
set(LLAMA_BUILD_MTMD ON CACHE BOOL "")

get_filename_component(LLAMA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
add_subdirectory("${LLAMA_ROOT}" llama)

set(cli_source "${LLAMA_ROOT}/tools/tts/tts.cpp")
set_source_files_properties("${cli_source}" PROPERTIES COMPILE_DEFINITIONS "main=llama_tts_main")
add_executable(llama-tts-ios MACOSX_BUNDLE main.mm "${cli_source}")
target_compile_features(llama-tts-ios PRIVATE cxx_std_17)
target_compile_options(llama-tts-ios PRIVATE "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
target_link_libraries(llama-tts-ios PRIVATE llama llama-common mtmd "-framework UIKit" "-framework Foundation")
set_target_properties(llama-tts-ios PROPERTIES
    MACOSX_BUNDLE_GUI_IDENTIFIER "${LLAMA_TTS_IOS_BUNDLE_ID}"
    MACOSX_BUNDLE_BUNDLE_NAME "llama-tts-ios"
    MACOSX_BUNDLE_BUNDLE_VERSION 1
    MACOSX_BUNDLE_SHORT_VERSION_STRING 1.0
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist.in"
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${LLAMA_TTS_IOS_BUNDLE_ID}"
    XCODE_ATTRIBUTE_DEVELOPMENT_TEAM "${LLAMA_TTS_IOS_TEAM}"
    XCODE_ATTRIBUTE_CODE_SIGN_STYLE Automatic
    XCODE_ATTRIBUTE_TARGETED_DEVICE_FAMILY "1,2")

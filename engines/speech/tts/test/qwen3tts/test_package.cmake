file(MAKE_DIRECTORY "${test_dir}/packages")
file(COPY "${tts_config}" DESTINATION "${test_dir}/packages")
file(WRITE "${test_dir}/packages/tts-cppTargets.cmake" [=[
add_library(tts-cpp::tts-cpp INTERFACE IMPORTED)
]=])
file(WRITE "${test_dir}/packages/ggmlConfig.cmake" "set(ggml_FOUND TRUE)\n")
file(WRITE "${test_dir}/FindThreads.cmake" "set(Threads_FOUND TRUE)\n")
file(WRITE "${test_dir}/FindOpenMP.cmake" "set(OpenMP_FOUND TRUE)\n")
file(WRITE "${test_dir}/packages/llamaConfig.cmake" [=[
add_library(llama::mtmd INTERFACE IMPORTED)
if(compatible_mtmd)
    set_property(TARGET llama::mtmd PROPERTY LLAMA_MTMD_QWEN3TTS_ABI 2)
else()
    set_property(TARGET llama::mtmd PROPERTY LLAMA_MTMD_QWEN3TTS_ABI 1)
endif()
]=])
file(WRITE "${test_dir}/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.16)
project(tts_package_consumer NONE)
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}")
list(PREPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/packages")
find_package(tts-cpp CONFIG REQUIRED COMPONENTS qwen3tts)
add_library(consumer INTERFACE)
target_link_libraries(consumer INTERFACE tts-cpp::tts-cpp)
]=])

foreach(compatible IN ITEMS ON OFF)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -S "${test_dir}" -B "${test_dir}/build-${compatible}"
                "-Dcompatible_mtmd=${compatible}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(compatible AND NOT result EQUAL 0)
        message(FATAL_ERROR "Compatible MTMD package was rejected:\n${output}\n${error}")
    endif()
    if(NOT compatible AND (result EQUAL 0 OR NOT error MATCHES "requires Fabric libmtmd with Qwen3-TTS ABI 2"))
        message(FATAL_ERROR "Expected rejection of the older MTMD package:\n${output}\n${error}")
    endif()
endforeach()

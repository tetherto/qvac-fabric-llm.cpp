include(FetchContent)

# Forward source and CUTLASS at the revisions used by PyTorch 2.11 for the
# profiled 128x64 attention tile. Neither project needs to be built separately.
FetchContent_Declare(ggml_spark_flash
    URL https://codeload.github.com/Dao-AILab/flash-attention/legacy.tar.gz/e2743ab5b3803bb672b16437ba98a3b1d4576c50
    URL_HASH SHA256=dfbbab15a9d86f7eb1b9ffa2bc704f2d6a1d661914ffa4528fc134c5ff75c65d
    SOURCE_SUBDIR ggml-unused)
FetchContent_Declare(ggml_spark_cutlass
    URL https://codeload.github.com/NVIDIA/cutlass/legacy.tar.gz/0d2b201e8c1c4a03efa6e9c468161916e2334725
    URL_HASH SHA256=fc533f7a465f1a86fd6ca13c5e268a9d04fe3f313ca7d0bf8e77e72552af2a1b
    SOURCE_SUBDIR ggml-unused)
FetchContent_MakeAvailable(ggml_spark_flash ggml_spark_cutlass)

target_sources(ggml-cuda PRIVATE spark-flash/fattn.cu)
target_compile_definitions(ggml-cuda PRIVATE GGML_CUDA_H3_FLASH_ATTN)
set_property(SOURCE spark-flash/fattn.cu APPEND PROPERTY COMPILE_OPTIONS --expt-relaxed-constexpr)
set_property(SOURCE spark-flash/fattn.cu APPEND PROPERTY INCLUDE_DIRECTORIES
    "${CMAKE_CURRENT_LIST_DIR}/inference-headers"
    "${ggml_spark_flash_SOURCE_DIR}/csrc/flash_attn/src"
    "${ggml_spark_cutlass_SOURCE_DIR}/include")

# The Spark container packages the build output directly.
configure_file("${ggml_spark_flash_SOURCE_DIR}/LICENSE"
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/flash-attention.txt" COPYONLY)
configure_file("${ggml_spark_cutlass_SOURCE_DIR}/LICENSE.txt"
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/cutlass-spark.txt" COPYONLY)
install(FILES "${ggml_spark_flash_SOURCE_DIR}/LICENSE"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/ggml" RENAME flash-attention.txt)
install(FILES "${ggml_spark_cutlass_SOURCE_DIR}/LICENSE.txt"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/ggml" RENAME cutlass-spark.txt)

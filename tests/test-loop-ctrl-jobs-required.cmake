set(ENV{GGML_TEST_REQUIRE_LOOP_CTRL_TILED_NORM_JOBS} 1)
execute_process(COMMAND "${TEST_EXE}" test -b CPU -o LOOP_CTRL_TILED_NORM_JOBS -p "jobs=2,T=64,cur_view=0" --output csv
                RESULT_VARIABLE status OUTPUT_VARIABLE csv)
if(NOT status STREQUAL "1" OR NOT csv MATCHES "required LOOP_CTRL_TILED_NORM_JOBS route unavailable")
    message(FATAL_ERROR "Expected a missing required jobs route, got exit ${status}: ${csv}")
endif()
message(STATUS "CPU rejected the required LOOP_CTRL_TILED_NORM_JOBS route")

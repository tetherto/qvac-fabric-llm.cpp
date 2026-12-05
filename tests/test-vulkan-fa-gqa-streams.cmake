cmake_minimum_required(VERSION 3.14)

if(NOT TEST_EXE OR NOT NB OR NOT SKIP_MARKER)
    message(FATAL_ERROR "Specify TEST_EXE, NB and SKIP_MARKER")
endif()

# Check stdout and stderr independently: the result and canary can arrive in either order.
execute_process(COMMAND "${TEST_EXE}" -b Vulkan0 -o FLASH_ATTN_EXT -p "gqa_merge_streams_nb=${NB}$"
                RESULT_VARIABLE status OUTPUT_VARIABLE results ERROR_VARIABLE diagnostics)
set(passed "(^|\n)  1/1 tests passed(\r?\n|$)")

if(diagnostics MATCHES "error: no device named 'Vulkan0'")
    message(FATAL_ERROR "${SKIP_MARKER}: no Vulkan0")
endif()

# the GQA merge is a cm1 dispatch: a device without cm1 flash attention passes the case on another path
if(status STREQUAL "0" AND results MATCHES "${passed}" AND diagnostics MATCHES "\\[FA-GQA\\] tokens=${NB} gqa=3 [^\n]* pack=not_cm1(\r?\n|$)")
    message(FATAL_ERROR "${SKIP_MARKER}: no cm1 flash attention on the device")
endif()

if(NB STREQUAL "2")
    set(decision "merged=0 T=1 [^\n]* pack=short_tile(\r?\n|$)")
    if(diagnostics MATCHES " merged=1 ")
        message(FATAL_ERROR "Unexpected merged dispatch for nb=2:\n${diagnostics}")
    endif()
else()
    set(decision "merged=1 ")
endif()

set(canary "\\[FA-GQA\\] tokens=${NB} gqa=3 ${decision}")
if(NOT status STREQUAL "0" OR NOT results MATCHES "${passed}" OR NOT diagnostics MATCHES "${canary}")
    message(FATAL_ERROR "nb=${NB}: expected exit 0, 1/1 tests passed and ${canary}; got exit ${status}\n${results}\n${diagnostics}")
endif()

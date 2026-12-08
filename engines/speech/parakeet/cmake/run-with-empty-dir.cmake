# Runs a test command from an empty directory it owns:
#
#   cmake -DEMPTY_DIR=<dir> -DEMPTY_ROOT=<root> -P run-with-empty-dir.cmake -- <command> [args...]
#
# Removes EMPTY_DIR, which must lie strictly inside EMPTY_ROOT (a test's own
# cache under the build tree), then runs the command with its arguments as
# given (no shell) and exits with a failure when the command fails.

foreach (_var EMPTY_DIR EMPTY_ROOT)
    if (NOT DEFINED ${_var} OR "${${_var}}" STREQUAL "")
        message(FATAL_ERROR "run-with-empty-dir: ${_var} is not set")
    endif()
endforeach()

cmake_path(ABSOLUTE_PATH EMPTY_DIR NORMALIZE OUTPUT_VARIABLE _dir)
cmake_path(ABSOLUTE_PATH EMPTY_ROOT NORMALIZE OUTPUT_VARIABLE _root)
string(REGEX REPLACE "/+$" "" _root "${_root}")
string(REGEX REPLACE "/+$" "" _dir "${_dir}")
string(LENGTH "${_root}/" _prefix_len)
string(SUBSTRING "${_dir}/" 0 ${_prefix_len} _dir_prefix)
if (_root STREQUAL "" OR _dir STREQUAL _root OR NOT _dir_prefix STREQUAL "${_root}/")
    message(FATAL_ERROR "run-with-empty-dir: '${EMPTY_DIR}' is not inside '${EMPTY_ROOT}'")
endif()
file(REMOVE_RECURSE "${_dir}")

set(_command "")
set(_after_separator FALSE)
math(EXPR _last "${CMAKE_ARGC} - 1")
foreach (_i RANGE 1 ${_last})
    if (_after_separator)
        list(APPEND _command "${CMAKE_ARGV${_i}}")
    elseif ("${CMAKE_ARGV${_i}}" STREQUAL "--")
        set(_after_separator TRUE)
    endif()
endforeach()
if (NOT _command)
    message(FATAL_ERROR "run-with-empty-dir: no command after --")
endif()

execute_process(COMMAND ${_command} RESULT_VARIABLE _rc)
if (NOT _rc EQUAL 0)
    message(FATAL_ERROR "run-with-empty-dir: the command exited with ${_rc}")
endif()

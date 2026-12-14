# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# tools

if (EMSCRIPTEN)
    add_subdirectory(llama-bench)
    # Model graph construction exceeds Emscripten's default 64 KiB stack.
    target_link_options(llama-bench PRIVATE
        "SHELL:-s EXPORTED_RUNTIME_METHODS=FS,callMain"
        "SHELL:-s EXIT_RUNTIME=1"
        "SHELL:-s STACK_SIZE=8388608")
else()
    add_subdirectory(batched-bench)
    add_subdirectory(vector-index-bench)
    add_subdirectory(gguf-split)
    add_subdirectory(imatrix)
    add_subdirectory(llama-bench)
    add_subdirectory(completion)
    add_subdirectory(perplexity)
    add_subdirectory(quantize)
    if (LLAMA_BUILD_SERVER AND LLAMA_MTMD)
        add_subdirectory(ui)
        add_subdirectory(cli)
        add_subdirectory(server)
    endif()
    add_subdirectory(tokenize)
    if (LLAMA_BUILD_TESTS)
        # checks against a model, run by hand: not ctest tests
        add_subdirectory(tree-check)
    endif()
    add_subdirectory(laya)
    add_subdirectory(tts)
    if (LLAMA_MTMD)
        add_subdirectory(mtmd)
    endif()
    if (GGML_RPC)
        add_subdirectory(rpc)
    endif()
    if (LLAMA_CONNECT)
        add_subdirectory(connect)
    endif()
    if (NOT GGML_BACKEND_DL AND GGML_CPU)
        # these tools use backends directly (no dynamic loading) and depend on CPU backend symbols
        add_subdirectory(cvector-generator)
        add_subdirectory(export-lora)
    endif()
    add_subdirectory(fit-params)
    if (GGML_METAL)
        add_subdirectory(tuning)
    endif()
    add_subdirectory(results)
endif()

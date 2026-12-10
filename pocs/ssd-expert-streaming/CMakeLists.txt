find_package(Threads REQUIRED)

add_executable(qwen-chat qwen_chat.cpp)
target_link_libraries(qwen-chat PRIVATE llama Threads::Threads)
target_compile_features(qwen-chat PRIVATE cxx_std_20)

if (BUILD_TESTING)
    add_executable(test-ssd-expert-streaming test_native_expert_stream.cpp)
    target_link_libraries(test-ssd-expert-streaming PRIVATE Threads::Threads)
    target_compile_features(test-ssd-expert-streaming PRIVATE cxx_std_20)
    add_test(NAME test-ssd-expert-streaming
             COMMAND test-ssd-expert-streaming
                     ${CMAKE_CURRENT_BINARY_DIR}/stream-fixture.bin
                     ${CMAKE_CURRENT_BINARY_DIR}/packed-fixture.bin)

    add_executable(test-qwen-chat-terminal test_qwen_chat_terminal.cpp)
    target_compile_features(test-qwen-chat-terminal PRIVATE cxx_std_20)
    add_test(NAME test-qwen-chat-terminal COMMAND test-qwen-chat-terminal)
endif()

add_executable(cynrc-bench
    main.cpp
    "${PROJECT_SOURCE_DIR}/tests/vulkan/vk_test_harness.cpp"
)

target_include_directories(cynrc-bench
    PRIVATE
        "${PROJECT_SOURCE_DIR}/tests/vulkan"
)

target_link_libraries(cynrc-bench
    PRIVATE
        cynrc::vk
        cynnl::vk_headless
)

cynrc_configure_target(cynrc-bench)

add_executable(cynrc-tests-vulkan
    main.cpp
    vk_test_harness.cpp
    test_gpu_parity.cpp
    test_cornell_gpu.cpp
)

target_link_libraries(cynrc-tests-vulkan
    PRIVATE
        cynrc::vk
        doctest::doctest
)

cynrc_configure_target(cynrc-tests-vulkan)
add_test(NAME cynrc-tests-vulkan COMMAND cynrc-tests-vulkan)

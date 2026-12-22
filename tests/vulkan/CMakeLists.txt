# Test kernels: host shaders that reach CyNRC through NrcDeviceData's device address. The CoopVec twin is
# built like Cyveyl's CYVEYL_COOPVEC variant (spirv_1_6, spvCooperativeVectorNV, scalar layout).
set(CYNRC_TEST_SHADER_DIR "${CMAKE_CURRENT_BINARY_DIR}/test_shaders")
set(CYNRC_TEST_SHADER_DEPS ${CYNRC_PUBLIC_SLANG_DEPS})
cynnl_add_slang_shader(
    NAME cynrc_test_device_data_eval
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/device_data_eval.slang"
    ENTRY mainDeviceDataEval
    STAGE compute
    PROFILE spirv_1_5
    INCLUDE_DIRS "${CYNRC_PUBLIC_SLANG_DIR}"
    NAMESPACE cynrc::test::shaders
    OUTPUT_DIR "${CYNRC_TEST_SHADER_DIR}"
    OUTPUT_HEADER "${CYNRC_TEST_SHADER_DIR}/cynrc_test_device_data_eval_spv.hpp"
    DEPENDS ${CYNRC_TEST_SHADER_DEPS}
)
cynnl_add_slang_shader(
    NAME cynrc_test_device_data_eval_coopvec
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/device_data_eval.slang"
    ENTRY mainDeviceDataEval
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeVectorNV
    DEFINES CYNRC_COOPVEC=1
    EXTRA_ARGS -fvk-use-scalar-layout
    INCLUDE_DIRS "${CYNRC_PUBLIC_SLANG_DIR}"
    NAMESPACE cynrc::test::shaders
    OUTPUT_DIR "${CYNRC_TEST_SHADER_DIR}"
    OUTPUT_HEADER "${CYNRC_TEST_SHADER_DIR}/cynrc_test_device_data_eval_coopvec_spv.hpp"
    DEPENDS ${CYNRC_TEST_SHADER_DEPS}
)

add_executable(cynrc-tests-vulkan
    main.cpp
    vk_test_harness.cpp
    test_gpu_parity.cpp
    test_cornell_gpu.cpp
    test_command_order.cpp
    test_cynnl04.cpp
    test_raster_upsample.cpp
    test_scene_change.cpp
    test_session_limits.cpp
    "${CYNRC_TEST_SHADER_DIR}/cynrc_test_device_data_eval_spv.hpp"
    "${CYNRC_TEST_SHADER_DIR}/cynrc_test_device_data_eval_coopvec_spv.hpp"
)

target_include_directories(cynrc-tests-vulkan PRIVATE "${CYNRC_TEST_SHADER_DIR}")
# SpirvLibrary::loadDirectory reads the programs cynrc_vk's build left there.
target_compile_definitions(cynrc-tests-vulkan PRIVATE "CYNRC_TEST_SPIRV_DIR=\"${CYNRC_SPIRV_OUTPUT_DIR}\"")
add_dependencies(cynrc-tests-vulkan cynrc_spirv)

target_link_libraries(cynrc-tests-vulkan
    PRIVATE
        cynrc::cornell_vk
        cynnl::vk_headless
        doctest::doctest
)

cynrc_configure_target(cynrc-tests-vulkan)
# The device-address case runs in a process of its own. On llvmpipe (Mesa 25.2, the only Vulkan
# device of a Linux machine without a GPU) its kernel faults when it follows other workloads in the
# same process, although the block, the network and the SPIR-V are the ones it reads correctly on a
# fresh process and on NVIDIA; see RAPPORT-CyNNL-0.4.fr.md.
set(CYNRC_VK_ADDRESS_CASE "*by device address*")
add_test(NAME cynrc-tests-vulkan
         COMMAND cynrc-tests-vulkan "--test-case-exclude=${CYNRC_VK_ADDRESS_CASE}")
add_test(NAME cynrc-tests-vulkan-addresses
         COMMAND cynrc-tests-vulkan "--test-case=${CYNRC_VK_ADDRESS_CASE}")

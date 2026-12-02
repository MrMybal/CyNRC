include(SlangCompile)

set(CYNRC_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
file(MAKE_DIRECTORY "${CYNRC_SHADER_GEN_DIR}")

set(CYNRC_PUBLIC_SLANG_DEPS
    "${PROJECT_SOURCE_DIR}/shaders/public/cynrc.slang"
    "${CYNNL_PUBLIC_SHADERS_DIR}/cynnl.slang"
    "${CYNNL_PUBLIC_SHADERS_DIR}/cynnl_common.slang"
    "${CYNNL_PUBLIC_SHADERS_DIR}/cynnl_encodings.slang"
    "${CYNNL_PUBLIC_SHADERS_DIR}/cynnl_mlp_inline.slang"
)

set(CYNRC_COOPVEC_SLANG_DEPS
    ${CYNRC_PUBLIC_SLANG_DEPS}
    "${PROJECT_SOURCE_DIR}/shaders/public/cynrc_coopvec.slang"
    "${CYNNL_PUBLIC_SHADERS_DIR}/cynnl_coopvec.slang"
)

# ---------------------------------------------------------------------------
# Phase 2 Slang Compute Kernels -> Embedded SPIR-V C++20 headers
# ---------------------------------------------------------------------------
cynrc_add_slang_shader(
    NAME nrc_indirect_dispatch
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/indirect_dispatch.slang"
    ENTRY mainBuildIndirectDispatch
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
)

cynrc_add_slang_shader(
    NAME nrc_chunk_count
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/indirect_dispatch.slang"
    ENTRY mainBuildChunkCount
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
)

cynrc_add_slang_shader(
    NAME prepare_queries
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/prepare_queries.slang"
    ENTRY mainPrepareQueries
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS}
)

cynrc_add_slang_shader(
    NAME composite_queries
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/composite_queries.slang"
    ENTRY mainCompositeQueries
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS}
)

cynrc_add_slang_shader(
    NAME prepare_bootstrap
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/prepare_bootstrap.slang"
    ENTRY mainPrepareBootstrap
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS}
)

cynrc_add_slang_shader(
    NAME resolve_training
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/resolve_training.slang"
    ENTRY mainResolveTraining
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS}
)

cynrc_add_slang_shader(
    NAME prepare_train_batch
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/prepare_train_batch.slang"
    ENTRY mainPrepareTrainBatch
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS}
)

cynrc_add_slang_shader(
    NAME raster_gi_query
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/raster_gi_query.slang"
    ENTRY mainRasterGiQuery
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS}
)

cynrc_add_slang_shader(
    NAME raster_gi_upsample
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/raster_gi_upsample.slang"
    ENTRY mainRasterGiUpsample
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS}
)

cynrc_add_slang_shader(
    NAME inline_eval_fp16
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/inline_eval_fp16.slang"
    ENTRY mainInlineEvalFp16
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS}
)

cynrc_add_slang_shader(
    NAME inline_eval_coopvec
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/inline_eval_coopvec.slang"
    ENTRY mainInlineEvalCoopVec
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeVectorNV
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_COOPVEC_SLANG_DEPS}
)

# Phase 3: Analytical Dynamic Cornell Box Path Tracer & G-Buffer Compute Shaders
cynrc_add_slang_shader(
    NAME cornell_pathtrace_ref
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/cornell_pathtrace.slang"
    ENTRY mainCornellReference
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS} "${PROJECT_SOURCE_DIR}/shaders/kernels/cornell_common.slang"
)

cynrc_add_slang_shader(
    NAME cornell_pathtrace_nrc
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/cornell_pathtrace.slang"
    ENTRY mainCornellPathTraceNrc
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS} "${PROJECT_SOURCE_DIR}/shaders/kernels/cornell_common.slang"
)

cynrc_add_slang_shader(
    NAME cornell_gbuffer
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/cornell_gbuffer.slang"
    ENTRY mainCornellGBuffer
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
    DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS} "${PROJECT_SOURCE_DIR}/shaders/kernels/cornell_common.slang"
)

set(CYNRC_GENERATED_SHADER_HEADERS
    "${CYNRC_SHADER_GEN_DIR}/nrc_indirect_dispatch_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/nrc_chunk_count_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/prepare_queries_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/composite_queries_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/prepare_bootstrap_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/resolve_training_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/prepare_train_batch_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/raster_gi_query_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/raster_gi_upsample_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/inline_eval_fp16_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/inline_eval_coopvec_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/cornell_pathtrace_ref_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/cornell_pathtrace_nrc_spv.hpp"
    "${CYNRC_SHADER_GEN_DIR}/cornell_gbuffer_spv.hpp"
)

add_library(cynrc_vk STATIC
    session_vk.cpp
    cornell_renderer_vk.cpp
    ${CYNRC_GENERATED_SHADER_HEADERS}
)
add_library(cynrc::vk ALIAS cynrc_vk)

target_include_directories(cynrc_vk
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CYNRC_SHADER_GEN_DIR}"
)

target_link_libraries(cynrc_vk
    PUBLIC
        cynrc::core
        cynnl::vk
)

cynrc_configure_target(cynrc_vk)

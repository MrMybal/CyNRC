# CyNRC Slang kernels are compiled with CyNNL's cynnl_add_slang_shader() (pinned slangc, depfiles,
# CyNNL's public Slang modules on the include path) and embedded as cynrc::shaders::k<Name>Spv.

set(CYNRC_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
file(MAKE_DIRECTORY "${CYNRC_SHADER_GEN_DIR}")

# Every CyNRC kernel may import the public CyNRC modules and the shared Cornell helpers.
set(CYNNL_SLANG_INCLUDE_DIRS
    "${PROJECT_SOURCE_DIR}/shaders/public"
    "${PROJECT_SOURCE_DIR}/shaders/kernels"
)

set(CYNRC_PUBLIC_SLANG_DEPS
    "${PROJECT_SOURCE_DIR}/shaders/public/cynrc.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/cynrc_coopvec.slang"
)
set(CYNRC_CORNELL_SLANG_DEPS
    ${CYNRC_PUBLIC_SLANG_DEPS}
    "${PROJECT_SOURCE_DIR}/shaders/kernels/cornell_common.slang"
)

add_library(cynrc_vk STATIC
    session_vk.cpp
    cornell_renderer_vk.cpp
)
add_library(cynrc::vk ALIAS cynrc_vk)

# name | entry point | profile | capabilities | extra dependencies
function(cynrc_add_kernel NAME SOURCE ENTRY PROFILE)
    cmake_parse_arguments(ARG "" "" "CAPABILITIES;DEPENDS" ${ARGN})
    cynnl_add_slang_shader(
        NAME ${NAME}
        SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/${SOURCE}"
        ENTRY ${ENTRY}
        STAGE compute
        PROFILE ${PROFILE}
        CAPABILITIES ${ARG_CAPABILITIES}
        NAMESPACE cynrc::shaders
        OUTPUT_DIR "${CYNRC_SHADER_GEN_DIR}"
        DEPENDS ${ARG_DEPENDS}
        TARGET cynrc_vk
    )
endfunction()

cynrc_add_kernel(nrc_indirect_dispatch indirect_dispatch.slang  mainBuildIndirectDispatch spirv_1_5)
cynrc_add_kernel(prepare_queries       prepare_queries.slang    mainPrepareQueries    spirv_1_5 DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS})
cynrc_add_kernel(composite_queries     composite_queries.slang  mainCompositeQueries  spirv_1_5 DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS})
cynrc_add_kernel(prepare_bootstrap     prepare_bootstrap.slang  mainPrepareBootstrap  spirv_1_5 DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS})
cynrc_add_kernel(resolve_training      resolve_training.slang   mainResolveTraining   spirv_1_5 DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS})
cynrc_add_kernel(raster_gi_query       raster_gi_query.slang    mainRasterGiQuery     spirv_1_5 DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS})
cynrc_add_kernel(raster_gi_upsample    raster_gi_upsample.slang mainRasterGiUpsample  spirv_1_5 DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS})
cynrc_add_kernel(inline_eval_fp16      inline_eval_fp16.slang   mainInlineEvalFp16    spirv_1_5 DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS})
cynrc_add_kernel(inline_eval_coopvec   inline_eval_coopvec.slang mainInlineEvalCoopVec spirv_1_6
    CAPABILITIES spvCooperativeVectorNV DEPENDS ${CYNRC_PUBLIC_SLANG_DEPS})

# Analytical dynamic Cornell box path tracer & G-buffer
cynrc_add_kernel(cornell_pathtrace_ref cornell_pathtrace.slang  mainCornellReference    spirv_1_5 DEPENDS ${CYNRC_CORNELL_SLANG_DEPS})
cynrc_add_kernel(cornell_pathtrace_nrc cornell_pathtrace.slang  mainCornellPathTraceNrc spirv_1_5 DEPENDS ${CYNRC_CORNELL_SLANG_DEPS})
cynrc_add_kernel(cornell_gbuffer       cornell_gbuffer.slang    mainCornellGBuffer      spirv_1_5 DEPENDS ${CYNRC_CORNELL_SLANG_DEPS})

target_include_directories(cynrc_vk
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(cynrc_vk
    PUBLIC
        cynrc::core
        cynnl::vk
)

cynrc_configure_target(cynrc_vk)

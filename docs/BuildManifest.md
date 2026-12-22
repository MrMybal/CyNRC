# CyNRC build manifest

What an engine that compiles CyNRC's sources itself (Cyngine does: it does not read CyNRC's CMake)
needs to know. Kept up to date with every release; this one describes **CyNRC 0.2.0** on
**CyNNL 0.4.0**.

## Libraries and sources

| Library | Sources | Needs |
|---|---|---|
| `cynrc_core` | `src/core/config.cpp`, `math.cpp`, `cpu_session.cpp` | `cynnl_core`; C++20 standard library |
| `cynrc_vk` | `src/vk/session_vk.cpp`, `src/vk/shader_source.cpp` | `cynrc_core`, `cynnl_vk` (Vulkan headers and volk) |
| `cynrc_cornell` (tests, benchmarks, documentation images) | `src/core/cornell_scene.cpp` | `cynrc_core` |
| `cynrc_cornell_vk` (tests, benchmarks) | `src/vk/cornell_renderer_vk.cpp` + the generated `cynrc_cornell_spirv.hpp` | `cynrc_vk`, `cynrc_cornell` |

The runtime an engine ships is `cynrc_core` + `cynrc_vk`. The Cornell Box targets are the example
scene of the tests and benchmarks: keep them out of the runtime.

Include directory: `include/`; `src/vk/` is also a private include directory of `cynrc_vk`
(`programs.inc`). No header is generated for the runtime when the SPIR-V is not embedded
(see section 2).

Tests: `tests/cpu/*.cpp` (`cynrc-tests-cpu`, 12 cases, no GPU) and `tests/vulkan/*.cpp`
(`cynrc-tests-vulkan`, 17 cases; needs a Vulkan 1.3 device and `cynnl_vk_headless`). CTest runs it
as two entries: `cynrc-tests-vulkan` (16 cases) and `cynrc-tests-vulkan-addresses` (the
device-address case, in a process of its own: on llvmpipe its kernel faults after other workloads in
the same process). The Vulkan suite also compiles two test programs (section 3). Benchmarks: `bench/` (optional, Vulkan).

## 1. Files compiled with options of their own

None. No SIMD kernel, no C source, nothing excluded per platform.

## 2. Definitions

| Definition | Where | Value |
|---|---|---|
| `CYNRC_EMBEDDED_SPIRV` | `src/vk/shader_source.cpp` only | `0` (default when undefined): the host gives the SPIR-V (section 3). `1`: CyNRC's CMake embeds every program of `programs.inc` (generated `<name>_spv.hpp` headers and `cynrc_builtin_spirv.hpp`, not needed by the engine) |
| `NOMINMAX`, `_CRT_SECURE_NO_WARNINGS` | Windows, CyNRC's own sources, tests and benchmarks | always (private) |
| `CYNRC_TEST_SPIRV_DIR` | `cynrc-tests-vulkan` and `cynrc-bench` only | the folder of the built SPIR-V (`"…"`), read by `SpirvLibrary::loadDirectory` |
| `VK_NO_PROTOTYPES` | public, from `cynnl_vk` | always |
| `CYNGINE_BUILD_<TIER>`, `CYNGINE_ASSERTS`, `NDEBUG` | set by the engine | CyNRC reads none of them; `assert` follows `NDEBUG` |

CyNRC has no trace macro: `CYINSIGHTLIB_ENABLED` changes nothing. No `#pragma warning` (MSVC), no
third-party include in a public header of its own.

## 3. Shader programs

Compiled at build time by `slangc` 2026.23.1; nothing is compiled at run time. The list lives in
`src/vk/programs.inc` (`cynrc::vk::spirvPrograms()` gives it at run time). Every program is a compute
program:

```
slangc shaders/kernels/<source> -target spirv -stage compute -entry <entry point>
       -profile <profile> [-capability <c>]... [-D<define>]...
       -fvk-use-entrypoint-name -emit-spirv-directly -O2
       -I shaders/public -I shaders/kernels -I <CyNNL>/shaders/public -o <name>.spv
```

| SPIR-V | Source (`shaders/kernels/`) | Entry point | Profile | Options | Storage buffers / push constants |
|---|---|---|---|---|---|
| `cynrc_indirect_dispatch.spv` | `indirect_dispatch.slang` | `mainBuildIndirectDispatch` | `spirv_1_5` | — | 2 / 20 B |
| `cynrc_prepare_queries.spv` | `prepare_queries.slang` | `mainPrepareQueries` | `spirv_1_5` | — | 3 / 64 B |
| `cynrc_composite_queries.spv` | `composite_queries.slang` | `mainCompositeQueries` | `spirv_1_5` | — | 4 / 64 B |
| `cynrc_prepare_bootstrap.spv` | `prepare_bootstrap.slang` | `mainPrepareBootstrap` | `spirv_1_5` | — | 8 / 64 B |
| `cynrc_resolve_training.spv` | `resolve_training.slang` | `mainResolveTraining` | `spirv_1_5` | — | 9 / 64 B |
| `cynrc_blend_ema.spv` | `blend_ema.slang` | `mainBlendEma` | `spirv_1_5` | — | 3 / 8 B |
| `cynrc_raster_gi_query.spv` | `raster_gi_query.slang` | `mainRasterGiQuery` | `spirv_1_5` | — | 7 / 80 B |
| `cynrc_raster_gi_upsample.spv` | `raster_gi_upsample.slang` | `mainRasterGiUpsample` | `spirv_1_5` | — | 6 / 80 B |
| `cynrc_inline_eval.spv` | `inline_eval.slang` | `mainInlineEval` | `spirv_1_5` | — | 11 / 64 B |
| `cynrc_inline_eval_coopvec.spv` | `inline_eval.slang` | `mainInlineEval` | `spirv_1_6` | `-capability spvCooperativeVectorNV` `-DCYNRC_COOPVEC=1` | 11 / 64 B |

Every name starts with `cynrc_`, so one engine-wide `cynnl::vk::IShaderBinarySource` can serve
CyNNL's programs and CyNRC's. Where `VkNrcSession::create` looks for a program, in order:
`VkNrcCreateInfo::shaderSource`, then the context's `ExternalVkContext::shaderSource`, then the
embedded copy (only with `CYNRC_EMBEDDED_SPIRV=1`). `cynrc::vk::SpirvLibrary` reads them from a
folder (`loadDirectory(dir, /*requireAll=*/true)`, `<dir>/<name>.spv`) or from memory (`add`,
`addBytes`). A missing required program makes `VkNrcSession::create` fail;
`cynrc_inline_eval_coopvec` is optional (without it, or without CoopVec on the device, the CoopVec
inline path is off). The words are copied into the pipelines during `create`.

`cynrc_inline_eval_coopvec` is large (about 7.3 MB of SPIR-V, the `cynnl_inline_eval_coopvec`
evaluator unrolled). With a cold driver cache, the NVIDIA driver takes several minutes to build its
pipeline and several GB of memory while doing so; with a cache hit it is immediate. Give
`VkNrcCreateInfo::pipelineCache` (or `ExternalVkContext::pipelineCache`) a cache the engine keeps
between runs, and create sessions during loading. An engine that never uses
`recordInlineEval(…, preferCoopVec=true)` may leave the program out.

### Test programs (`cynrc-tests-vulkan` only)

Host shaders that reach CyNRC only through the `NrcDeviceData` block's address, built twice from one
source as Cyveyl builds its path tracers:

| SPIR-V | Source | Entry point | Profile | Options |
|---|---|---|---|---|
| `cynrc_test_device_data_eval.spv` | `tests/vulkan/shaders/device_data_eval.slang` | `mainDeviceDataEval` | `spirv_1_5` | — |
| `cynrc_test_device_data_eval_coopvec.spv` | `tests/vulkan/shaders/device_data_eval.slang` | `mainDeviceDataEval` | `spirv_1_6` | `-capability spvCooperativeVectorNV` `-DCYNRC_COOPVEC=1` `-fvk-use-scalar-layout` |

Include directories: `shaders/public`, `<CyNNL>/shaders/public`. Two storage buffers, 16 bytes of
push constants (the block's address, a count and a mode). They are embedded in the test executable.

### Cornell Box programs (`cynrc_cornell_vk` only, always embedded)

| SPIR-V | Source (`shaders/kernels/`) | Entry point | Profile |
|---|---|---|---|
| `cynrc_cornell_pathtrace_ref.spv` | `cornell_pathtrace.slang` | `mainCornellReference` | `spirv_1_5` |
| `cynrc_cornell_pathtrace_nrc.spv` | `cornell_pathtrace.slang` | `mainCornellPathTraceNrc` | `spirv_1_5` |
| `cynrc_cornell_gbuffer.spv` | `cornell_gbuffer.slang` | `mainCornellGBuffer` | `spirv_1_5` |

### Public modules (imported by host shaders)

`shaders/public/`: `cynrc` and `cynrc_coopvec`. Add the folder and CyNNL's `shaders/public` to the
host's `-I`. They compile when imported with Cyveyl's options
(`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`); they declare no global
binding (every buffer is a parameter or a device address). `cynrc_coopvec` needs
`-capability spvCooperativeVectorNV`. Both offer the same call:

```slang
float3 rad = cynrcEvalInline(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo,
                             space, desc, network); // network: CynnlInlineBuffers or CynnlInlineAddresses
```

A host shader built twice, with and without `import cynrc_coopvec;` (Cyveyl: `CYVEYL_COOPVEC=1`),
needs no other change. The device-address helpers (`cynrcLoadDeviceData`, `cynrcAppendQueryAt`,
`cynrcReserveTrainVerticesAt`, `cynrcWriteTrainVertexAt`, `cynrcAppendTrainRecordAt`) need
`VkNrcCreateInfo::deviceAddressBuffers` and the device features `bufferDeviceAddress` and
`shaderInt64`.

## 4. System libraries

| Platform | Libraries |
|---|---|
| Windows | none of its own (volk, through CyNNL, loads `vulkan-1.dll` at run time) |
| Linux | none of its own; CyNNL's `pthread` and `dl` |

## 5. Dependencies

| Library | Version | How |
|---|---|---|
| CyNNL | **0.4.0** or later 0.x (`find_package(CyNNL 0.4)`, or the sibling checkout `../CyNNL` through `CYNNL_DIR`) | `cynnl_core`, `cynnl_vk`, its Slang modules, its `IShaderBinarySource`; `cynnl_vk_headless` for the tests and benchmarks only |

Third-party code, in `third_party/` with its licence (see `third_party/README.md`): doctest 2.4.11
(tests only). Vulkan-Headers and volk come from CyNNL. Configuring downloads nothing
(`FETCHCONTENT_FULLY_DISCONNECTED=ON` works; give `CYNNL_SLANGC_PATH` the pinned slangc).

## 6. Unity (grouped) builds

Supported: `cynrc_core` and `cynrc_vk` build with `CMAKE_UNITY_BUILD=ON`. No source needs to stay
alone.

## Engine conditions (what the code follows)

- **Threads**: CyNRC creates none. The CPU session uses CyNNL's CPU path, which follows
  `cynnl::setParallelExecutor`.
- **Memory**: nothing is kept after the last CyNRC object is destroyed (no singleton, no static
  container). The long-lived CPU memory of `VkNrcSession` and `SpirvLibrary` goes through
  `cynnl::setHostAllocator`; Vulkan objects use `ExternalVkContext::allocationCallbacks` (through
  CyNNL). GPU memory per session: `VkNrcSession::allocatedDeviceMemoryBytes()`; per context:
  `VkContext::deviceMemoryStats()`.
- **One context**: `VkNrcSession::create` takes the host's `cynnl::vk::VkContext`, the one every
  CyNNL-based library shares; CyNRC never creates a Vulkan instance or device.
- **No submission, no wait** in the per-frame path: `recordBeginFrame`, `recordResolveQueries`,
  `recordTrain`, `recordInlineEval`, `recordRasterGi`, `recordResetCache`,
  `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`,
  `recordTrainStateReadback`, `recordLossReadback` only record. The forms that take a `VkQueue`
  (`uploadFromCpu`, `downloadToCpu`, `resetCache`, `read…`) are for tools and tests.
- **Determinism**: `setWeightsFrozen(true)` (inference only: `recordTrain` records nothing but its
  timestamps) and `recordResetCache(cmd, staging, seed)` (the weights of a fresh session with that
  seed). `VkNrcCreateInfo::deterministicTraining` asks CyNNL for ordered reductions.
- **Units**: CyNRC has none of its own. Positions, the scene box (`NrcConfig::aabbMin/aabbMax`,
  `NrcSpaceParams`) and distances share the host's frame and unit. Cyveyl gives camera-relative
  centimetres: give the box in that frame each frame (`setSpaceParams` before `recordBeginFrame`).

## Checking a build with the engine's toolchain

`python scripts/validate_cyngine.py` builds and tests the four tiers (Debug, Development, Test,
Shipping) with the engine's Clang 23.1.7, CMake 4.5.1, Ninja and slangc 2026.23.1
(`Cyngine/Build/Toolchains`, `~/.cyngine/toolchains` on Linux) and its toolchain file
(`Cyngine/Engine/Intermediate/Build/CyngineServer/<Win64|Linux64>/Development/Generated/`), with
the engine's options (`CYNRC_CYNGINE_TIER` sets `CYNRC_CYNGINE_STRICT` and CyNNL's
`CYNNL_CYNGINE_STRICT`: `/W4 /WX`, `/utf-8 /EHsc /Zi`, `-ffp-contract=off -fno-fast-math`, `/MD`,
`_ITERATOR_DEBUG_LEVEL=0`, position-independent code; `-Wall -Wextra -Wpedantic -Werror`,
`-fuse-ld=lld`, static libstdc++ on Linux). The Vulkan suite runs twice per tier: as the device
allows, and on the forced common path (`CYNRC_VK_FORCE_COMMON=1`). `--no-embed` builds with
`CYNRC_EMBED_SPIRV=OFF` (the tests then load the programs from the build's folder); `--wsl` runs the
same on Linux from Windows.

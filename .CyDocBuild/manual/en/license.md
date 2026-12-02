---
id: license
title: Licenses and references
description: CyNRC licensing, component scope and radiance-caching references.
section: About
order: 30
revision: 1
---

## CyNRC license {#license}

CyNRC is licensed under MIT. The complete text is supplied in the repository’s `LICENSE` file. Keep its copyright and permission notice when redistributing the software.

## Components {#components}

| Component / source | License / terms | Scope |
| --- | --- | --- |
| [CyNNL](https://github.com/MrMybal/CyNNL) | MIT | Neural encodings, networks, CPU and optional GPU runtime |
| [doctest](https://github.com/doctest/doctest/tree/v2.4.11) | MIT | Tests only |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | MIT | Optional Vulkan loader |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | Apache-2.0 OR MIT for most headers; preserve per-file terms and repository notices | Optional Vulkan headers |
| [Slang](https://github.com/shader-slang/slang) | Apache-2.0 WITH LLVM-exception; additional bundled third-party notices | Build-time shader compiler |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | MIT | Generated manual and its authoring tools |
| [marked](https://github.com/markedjs/marked) | MIT | Documentation generation |
| [Prism](https://github.com/PrismJS/prism) | MIT | Build-time syntax highlighting |
| [esbuild](https://github.com/evanw/esbuild) | MIT | Documentation bundling |

The generated manual carries reader/tool notices under `DocData/notices/`. The source repository also includes `THIRD_PARTY_NOTICES.md` and the relevant texts under `licenses/`. This index does not replace full notices in dependency distributions. No Slang compiler, Vulkan driver or CyNNL runtime binary is redistributed by this source snapshot. Preserve the compiler’s own bundled notices if you redistribute its package separately.

## References {#references}

- [Real-time Neural Radiance Caching for Path Tracing](https://research.nvidia.com/publication/2021-06_real-time-neural-radiance-caching-path-tracing), Müller et al., SIGGRAPH 2021 — research background for radiance caching and path spread.
- [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) — background for unbounded-scene contraction.
- [CyNRC repository](https://github.com/MrMybal/CyNRC) and [issue tracker](https://github.com/MrMybal/CyNRC/issues).

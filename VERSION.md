# CyNRC 0.1.0

Source distribution. This version identifies the C++ library in `CMakeLists.txt`; the documentation reader is a separate component, **CyDoc 0.2.0**. No prebuilt SDK or standalone application release is supplied with this snapshot.

## Included

- CPU cache sessions and matching C++/Slang data layouts and math helpers.
- Vulkan wavefront query resolution, inline FP16/cooperative-vector queries and raster GI with bilateral reconstruction.
- Online suffix training, bootstrap, reflectance factorization, Adam and EMA through CyNNL.
- Ultra, Balanced and Lite configurations, a Cornell Box example and GPU benchmarks.
- Complete English/French READMEs and an offline bilingual manual.

## Current limitations

- CyNNL 0.3.0 or later is required, as a sibling source checkout (default) or an installed package (`CYNRC_USE_INSTALLED_CYNNL=ON`). CyNRC itself does not yet provide an install/export package.
- Vulkan paths depend on the driver, device features enabled by the host and the selected CyNNL backend. Cooperative-vector support is optional.
- Inline shaders bind CyNNL’s live training buffers (CyNNL inline contract): no copy or synchronization beyond a barrier after training.
- The host owns rendering, resource lifetimes, queue submission and synchronization with its own passes and in-flight frames.
- Benchmark timings and image quality describe the bundled workload, not every scene or GPU.
- Download the complete repository and open `Documentation/Documentation.html` locally. GitHub’s source view does not run HTML documentation.

Use the [issue tracker](https://github.com/MrMybal/CyNRC/issues) for confirmed defects and reproducible reports.

[Français](VERSION.fr.md) · [README](README.md)

---
id: quickstart
title: Compiler et lancer
description: Compiler la bibliothèque CPU ou Vulkan et rendre la Cornell Box fournie.
section: Guide
parent: overview
order: 1
sourceRevision: 3
---

## Prérequis {#requirements}

Utilisez un compilateur C++20, CMake 3.23+ et Ninja. Placez les sources de CyNNL à côté de CyNRC, ou indiquez leur emplacement avec `CYNNL_DIR`. Les tests récupèrent doctest 2.4.11 à la configuration. Le premier téléchargement des dépendances nécessite un accès réseau.

La compilation GPU optionnelle nécessite Vulkan 1.3 et un pilote compatible. Les scripts CMake trouvent Slang ou téléchargent le compilateur officiel (2026.23 par défaut). Slang vient des scripts CMake de CyNNL ; définissez `CYNNL_SLANGC_PATH` pour utiliser un autre `slangc` de la version imposée. Sous Windows, utilisez un terminal développeur Visual Studio disposant de MSVC, CMake et Ninja.

## Récupérer les sources {#source}

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNRC.git
cd CyNRC
```

## Compilation CPU {#cpu}

```sh
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release
ctest --preset cpu-release --output-on-failure
```

Ces commandes produisent `cynrc_core` et l’exécutable de tests CPU sans Vulkan ni Slang. Utilisez `cpu-debug` pour la configuration Debug et `cpu-asan` pour une version Debug instrumentée avec AddressSanitizer (et UndefinedBehaviorSanitizer avec GCC/Clang) ; `-DCYNRC_ENABLE_SANITIZERS=ON` fait de même pour n’importe quel preset. Sous Windows, lancez les exécutables ASan depuis un terminal développeur Visual Studio pour que la DLL d’exécution d’ASan soit trouvée. Désactivez les tests avec `-DCYNRC_BUILD_TESTS=OFF` s’ils ne sont pas nécessaires.

## Compilation Vulkan {#vulkan}

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release
ctest --preset vk-release --output-on-failure
```

Cette configuration compile aussi `cynrc_vk`, les tests GPU et `cynrc-bench`. CyNNL 0.4 est compilé comme sous-projet dans le même arbre de compilation. Pour utiliser un paquet CyNNL installé, ajoutez `-DCYNRC_USE_INSTALLED_CYNNL=ON` lors de la configuration.

## Rendre l’exemple {#render}

Lancez l’exécutable depuis la racine du dépôt :

```sh
./build/vk-release/bench/cynrc-bench --skip-bench --dump-images build/cornell --cornell-res 512
```

Sous Windows, l’exécutable est `build/vk-release/bench/cynrc-bench.exe`. Le dossier de sortie contient `gt.ppm`, `1bounce.ppm`, `nrc_frame30.ppm`, `nrc_dynamic_frame40.ppm`, `raster_gi.ppm`, `raster_gi_quarter.ppm` et `raster_gi_indirect_only.ppm`. Ouvrez-les avec un lecteur d’images PPM. Omettez `--skip-bench` pour mesurer aussi les durées GPU ; utilisez `--only-bench` pour les mesures seules.

Définissez `CYNRC_VK_DEVICE` avec une partie du nom du GPU, par exemple `NVIDIA` ou `AMD`, pour choisir le périphérique utilisé par l’exemple et les tests GPU. Le [dépannage](doc:troubleshooting) couvre les outils manquants et les périphériques non compatibles.

## Lier votre application {#link}

Définissez les options avant d’ajouter CyNRC à votre projet CMake. Cet exemple CPU suppose des dossiers voisins :

```cmake
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "CyNNL sources")
set(CYNRC_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNRC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNRC_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory("../CyNRC" "cynrc-build")
target_link_libraries(my_renderer PRIVATE cynrc::core)
```

Activez Vulkan et liez `cynrc::vk` pour une intégration GPU. Le projet ne fournit pas encore de paquet CMake install/export ; utilisez ses cibles depuis les sources. Continuez avec le [cycle d’intégration](doc:integration).

# Manifeste de construction de CyNRC

Ce qu’un moteur qui compile lui-même les sources de CyNRC doit savoir (c’est le cas de Cyngine : il
ne lit pas le CMake de CyNRC). Tenu à jour à chaque version ; celui-ci décrit **CyNRC 0.2.0** sur
**CyNNL 0.4.0**. La version anglaise, [BuildManifest.md](BuildManifest.md), fait foi.

## Bibliothèques et sources

| Bibliothèque | Sources | Dépend de |
|---|---|---|
| `cynrc_core` | `src/core/config.cpp`, `math.cpp`, `cpu_session.cpp` | `cynnl_core` ; bibliothèque standard C++20 |
| `cynrc_vk` | `src/vk/session_vk.cpp`, `src/vk/shader_source.cpp` | `cynrc_core`, `cynnl_vk` (en-têtes Vulkan et volk) |
| `cynrc_cornell` (tests, mesures, images de la documentation) | `src/core/cornell_scene.cpp` | `cynrc_core` |
| `cynrc_cornell_vk` (tests, mesures) | `src/vk/cornell_renderer_vk.cpp` + `cynrc_cornell_spirv.hpp` généré | `cynrc_vk`, `cynrc_cornell` |

Le moteur livre `cynrc_core` + `cynrc_vk`. Les cibles Cornell Box sont la scène d’exemple des tests
et des mesures : elles restent hors du moteur.

Dossier d’inclusion : `include/` ; `src/vk/` est aussi un dossier d’inclusion privé de `cynrc_vk`
(`programs.inc`). Aucun en-tête n’est généré pour le moteur quand le SPIR-V n’est pas embarqué
(section 2).

Tests : `tests/cpu/*.cpp` (`cynrc-tests-cpu`, 12 cas, sans GPU) et `tests/vulkan/*.cpp`
(`cynrc-tests-vulkan`, 17 cas ; il faut un périphérique Vulkan 1.3 et `cynnl_vk_headless`). CTest
le lance en deux entrées : `cynrc-tests-vulkan` (16 cas) et `cynrc-tests-vulkan-addresses` (le cas
par adresses, dans un processus à lui : sous llvmpipe, son noyau plante après d’autres travaux dans
le même processus). La suite Vulkan compile aussi deux programmes de test (section 3). Mesures : `bench/` (facultatif,
Vulkan).

## 1. Fichiers compilés avec des options à eux

Aucun. Pas de noyau SIMD, pas de source C, rien d’exclu selon la plateforme.

## 2. Définitions

| Définition | Où | Valeur |
|---|---|---|
| `CYNRC_EMBEDDED_SPIRV` | `src/vk/shader_source.cpp` seulement | `0` (défaut quand elle n’est pas définie) : l’hôte fournit le SPIR-V (section 3). `1` : le CMake de CyNRC embarque chaque programme de `programs.inc` (en-têtes générés `<nom>_spv.hpp` et `cynrc_builtin_spirv.hpp`, inutiles au moteur) |
| `NOMINMAX`, `_CRT_SECURE_NO_WARNINGS` | Windows, sources de CyNRC, tests et mesures | toujours (privées) |
| `CYNRC_TEST_SPIRV_DIR` | `cynrc-tests-vulkan` et `cynrc-bench` seulement | le dossier du SPIR-V construit (`"…"`), lu par `SpirvLibrary::loadDirectory` |
| `VK_NO_PROTOTYPES` | publique, venue de `cynnl_vk` | toujours |
| `CYNGINE_BUILD_<PALIER>`, `CYNGINE_ASSERTS`, `NDEBUG` | posées par le moteur | CyNRC n’en lit aucune ; `assert` suit `NDEBUG` |

CyNRC n’a pas de macro de trace : `CYINSIGHTLIB_ENABLED` ne change rien. Pas de `#pragma warning`
(MSVC), pas d’en-tête tiers inclus dans un en-tête public à lui.

## 3. Programmes de shader

Compilés à la construction par `slangc` 2026.23.1 ; rien n’est compilé à l’exécution. La liste est
dans `src/vk/programs.inc` (`cynrc::vk::spirvPrograms()` la donne à l’exécution). Tous sont des
programmes de calcul :

```
slangc shaders/kernels/<source> -target spirv -stage compute -entry <point d’entrée>
       -profile <profil> [-capability <c>]... [-D<définition>]...
       -fvk-use-entrypoint-name -emit-spirv-directly -O2
       -I shaders/public -I shaders/kernels -I <CyNNL>/shaders/public -o <nom>.spv
```

| SPIR-V | Source (`shaders/kernels/`) | Point d’entrée | Profil | Options | Tampons de stockage / constantes poussées |
|---|---|---|---|---|---|
| `cynrc_indirect_dispatch.spv` | `indirect_dispatch.slang` | `mainBuildIndirectDispatch` | `spirv_1_5` | — | 2 / 20 o |
| `cynrc_prepare_queries.spv` | `prepare_queries.slang` | `mainPrepareQueries` | `spirv_1_5` | — | 3 / 64 o |
| `cynrc_composite_queries.spv` | `composite_queries.slang` | `mainCompositeQueries` | `spirv_1_5` | — | 4 / 64 o |
| `cynrc_prepare_bootstrap.spv` | `prepare_bootstrap.slang` | `mainPrepareBootstrap` | `spirv_1_5` | — | 8 / 64 o |
| `cynrc_resolve_training.spv` | `resolve_training.slang` | `mainResolveTraining` | `spirv_1_5` | — | 9 / 64 o |
| `cynrc_blend_ema.spv` | `blend_ema.slang` | `mainBlendEma` | `spirv_1_5` | — | 3 / 8 o |
| `cynrc_raster_gi_query.spv` | `raster_gi_query.slang` | `mainRasterGiQuery` | `spirv_1_5` | — | 7 / 80 o |
| `cynrc_raster_gi_upsample.spv` | `raster_gi_upsample.slang` | `mainRasterGiUpsample` | `spirv_1_5` | — | 6 / 80 o |
| `cynrc_inline_eval.spv` | `inline_eval.slang` | `mainInlineEval` | `spirv_1_5` | — | 11 / 64 o |
| `cynrc_inline_eval_coopvec.spv` | `inline_eval.slang` | `mainInlineEval` | `spirv_1_6` | `-capability spvCooperativeVectorNV` `-DCYNRC_COOPVEC=1` | 11 / 64 o |

Tous les noms commencent par `cynrc_` : une seule `cynnl::vk::IShaderBinarySource` pour tout le
moteur peut servir les programmes de CyNNL et ceux de CyNRC. Ordre de recherche de
`VkNrcSession::create` : `VkNrcCreateInfo::shaderSource`, puis `ExternalVkContext::shaderSource` du
contexte, puis la copie embarquée (seulement avec `CYNRC_EMBEDDED_SPIRV=1`).
`cynrc::vk::SpirvLibrary` les lit dans un dossier (`loadDirectory(dir, /*requireAll=*/true)`,
`<dir>/<nom>.spv`) ou en mémoire (`add`, `addBytes`). Un programme obligatoire manquant fait échouer
`VkNrcSession::create` ; `cynrc_inline_eval_coopvec` est facultatif (sans lui, ou sans CoopVec sur
le périphérique, le chemin inline CoopVec est désactivé). Les mots sont copiés dans les pipelines
pendant `create`.

`cynrc_inline_eval_coopvec` est gros (environ 7,3 Mo de SPIR-V : l’évaluateur
`cynnl_inline_eval_coopvec` déroulé). Avec un cache du pilote froid, le pilote NVIDIA met plusieurs
minutes à construire son pipeline et y consacre plusieurs Go de mémoire ; avec un cache chaud, c’est
immédiat. Donnez à `VkNrcCreateInfo::pipelineCache` (ou `ExternalVkContext::pipelineCache`) un cache
que le moteur garde d’une exécution à l’autre, et créez les sessions pendant le chargement. Un moteur
qui n’appelle jamais `recordInlineEval(…, preferCoopVec=true)` peut omettre ce programme.

### Programmes de test (`cynrc-tests-vulkan` seulement)

Des shaders hôtes qui n’atteignent CyNRC que par l’adresse du bloc `NrcDeviceData`, construits deux
fois à partir d’une source, comme Cyveyl construit ses traceurs de chemins :

| SPIR-V | Source | Point d’entrée | Profil | Options |
|---|---|---|---|---|
| `cynrc_test_device_data_eval.spv` | `tests/vulkan/shaders/device_data_eval.slang` | `mainDeviceDataEval` | `spirv_1_5` | — |
| `cynrc_test_device_data_eval_coopvec.spv` | `tests/vulkan/shaders/device_data_eval.slang` | `mainDeviceDataEval` | `spirv_1_6` | `-capability spvCooperativeVectorNV` `-DCYNRC_COOPVEC=1` `-fvk-use-scalar-layout` |

Dossiers d’inclusion : `shaders/public`, `<CyNNL>/shaders/public`. Deux tampons de stockage,
16 octets de constantes poussées (l’adresse du bloc, un nombre et un mode). Ils sont embarqués dans
l’exécutable de test.

### Programmes Cornell Box (`cynrc_cornell_vk` seulement, toujours embarqués)

| SPIR-V | Source (`shaders/kernels/`) | Point d’entrée | Profil |
|---|---|---|---|
| `cynrc_cornell_pathtrace_ref.spv` | `cornell_pathtrace.slang` | `mainCornellReference` | `spirv_1_5` |
| `cynrc_cornell_pathtrace_nrc.spv` | `cornell_pathtrace.slang` | `mainCornellPathTraceNrc` | `spirv_1_5` |
| `cynrc_cornell_gbuffer.spv` | `cornell_gbuffer.slang` | `mainCornellGBuffer` | `spirv_1_5` |

### Modules publics (importés par les shaders hôtes)

`shaders/public/` : `cynrc` et `cynrc_coopvec`. Ajoutez ce dossier et `shaders/public` de CyNNL aux
`-I` de l’hôte. Ils se compilent importés avec les options de Cyveyl
(`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`) ; ils ne déclarent aucune
liaison globale (chaque tampon est un paramètre ou une adresse de périphérique). `cynrc_coopvec`
demande `-capability spvCooperativeVectorNV`. Les deux offrent le même appel :

```slang
float3 rad = cynrcEvalInline(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo,
                             space, desc, network); // network : CynnlInlineBuffers ou CynnlInlineAddresses
```

Un shader hôte construit deux fois, avec et sans `import cynrc_coopvec;` (Cyveyl :
`CYVEYL_COOPVEC=1`), ne demande aucun autre changement. Les fonctions par adresse
(`cynrcLoadDeviceData`, `cynrcAppendQueryAt`, `cynrcReserveTrainVerticesAt`,
`cynrcWriteTrainVertexAt`, `cynrcAppendTrainRecordAt`) demandent
`VkNrcCreateInfo::deviceAddressBuffers` et les fonctions de périphérique `bufferDeviceAddress` et
`shaderInt64`.

## 4. Bibliothèques du système

| Plateforme | Bibliothèques |
|---|---|
| Windows | aucune à elle (volk, par CyNNL, charge `vulkan-1.dll` à l’exécution) |
| Linux | aucune à elle ; `pthread` et `dl` de CyNNL |

## 5. Dépendances

| Bibliothèque | Version | Comment |
|---|---|---|
| CyNNL | **0.4.0** ou une 0.x plus récente (`find_package(CyNNL 0.4)`, ou le dépôt voisin `../CyNNL` par `CYNNL_DIR`) | `cynnl_core`, `cynnl_vk`, ses modules Slang, son `IShaderBinarySource` ; `cynnl_vk_headless` pour les tests et les mesures seulement |

Code tiers, dans `third_party/` avec sa licence (voir `third_party/README.md`) : doctest 2.4.11
(tests seulement). Vulkan-Headers et volk viennent de CyNNL. La configuration ne télécharge rien
(`FETCHCONTENT_FULLY_DISCONNECTED=ON` fonctionne ; donnez le slangc épinglé dans
`CYNNL_SLANGC_PATH`).

## 6. Construction regroupée (unity)

Prise en charge : `cynrc_core` et `cynrc_vk` se construisent avec `CMAKE_UNITY_BUILD=ON`. Aucune
source n’a besoin de rester seule.

## Conditions du moteur (ce que le code respecte)

- **Fils** : CyNRC n’en crée aucun. La session processeur utilise le chemin processeur de CyNNL, qui
  suit `cynnl::setParallelExecutor`.
- **Mémoire** : rien n’est gardé après la destruction du dernier objet CyNRC (ni singleton, ni
  conteneur statique). La mémoire processeur durable de `VkNrcSession` et de `SpirvLibrary` passe
  par `cynnl::setHostAllocator` ; les objets Vulkan utilisent
  `ExternalVkContext::allocationCallbacks` (par CyNNL). Mémoire GPU par session :
  `VkNrcSession::allocatedDeviceMemoryBytes()` ; par contexte : `VkContext::deviceMemoryStats()`.
- **Un seul contexte** : `VkNrcSession::create` prend le `cynnl::vk::VkContext` de l’hôte, celui que
  partagent toutes les bibliothèques fondées sur CyNNL ; CyNRC ne crée jamais d’instance ni de
  périphérique Vulkan.
- **Ni soumission ni attente** dans le chemin de chaque image : `recordBeginFrame`, `recordResolveQueries`,
  `recordTrain`, `recordInlineEval`, `recordRasterGi`, `recordResetCache`, `recordUploadFromCpu`,
  `recordDownloadToCpu` + `applyDownloadToCpu`, `recordTrainStateReadback`, `recordLossReadback`
  ne font qu’enregistrer. Les formes qui prennent une `VkQueue` (`uploadFromCpu`, `downloadToCpu`,
  `resetCache`, `read…`) sont pour les outils et les tests.
- **Déterminisme** : `setWeightsFrozen(true)` (inférence seule : `recordTrain` n’enregistre que ses
  horodatages) et `recordResetCache(cmd, staging, seed)` (les poids d’une session neuve de cette
  graine). `VkNrcCreateInfo::deterministicTraining` demande à CyNNL des réductions ordonnées.
- **Unités** : CyNRC n’en a pas à lui. Les positions, la boîte de la scène
  (`NrcConfig::aabbMin/aabbMax`, `NrcSpaceParams`) et les distances partagent le repère et l’unité
  de l’hôte. Cyveyl donne des centimètres relatifs à la caméra : donnez la boîte dans ce repère à
  chaque image (`setSpaceParams` avant `recordBeginFrame`).

## Vérifier une construction avec la chaîne du moteur

`python scripts/validate_cyngine.py` construit et teste les quatre paliers (Debug, Development,
Test, Shipping) avec Clang 23.1.7, CMake 4.5.1, Ninja et slangc 2026.23.1 du moteur
(`Cyngine/Build/Toolchains`, `~/.cyngine/toolchains` sous Linux) et son fichier de chaîne
(`Cyngine/Engine/Intermediate/Build/CyngineServer/<Win64|Linux64>/Development/Generated/`), avec
les options du moteur (`CYNRC_CYNGINE_TIER` pose `CYNRC_CYNGINE_STRICT` et `CYNNL_CYNGINE_STRICT`
de CyNNL : `/W4 /WX`, `/utf-8 /EHsc /Zi`, `-ffp-contract=off -fno-fast-math`, `/MD`,
`_ITERATOR_DEBUG_LEVEL=0`, code indépendant de la position ; `-Wall -Wextra -Wpedantic -Werror`,
`-fuse-ld=lld`, libstdc++ statique sous Linux). La suite Vulkan tourne deux fois par palier : comme
le périphérique le permet, puis sur le chemin commun forcé (`CYNRC_VK_FORCE_COMMON=1`).
`--no-embed` construit avec `CYNRC_EMBED_SPIRV=OFF` (les tests chargent alors les programmes depuis
le dossier de la construction) ; `--wsl` fait de même sous Linux depuis Windows.

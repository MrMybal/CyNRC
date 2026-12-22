---
id: integration
title: Intégrer un moteur de rendu
description: Créer une session Vulkan non propriétaire et gérer ses ressources et son cycle par image.
section: Intégration
order: 10
sourceRevision: 4
---

## Créer la session {#create}

Incluez `cynrc/vk/session.hpp` et liez `cynrc::vk`. Le moteur possède l’instance Vulkan, le périphérique, la file et le pool de commandes. Conservez le contexte CyNNL, le périphérique Vulkan et les ressources associées jusqu’à la destruction de la session et la fin de toutes les commandes GPU enregistrées.

Ce fragment s’exécute après la création par le moteur des handles Vulkan nommés. Traitez chaque erreur avant d’accéder à `value()` :

```cpp
cynnl::vk::ExternalVkContext ext{
    instance, physicalDevice, device, computeQueueFamily,
    vkGetInstanceProcAddr
};
auto contextResult = cynnl::vk::VkContext::create(ext);
if (!contextResult.ok()) { /* signaler contextResult.status().message */ return; }
auto context = std::move(contextResult.value());

cynrc::vk::VkNrcCreateInfo info{};
info.config = cynrc::NrcConfig::makePreset(cynrc::NrcPreset::Balanced);
auto sessionResult = cynrc::vk::VkNrcSession::create(context, info);
if (!sessionResult.ok()) { /* signaler sessionResult.status().message */ return; }
auto session = std::move(sessionResult.value());
```

Incluez `<utility>` pour `std::move`. Les retours supposent une fonction d’initialisation moteur de type `void`. À la création du périphérique, activez ce que renvoie `cynnl::vk::queryDeviceRequirements()` (extensions et chaîne de fonctions) et transmettez la chaîne activée dans `ExternalVkContext::enabledFeatureChain` ; CyNNL 0.4 n’utilise que les fonctions que cette chaîne active. `cynnl::vk::HeadlessHost` (cible `cynnl::vk_headless`) fait tout cela pour les outils et les tests.

Créez un seul `VkContext` pour le périphérique et donnez le même à toutes les bibliothèques fondées sur CyNNL : CyNRC ne crée jamais d’instance, de périphérique ni de contexte Vulkan à lui. Le contexte porte les choix du moteur : `allocationCallbacks` pour chaque objet Vulkan, `pipelineCache`, `shaderSource`, et `disableCooperativeVector` / `disableCooperativeMatrix` pour forcer le chemin commun. Une session neuve contient déjà les poids de sa graine : il n’y a rien à réinitialiser avant la première image.

## Programmes de shader {#spirv}

CyNRC compile ses programmes de calcul à la construction et ne compile jamais de shader à l’exécution. Par défaut (`CYNRC_EMBED_SPIRV=ON`), le SPIR-V est embarqué dans `cynrc_vk`. Un moteur qui compile lui-même les programmes, ou les livre sous forme de fichiers, construit avec `CYNRC_EMBED_SPIRV=OFF` et les fournit par une `cynnl::vk::IShaderBinarySource` :

```cpp
cynrc::vk::SpirvLibrary spirv;                    // ou toute IShaderBinarySource du moteur
auto loaded = spirv.loadDirectory("Shaders/CyNRC", /*requireAll=*/true);
if (!loaded.ok()) { /* signaler loaded.status().message */ return; }
info.shaderSource = &spirv;                       // lue pendant create seulement
```

Chaque programme est cherché dans `VkNrcCreateInfo::shaderSource`, puis dans `ExternalVkContext::shaderSource` du contexte, puis dans la copie embarquée. Tous les noms de programmes de CyNRC commencent par `cynrc_` : une seule source pour tout le moteur peut aussi servir ceux de CyNNL. `cynrc::vk::spirvPrograms()` les énumère (source, point d’entrée, profil, options) ; `docs/BuildManifest.md` en donne le tableau complet. `cynrc_inline_eval_coopvec` est facultatif : sans lui, le chemin inline CoopVec est désactivé.

## Dimensionner les ressources {#capacity}

Par défaut, `VkNrcCreateInfo` prévoit 262144 requêtes, 32768 enregistrements d’entraînement, 65536 sommets d’entraînement et une résolution raster maximale de 1920 × 1080. Adaptez ces champs à la charge enregistrée. L’inférence est fusionnée dans CyNNL 0.4 : sa limite de lot ne coûte aucun tampon temporaire, il n’y a donc plus de taille de bloc d’inférence à budgéter, et les tampons de requêtes et raster restent proportionnels aux capacités configurées. Une GI raster plus grande que la taille raster configurée est refusée par un `Status`. Définissez `maxFramesInFlight` lorsque plusieurs images sont enregistrées avant la fin de la première, et `pipelineCache` pour partager un `VkPipelineCache` avec le moteur. `deviceAddressBuffers` rend les tampons de la session accessibles par adresse ([guide inline](doc:inline#addresses)) ; `deterministicTraining` demande à CyNNL des réductions ordonnées. `allocatedDeviceMemoryBytes()` indique ce que la session occupe sur le périphérique.

`VkNrcCreateInfo::modes` nomme les modes que le moteur enregistre : `kNrcModeQueries` (`recordResolveQueries`), `kNrcModeInlineEval` (`recordInlineEval`) et `kNrcModeRasterGi` (`recordRasterGi`). La valeur par défaut, `kNrcModeAll`, les garde tous. Un mode laissé de côté n’alloue aucun tampon et ne crée aucun pipeline, et sa méthode d’enregistrement renvoie une erreur. Avec les tailles par défaut, la GI raster occupe 166 Mo de mémoire du périphérique et les requêtes 45 Mo. L’entraînement, `inlineWeights()` et les données de périphérique restent toujours disponibles : un moteur qui évalue le cache uniquement dans ses propres shaders peut passer 0.

Il s’agit des capacités de session, sans agrandissement dynamique. Recréez la session pour une charge supérieure. Faites correspondre les plages de descripteurs, les usages des tampons et la disposition des structures partagées.

## Enregistrer une image {#frame}

```diagram
{"type":"flow","title":"Cycle d’une image","description":"Réinitialiser les compteurs, produire les requêtes et suffixes, résoudre l’éclairage puis mettre à jour le modèle.","nodes":[{"id":"begin","label":"Début d’image","x":0,"y":0},{"id":"engine","label":"Écriture des requêtes et suffixes","x":250,"y":0},{"id":"resolve","label":"Résolution de l’éclairage","x":500,"y":0},{"id":"train","label":"Entraînement du cache","x":750,"y":0}],"edges":[{"from":"begin","to":"engine"},{"from":"engine","to":"resolve"},{"from":"resolve","to":"train"}]}
```

Appelez `recordBeginFrame(cmd)` avant les écritures moteur des compteurs et enregistrements de l’image. Remplissez les requêtes ou les entrées du G-buffer, ajoutez une dépendance mémoire Vulkan depuis les étapes productrices, puis appelez la méthode de résolution choisie. Enregistrez `recordTrain(cmd)` après avoir fourni des suffixes d’entraînement valides.

Chaque méthode d’enregistrement renvoie un `Status`. Si l’une échoue (tranche invalide, demande au-delà d’une capacité, refus de CyNNL), le tampon de commandes peut contenir une partie de l’image : ne le soumettez pas. Avec `maxFramesInFlight`, appelez `beginFrame(slot)` une fois par image, après la fin de l’image qui a utilisé ce slot en dernier.

Les méthodes d’enregistrement ajoutent des commandes ; le moteur les soumet et les synchronise. Les barrières internes couvrent les passes propres à CyNRC. L’hôte gère les dépendances avec ses passes de ray tracing, de graphisme ou de transfert, les lecteurs des sorties et les autres files. Ne réutilisez pas simultanément le stockage d’une session entre plusieurs images en vol sans synchronisation ; prévoyez une session par charge exécutée indépendamment si nécessaire.

## Enregistrer sans attendre {#record}

Rien, dans le chemin de chaque image, ne soumet ni n’attend. Chaque transfert a une forme enregistrée qui écrit dans une zone de transit possédée par le moteur (`cynnl::vk::StagingRange` : une tranche de tampon visible par l’hôte et son pointeur projeté, d’au moins `uploadStagingBytes()` ou `downloadStagingBytes()` octets) :

| Forme enregistrée | Forme synchrone (outils, tests) |
| --- | --- |
| `recordUploadFromCpu(cmd, cpu, staging)` | `uploadFromCpu(queue, pool, cpu)` |
| `recordDownloadToCpu(cmd, stagingSlice)`, puis `applyDownloadToCpu(data, bytes, cpu)` une fois les commandes terminées | `downloadToCpu(queue, pool, cpu)` |
| `recordResetCache(cmd, staging, seed)` | `resetCache(queue, pool, seed)` |
| `recordTrainStateReadback(cmd, dst)`, puis `cynnl::vk::VkNetwork::decodeTrainState` | `readTrainState(queue, pool)` |
| `recordLossReadback(cmd, dst)` | `readLastLoss(queue, pool)` |

La zone de transit reste au moteur jusqu’à la fin des commandes. Les deux formes donnent les mêmes poids.

## Déterminisme {#determinism}

Pour comparer une image à une référence, le cache ne doit pas dépendre des images précédentes. `setWeightsFrozen(true)` fait de la session une inférence seule : `recordTrain` n’enregistre que ses horodatages, et poids, EMA, état de l’optimiseur et indice d’image restent exactement tels quels. `recordResetCache(cmd, staging, seed)` repart d’un état connu : les poids d’une session neuve créée avec cette graine. Ensemble, ils rendent chaque image reproductible.

## Unités {#units}

CyNRC n’a pas d’unité à lui. Les positions, la boîte de la scène (`NrcConfig::aabbMin` / `aabbMax`, puis `NrcSpaceParams`) et les distances doivent partager un même repère et une même unité, quels qu’ils soient. Un hôte qui rend en coordonnées relatives à la caméra (Cyveyl : centimètres relatifs à la caméra) donne la boîte dans ce repère à chaque image, avec `setSpaceParams` avant `recordBeginFrame` ; elle renvoie un `Status` et refuse une boîte invalide. Les termes d’étalement (`spreadTerminationC`) sont des rapports et ne demandent aucune conversion.

Les guides [wavefront](doc:wavefront), [inline](doc:inline), [raster](doc:raster) et [entraînement](doc:training) décrivent les contrats de données correspondants.

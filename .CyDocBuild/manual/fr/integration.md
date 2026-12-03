---
id: integration
title: Intégrer un moteur de rendu
description: Créer une session Vulkan non propriétaire et gérer ses ressources et son cycle par image.
section: Intégration
order: 10
sourceRevision: 2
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
auto status = session.resetCache(queue, commandPool);
if (!status.ok()) { /* signaler status.message */ return; }
```

Incluez `<utility>` pour `std::move`. Les retours supposent une fonction d’initialisation moteur de type `void`. À la création du périphérique, activez ce que renvoie `cynnl::vk::queryDeviceRequirements()` (extensions et chaîne de fonctions) et transmettez la chaîne activée dans `ExternalVkContext::enabledFeatureChain` ; CyNNL 0.3 n’utilise que les fonctions que cette chaîne active. `cynnl::vk::HeadlessHost` (cible `cynnl::vk_headless`) fait tout cela pour les outils et les tests.

## Dimensionner les ressources {#capacity}

Par défaut, `VkNrcCreateInfo` prévoit 262144 requêtes, 32768 enregistrements d’entraînement, 65536 sommets d’entraînement et une résolution raster maximale de 1920 × 1080. Adaptez ces champs à la charge enregistrée. L’inférence est fusionnée dans CyNNL 0.3 : sa limite de lot ne coûte aucun tampon temporaire, il n’y a donc plus de taille de bloc d’inférence à budgéter, et les tampons de requêtes et raster restent proportionnels aux capacités configurées. Une GI raster plus grande que la taille raster configurée est refusée par un `Status`. Définissez `maxFramesInFlight` lorsque plusieurs images sont enregistrées avant la fin de la première, et `pipelineCache` pour partager un `VkPipelineCache` avec le moteur.

Il s’agit des capacités de session, sans agrandissement dynamique. Recréez la session pour une charge supérieure. Faites correspondre les plages de descripteurs, les usages des tampons et la disposition des structures partagées.

## Enregistrer une image {#frame}

```diagram
{"type":"flow","title":"Cycle d’une image","description":"Réinitialiser les compteurs, produire les requêtes et suffixes, résoudre l’éclairage puis mettre à jour le modèle.","nodes":[{"id":"begin","label":"Début d’image","x":0,"y":0},{"id":"engine","label":"Écriture des requêtes et suffixes","x":250,"y":0},{"id":"resolve","label":"Résolution de l’éclairage","x":500,"y":0},{"id":"train","label":"Entraînement du cache","x":750,"y":0}],"edges":[{"from":"begin","to":"engine"},{"from":"engine","to":"resolve"},{"from":"resolve","to":"train"}]}
```

Appelez `recordBeginFrame(cmd)` avant les écritures moteur des compteurs et enregistrements de l’image. Remplissez les requêtes ou les entrées du G-buffer, ajoutez une dépendance mémoire Vulkan depuis les étapes productrices, puis appelez la méthode de résolution choisie. Enregistrez `recordTrain(cmd)` après avoir fourni des suffixes d’entraînement valides.

Chaque méthode d’enregistrement renvoie un `Status`. Si l’une échoue (tranche invalide, demande au-delà d’une capacité, refus de CyNNL), le tampon de commandes peut contenir une partie de l’image : ne le soumettez pas. Avec `maxFramesInFlight`, appelez `beginFrame(slot)` une fois par image, après la fin de l’image qui a utilisé ce slot en dernier.

Les méthodes d’enregistrement ajoutent des commandes ; le moteur les soumet et les synchronise. Les barrières internes couvrent les passes propres à CyNRC. L’hôte gère les dépendances avec ses passes de ray tracing, de graphisme ou de transfert, les lecteurs des sorties et les autres files. Ne réutilisez pas simultanément le stockage d’une session entre plusieurs images en vol sans synchronisation ; prévoyez une session par charge exécutée indépendamment si nécessaire.

Les guides [wavefront](doc:wavefront), [inline](doc:inline), [raster](doc:raster) et [entraînement](doc:training) décrivent les contrats de données correspondants.

---
id: overview
title: CyNRC
description: Cache de radiance neuronal pour les moteurs de rendu C++20.
section: Guide
order: 0
sourceRevision: 1
---

## Rôle de CyNRC {#purpose}

CyNRC apprend un cache de radiance pendant que le moteur trace des chemins d’entraînement. Les chemins de rendu peuvent interroger ce cache pour éviter de tracer tous les rebonds restants. La bibliothèque utilise CyNNL pour les encodages, les réseaux neuronaux, l’optimisation et les moyennes mobiles exponentielles (EMA).

Le moteur fournit la géométrie, les matériaux, l’éclairage, l’échantillonnage des chemins et les ressources Vulkan. CyNRC fournit le cache, la résolution des requêtes, la construction des cibles d’entraînement et la reconstruction optionnelle de l’illumination globale raster. Une implémentation CPU reprend ces concepts sans Vulkan.

## Choisir une intégration {#modes}

| Votre moteur | Point d’entrée | Guide |
| --- | --- | --- |
| Path tracer par lots ou wavefront | `VkNrcSession::recordResolveQueries` | [Requêtes wavefront](doc:wavefront) |
| Shader nécessitant une consultation directe du cache | `import cynrc;` ou `import cynrc_coopvec;` | [Shaders inline](doc:inline) |
| Moteur raster avec G-buffer | `VkNrcSession::recordRasterGi` | [GI raster](doc:raster) |
| Intégration CPU | `CpuNrcSession` | [API publique](doc:public-api#cpu) |

## Exemple Cornell Box {#example}

Le moteur de calcul fourni produit ces images d’une Cornell Box. La première utilise un seul rebond, la deuxième utilise le cache après 30 images d’entraînement et la troisième est une référence à huit rebonds et 256 échantillons par pixel. Les trois proviennent réellement du moteur, en 512 × 512.

```image
{"id":"direct","src":"assets/cornell-direct.png","alt":"Cornell Box à un rebond avec une faible illumination indirecte","controls":"minimal"}
```

```image
{"id":"cache","src":"assets/cornell-cache.png","alt":"Cornell Box utilisant CyNRC après 30 images d’entraînement, avec illumination indirecte et diffusion des couleurs","controls":"minimal","compare":"assets/cornell-reference.png","labels":["CyNRC à l’image 30","Référence à huit rebonds"]}
```

Le [démarrage rapide](doc:quickstart) explique comment compiler la bibliothèque et reproduire la scène. Le [guide de configuration](doc:configuration) présente les trois préréglages et les conventions radiométriques.

## Version et périmètre {#scope}

Ce manuel décrit CyNRC 0.1.0. Le projet est distribué sous forme de sources ; aucune application autonome ni aucun SDK précompilé n’est fourni ici. Les capacités et performances GPU dépendent des fonctions Vulkan activées et du backend CyNNL. Consultez le [dépannage](doc:troubleshooting) et l’[index des licences](doc:license) avant de préparer une distribution.

---
id: performance
title: Performances et qualité
description: Reproduire les mesures GPU et comparer le cache au moteur de référence fourni.
section: Référence
order: 21
sourceRevision: 4
---

## Méthode de mesure {#method}

Les mesures représentatives suivantes utilisent `cynrc-bench`, une NVIDIA GeForce RTX 3090, l’inférence `GpuCoopVec` et l’entraînement `GpuCoopMat`. Les durées proviennent des timestamps Vulkan, avec la médiane de sept passages après trois préchauffages, dans des tampons en mémoire locale du GPU. Elles décrivent cette charge et ce périphérique, sans garantir le temps d’image d’un autre moteur.

```sh
./build/vk-release/bench/cynrc-bench --only-bench
```

1080p correspond à 1920 × 1080 ; 1440p correspond à 2560 × 1440. Les durées incluent les passes indiquées et excluent la géométrie, la génération du G-buffer, l’éclairage direct et la présentation du moteur hôte.

## Résolution wavefront {#wavefront}

La durée totale inclut la préparation des requêtes, l’inférence CyNNL et la composition.

| Préréglage | Total 1080p (ms) | Total 1440p (ms) |
| --- | ---: | ---: |
| Ultra | 4.676 | 8.446 |
| Balanced | 3.752 | 6.831 |
| Lite | 1.496 | 2.445 |

## Entraînement en ligne {#training}

Ces mesures utilisent 16384 échantillons par étape pour chaque préréglage, y compris Lite.

| Préréglage | 1 étape (ms) | 2 étapes (ms) | 4 étapes (ms) |
| --- | ---: | ---: | ---: |
| Ultra | 0.689 | 1.216 | 2.268 |
| Balanced | 0.573 | 1.007 | 1.871 |
| Lite | 0.317 | 0.540 | 0.987 |

## GI raster {#raster}

La durée totale inclut le compactage du G-buffer, l’inférence et la reconstruction/remodulation. Half et Quarter divisent chaque dimension de l’image.

| Préréglage | Résolution | Full (ms) | Half (ms) | Quarter (ms) |
| --- | --- | ---: | ---: | ---: |
| Ultra | 1080p | 4.531 | 1.199 | 0.457 |
| Ultra | 1440p | 7.696 | 2.043 | 0.757 |
| Balanced | 1080p | 3.665 | 1.045 | 0.421 |
| Balanced | 1440p | 6.282 | 1.946 | 0.669 |
| Lite | 1080p | 1.457 | 0.551 | 0.297 |
| Lite | 1440p | 2.532 | 0.920 | 0.477 |

## Qualité de la Cornell Box {#quality}

En 512 × 512 avec Balanced et la référence fournie à huit rebonds et 256 échantillons par pixel, l’exemple obtient 20.231 dB de PSNR à un rebond, 29.532 dB pour PT + CyNRC à l’image 30 et 30.434 dB à l’image 40 après le changement de lumière. La sortie raster indirecte seule atteint 34.667 dB en Full et 35.027 dB en Quarter avec reconstruction bilatérale, par comparaison avec la référence indirecte.

Ces valeurs correspondent à la scène d’exemple et à ses paramètres d’échantillonnage et d’entraînement. La complexité de la scène, le bruit, la couverture d’entraînement, la précision et le backend influencent la qualité. Utilisez la [commande d’exemple](doc:quickstart#render) et examinez les images, particulièrement les bords géométriques et les zones récemment visibles.

## Mémoire et choix du backend {#memory}

Écartez les modes que vous n’enregistrez pas ([`VkNrcCreateInfo::modes`](doc:integration#capacity)), puis adaptez les capacités des requêtes et du raster à l’usage réel : avec l’inférence fusionnée de CyNNL, ce sont elles, et non des tampons temporaires d’inférence, qui fixent le coût mémoire. En GI raster, réduire la résolution des requêtes économise généralement plus d’inférence qu’optimiser les petites passes de compactage et de composition. Les shaders inline lisent les tampons d’entraînement vivants : ils n’ajoutent aucun coût de synchronisation au-delà d’une barrière après l’entraînement.

---
id: performance
title: Performances et qualité
description: Reproduire les mesures GPU et comparer le cache au moteur de référence fourni.
section: Référence
order: 21
sourceRevision: 2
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
| Ultra | 9.798 | 17.234 |
| Balanced | 6.166 | 11.677 |
| Lite | 2.813 | 5.337 |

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
| Ultra | 1080p | 13.571 | 3.486 | 1.035 |
| Ultra | 1440p | 24.660 | 6.606 | 1.754 |
| Balanced | 1080p | 10.012 | 2.537 | 0.797 |
| Balanced | 1440p | 18.449 | 4.502 | 1.320 |
| Lite | 1080p | 4.223 | 1.179 | 0.439 |
| Lite | 1440p | 7.508 | 2.101 | 0.728 |

## Qualité de la Cornell Box {#quality}

En 512 × 512 avec Balanced et la référence fournie à huit rebonds et 256 échantillons par pixel, l’exemple obtient 19.994 dB de PSNR à un rebond, 29.095 dB pour PT + CyNRC à l’image 30 et 30.339 dB à l’image 40 après le changement de lumière. La sortie raster indirecte seule atteint 33.848 dB en Full et 34.133 dB en Quarter avec reconstruction bilatérale, par comparaison avec la référence indirecte.

Ces valeurs correspondent à la scène d’exemple et à ses paramètres d’échantillonnage et d’entraînement. La complexité de la scène, le bruit, la couverture d’entraînement, la précision et le backend influencent la qualité. Utilisez la [commande d’exemple](doc:quickstart#render) et examinez les images, particulièrement les bords géométriques et les zones récemment visibles.

## Mémoire et choix du backend {#memory}

Adaptez les capacités des requêtes et du raster à l’usage réel : avec l’inférence fusionnée de CyNNL 0.3, ce sont elles, et non des tampons temporaires d’inférence, qui fixent le coût mémoire. En GI raster, réduire la résolution des requêtes économise généralement plus d’inférence qu’optimiser les petites passes de compactage et de composition. Les shaders inline lisent les tampons d’entraînement vivants : ils n’ajoutent aucun coût de synchronisation au-delà d’une barrière après l’entraînement.

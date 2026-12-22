---
id: configuration
title: Configurer le cache
description: Choisir le préréglage, la normalisation spatiale, la radiométrie et le budget d’entraînement.
section: Guide
parent: overview
order: 2
sourceRevision: 4
---

## Préréglages {#presets}

Créez une configuration avec `NrcConfig::makePreset(preset, sceneMin, sceneMax)` et vérifiez `validateNrcConfig(config)` après avoir modifié des champs. Les préréglages décrivent la taille du modèle, sans garantir les performances d’une catégorie de matériel.

| Préréglage | Encodage de position | Autres entrées | Dimensions encodées / alignées | Couches cachées |
| --- | --- | --- | --- | --- |
| Ultra | HashGrid3D, 12 niveaux × 2 caractéristiques | SH3 direction + SH3 normale + OneBlob8 rugosité + 6 valeurs d’albédo | 56 / 64 | 4 × 64 |
| Balanced | HashGrid3D, 10 niveaux × 2 caractéristiques | SH3 direction + SH2 normale + OneBlob8 rugosité + 6 valeurs d’albédo | 47 / 48 | 3 × 64 |
| Lite | TriangleWave, 6 fréquences, ou HashGrid3D 8 niveaux × 2 caractéristiques | SH2 direction + 3 valeurs de normale + OneBlob4 rugosité + 3 valeurs diffuses | 32 / 32 avec TriangleWave | 2 × 32 |

`liteUseHashGrid` sélectionne la grille de hachage optionnelle de Lite. CyNNL construit les encodages et le MLP à partir de cette configuration.

## Normalisation spatiale {#space}

`AabbLinear` convertit la boîte de scène fournie en coordonnées normalisées. Utilisez des bornes adaptées à la géométrie. `SphericalContraction` et `LogContraction` prennent en charge les coordonnées non bornées autour du centre configuré ; définissez un `contractionRadius` positif. Les fonctions C++ `normalizeScenePosition` et Slang `cynrcNormalizePosition` utilisent les mêmes conventions.

`toSpaceParams()` convertit les paramètres spatiaux et radiométriques dans la structure GPU partagée. `setSpaceParams()` met à jour ces valeurs dans une session. Elle renvoie un `Status` : une boîte vide ou non finie, un rayon, un epsilon ou une borne qui n’est pas positif, ou un mode de projection inconnu est refusé, et la session garde ses valeurs précédentes. `validateSpaceParams()` applique les mêmes règles sans session. Un changement d’interprétation des coordonnées peut rendre les anciens poids inadaptés ; utilisez `resetCache()` lors d’une coupure de scène ou d’un changement majeur.

## Conventions de radiance {#radiometry}

La factorisation de la réflectance est activée par défaut. L’entraînement divise chaque canal de radiance par son facteur de réflectance plus `demodEpsilon` ; les requêtes multiplient la prédiction par ce même `facteur + demodEpsilon`, si bien que l’aller-retour est exact. Un canal de réflectance nulle reste noir après remodulation. Les fonctions C++ `remodulateRadiance` et Slang `cynrcRemodulateRadiance` prennent l’epsilon explicitement : passez `NrcSpaceParams::demodEpsilon`. Fournissez des radiances et albédos linéaires, plutôt que des valeurs RGB encodées pour l’affichage.

Utilisez `cacheIndirectOnly = false` pour les requêtes de radiance totale du path tracing. Pour un tampon d’éclairage indirect raster, définissez `cacheIndirectOnly = true` avant de créer la session et construisez des données d’entraînement cohérentes. Ajoutez une seule fois l’éclairage indirect obtenu à l’éclairage direct du moteur. Cette option modifie la résolution des cibles d’entraînement ; elle ne transforme pas un modèle déjà entraîné en radiance totale en modèle indirect seul.

## Budget d’entraînement {#training}

| Champ | Valeur par défaut | Rôle |
| --- | --- | --- |
| `trainBatchSize` | 16384 | Échantillons par étape d’optimisation |
| `trainStepsPerFrame` | 2 | Étapes sans remplacement explicite |
| `maxSuffixBounces` | 4 | Longueur maximale du suffixe d’entraînement, hors terminal d’amorçage (le rendu GPU Cornell fourni accepte jusqu’à `kCornellGpuMaxSuffixBounces` = 6) |
| `bootstrapMinTrainSteps` | 1 | Préchauffage avant amorçage par le cache |
| `learningRate` / `encodingLearningRate` | 0.01 / 0.02 | Taux d’apprentissage du MLP et des encodages |
| `enableEma` / `emaDecay` | true / 0.99 | Poids lissés pour l’inférence |
| `maxTrainRadiance` | 100 | Plafond HDR des cibles et prédictions |
| `demodEpsilon` | 0.01 | Plancher de démodulation |

Le guide [entraînement et réinitialisation](doc:training) explique la construction des suffixes. Les capacités des tampons GPU, le nombre d’images en vol et le cache de pipelines appartiennent à `VkNrcCreateInfo`, séparément de `NrcConfig`.

`makePreset(Lite)` réduit le lot à 8192 échantillons, le nombre d’étapes par image à 1 et la décroissance EMA à 0.96. Ultra et Balanced conservent les valeurs du tableau.

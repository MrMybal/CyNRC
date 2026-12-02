---
id: wavefront
title: Path tracing wavefront
description: Ajouter des requêtes de surface et accumuler la radiance du cache dans un tampon HDR.
section: Intégration
parent: integration
order: 11
sourceRevision: 1
---

## Produire les requêtes {#queries}

Liez `queryBuffer()` comme `RWStructuredBuffer<NrcQuery>` et `queryCountBuffer()` comme compteur uint à un élément. Après `recordBeginFrame`, le shader moteur importe `cynrc` et appelle `cynrcAppendQuery(query, queries, queryCount, maxQueries)` pour les chemins interrompus au niveau du cache.

Chaque requête contient la position monde, la direction vers le sommet précédent, la normale, la rugosité, les albédos diffus et spéculaire, l’indice du pixel et le poids accumulé du chemin. Activez `kNrcQueryFlagValid` en C++ ou `CYNRC_QUERY_FLAG_VALID` en Slang. Gardez les indices de pixel inférieurs à `maxPixels`.

La fonction d’ajout renvoie `CYNRC_INVALID_INDEX` si la capacité est dépassée. Elle incrémente tout de même le compteur ; les passes suivantes bornent leur travail, mais la requête omise ne contribue pas à l’éclairage du cache. Dimensionnez les tampons et surveillez la charge pour éviter de perdre des chemins valides.

## Interrompre les chemins {#spread}

L’heuristique d’étalement estime quand l’empreinte d’un chemin devient assez large pour utiliser le cache. Conservez la racine carrée de l’étalement accumulé, et non son carré :

```hlsl
import cynrc;

float a0 = cynrcComputePrimarySpread(primaryHitDistance, absCosPrimary);
float spreadSqrt = 0.0;
// Pour chaque segment suivant :
spreadSqrt = cynrcUpdatePathSpread(spreadSqrt, segmentDistance, bsdfPdf, absCosTheta);
bool useCache = cynrcShouldTerminatePath(spreadSqrt, a0, space.spreadTerminationC);
```

Les valeurs de géométrie et d’échantillonnage nommées proviennent du path tracer moteur. Les chemins de rendu et les suffixes d’entraînement ont des rôles différents : conservez des suffixes échantillonnés pour apprendre au cache l’éclairage que les chemins de rendu omettent.

## Résoudre l’éclairage {#resolve}

Après avoir rendu les écritures moteur visibles, enregistrez :

```cpp
session.recordResolveQueries(cmd, hdrFramebuffer, width * height, true);
session.recordTrain(cmd);
```

`hdrFramebuffer` est une `cynnl::vk::BufferSlice` de pixels `float4`. La passe prépare les entrées canoniques, évalue CyNNL avec les poids EMA par défaut, remodule la radiance et accumule poids du chemin × prédiction dans chaque pixel. Elle n’efface pas le framebuffer hôte.

Le paramètre optionnel `useAtomicAccum` vaut true par défaut. Utilisez l’accumulation non atomique uniquement si le moteur garantit l’absence d’écritures concurrentes. Activez la capacité atomique flottante nécessaire au chemin choisi. Le moteur hôte gère la synchronisation des sorties et la propriété des files.

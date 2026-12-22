---
id: raster
title: Illumination globale raster
description: Interroger un cache indirect depuis un G-buffer en pleine, demi ou quart de résolution.
section: Intégration
parent: integration
order: 13
sourceRevision: 3
---

## Préparer les entrées {#gbuffer}

Créez la session avec `cacheIndirectOnly = true` pour une sortie d’éclairage indirect. Fournissez des suffixes d’entraînement couvrant la scène ; une requête G-buffer seule n’entraîne pas le réseau. Définissez les dimensions raster maximales dans `VkNrcCreateInfo` avant la création.

`RasterGiInputs` contient quatre `BufferSlice`, chacune avec `width × height` éléments `float4` linéaires :

| Tampon | xyz | w |
| --- | --- | --- |
| `gbufferPosRough` | Position monde | Rugosité |
| `gbufferNormalValid` | Normale de surface | Masque de validité, supérieur à zéro pour une surface |
| `gbufferDiffuseDepth` | Albédo diffus | Profondeur linéaire |
| `gbufferSpecular` | Albédo spéculaire | Inutilisé |

Définissez `cameraPos` dans les mêmes coordonnées monde. Rendez les écritures du producteur du G-buffer visibles au compute avant d’enregistrer la requête.

## Enregistrer la requête {#query}

```cpp
cynrc::vk::RasterGiInputs inputs{};
inputs.gbufferPosRough = positionRoughness;
inputs.gbufferNormalValid = normalValidity;
inputs.gbufferDiffuseDepth = diffuseDepth;
inputs.gbufferSpecular = specular;
inputs.cameraPos = cameraPosition;
inputs.width = width;
inputs.height = height;
inputs.resolution = cynrc::vk::RasterGiResolution::Quarter;
session.recordRasterGi(cmd, inputs, indirectOutput);
```

Les slices nommées correspondent aux tampons hôtes. `indirectOutput` contient `float4[width × height]`. Combinez cette radiance indirecte avec l’éclairage direct dans le moteur hôte.

## Choisir la résolution {#resolution}

`Full`, `Half` et `Quarter` divisent chaque dimension de l’image par 1, 2 et 4. Le quart de résolution utilise donc environ seize fois moins de requêtes réseau. Seuls les pixels basse résolution dont l’échantillon du G-buffer est valide atteignent le réseau : la passe de requête les compacte sur le GPU et l’inférence est lancée en indirect, si bien que les pixels de fond ou masqués ne coûtent aucun calcul MLP. Les modes réduits appliquent une reconstruction bilatérale guidée par la profondeur et la normale dans l’espace démodulé, puis une remodulation par l’albédo en pleine résolution.

`bilateralDepthSigma` vaut 0.05 par défaut et `bilateralNormalPower` vaut 32. Le sigma de profondeur est un écart relatif : le résultat ne dépend pas de l’unité de longueur. Là où aucun échantillon basse résolution n’est assez ressemblant, le pixel prend le voisin valide qui lui ressemble le plus, et 0 s’il n’y en a aucun. Examinez les bords géométriques, les surfaces fines et les zones découvertes ; la reconstruction des textures et celle de la géométrie ont des limites différentes. Comparez au mode Full pour diagnostiquer les artefacts.

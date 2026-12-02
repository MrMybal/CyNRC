---
id: inline
title: Requêtes Slang inline
description: Lier un instantané synchronisé des poids et évaluer le cache dans un shader hôte.
section: Intégration
parent: integration
order: 12
sourceRevision: 1
---

## Synchroniser les poids {#weights}

Utilisez les modules publics de `shaders/public/` et ajoutez le dossier des shaders publics CyNNL aux chemins d’inclusion Slang. Avant de lier les poids dans un shader moteur, appelez `syncInlineWeights(queue, commandPool, useEma)` et vérifiez son `Status`. Récupérez ensuite `inlineWeights()` et vérifiez `valid`.

La synchronisation actuelle télécharge les données du réseau vers le CPU puis charge un instantané sur le GPU. Elle ne fournit pas une vue directe sans copie des poids d’entraînement. Choisissez une fréquence de rafraîchissement adaptée, synchronisez les commandes GPU en cours et actualisez après l’entraînement lorsque le shader a besoin de poids plus récents.

## Consultation FP16 {#fp16}

Liez les tampons renvoyés `slices`, `gridLevels`, `encParams`, `layers` et `fp16Params` aux types de descripteurs CyNNL correspondants. Fournissez `sliceCount`, `paddedEncDim`, `numLayers`, les `NrcSpaceParams` partagés et les `CynnlActivationParams` correspondants :

```hlsl
import cynrc;

float3 cachedRadiance = cynrcEvalInlineFp16(
    position, viewDir, normal, roughness, kd, ks, space,
    sliceCount, paddedEncDim, numLayers,
    gSlices, gGridLevels, gEncParams, gLayers, gFp16MlpParams, actParams);
```

Il s’agit d’un fragment d’intégration shader ; le moteur déclare et lie les tampons et valeurs de surface nommés. Le résultat est une radiance après remodulation par la réflectance. Appliquez une seule fois le poids du chemin de rendu.

## Vecteurs coopératifs {#coopvec}

Utilisez `import cynrc_coopvec;` et `cynrcEvalInlineCoopVec<HidN>` uniquement avec un chemin de vecteurs coopératifs compatible et activé. Choisissez `HidN` à partir de la largeur cachée du réseau et liez `coopLayers`, `coopWeights` et `coopBiases` en plus des données d’encodage. L’instantané actuel utilise des poids par lignes (`useCoopVecOptimalLayout = false`).

`supportsInlineCoopVec()` expose la prise en charge par la session. Conservez le chemin FP16 pour les périphériques sans l’extension nécessaire. `recordInlineEval()` fournit l’alternative de la bibliothèque par dispatch compute pour un tampon d’échantillons `NrcQuery` ; elle utilise aussi l’instantané synchronisé.

---
id: inline
title: Requêtes Slang inline
description: Lier les tampons de poids CyNNL vivants et évaluer le cache dans un shader hôte.
section: Intégration
parent: integration
order: 12
sourceRevision: 2
---

## Lier les poids {#weights}

Utilisez les modules publics de `shaders/public/` et ajoutez le dossier des shaders publics CyNNL aux chemins d’inclusion Slang (`cynnl_add_slang_shader()` fait les deux lorsque `CYNNL_SLANG_INCLUDE_DIRS` contient `shaders/public`). `inlineWeights(useEma)` renvoie un `InlineWeightBuffers` : une tranche `desc` qui contient un `CynnlInlineEvalDesc`, et `network`, les liaisons inline CyNNL. Vérifiez `valid` avant de lier.

Ce sont les tampons vivants du réseau, selon le contrat inline de CyNNL, et non une copie : chaque `recordTrain` les laisse à jour et rien n’est à synchroniser. Lorsqu’un shader les lit dans la même file après un entraînement, enregistrez d’abord une barrière `COMPUTE_SHADER / SHADER_STORAGE_WRITE → <étape du shader> / SHADER_STORAGE_READ`. La session garde un descripteur par jeu de poids (EMA et maître) : la tranche `desc` d’un appel reste valide pendant toute la vie de la session.

## Consultation FP16 {#fp16}

Liez `network.forPath(cynnl::vk::InlinePath::Fp16)` dans l’ordre : tranches d’encodage, niveaux de grille, paramètres d’encodage FP16, couches du MLP et paramètres FP16 du MLP. Lisez le descripteur dans la tranche `desc` (`StructuredBuffer<CynnlInlineEvalDesc>` ou `ConstantBuffer<CynnlInlineEvalDesc>`) et fournissez les `NrcSpaceParams` partagés :

```hlsl
import cynrc;

StructuredBuffer<CynnlInlineEvalDesc> gDesc;

float3 cachedRadiance = cynrcEvalInlineFp16(
    position, viewDir, normal, roughness, kd, ks, space, gDesc[0],
    gSlices, gGridLevels, gEncParamsFp16, gLayers, gMlpFp16);
```

Il s’agit d’un fragment d’intégration shader ; le moteur déclare et lie les tampons et valeurs de surface nommés. L’activation, le nombre de couches et la largeur d’encodage viennent du descripteur. Le résultat est une radiance après remodulation par la réflectance. Appliquez une seule fois le poids du chemin de rendu.

## Vecteurs coopératifs {#coopvec}

Utilisez `import cynrc_coopvec;` et `cynrcEvalInlineCoopVec` uniquement lorsque `supportsInlineCoopVec()` est vrai : le périphérique expose `VK_NV_cooperative_vector`, la configuration convient à l’évaluateur CoopVec de CyNNL et les tampons CoopVec suivent l’entraînement (`InlineWeightBuffers::coopVecLive`). Compilez avec la capacité `spvCooperativeVectorNV` et SPIR-V 1.6. Liez `network.forPath(cynnl::vk::InlinePath::CoopVec)` : tranches d’encodage, niveaux de grille, paramètres d’encodage FP16, couches, poids et biais CoopVec. La disposition des poids, par lignes ou optimisée pour l’inférence, vient du descripteur.

Conservez le chemin FP16 pour les autres périphériques. `recordInlineEval(cmd, samples, out, count, preferCoopVec, useEma)` fournit l’alternative de la bibliothèque par dispatch compute pour un tampon d’échantillons `NrcQuery` ; elle lit les mêmes tampons vivants et commence par sa propre barrière compute vers compute.

---
id: inline
title: Requêtes Slang inline
description: Lier les tampons de poids CyNNL vivants et évaluer le cache dans un shader hôte.
section: Intégration
parent: integration
order: 12
sourceRevision: 3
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

## Un appel, deux chemins {#call}

Depuis CyNRC 0.2, le shader hôte appelle `cynrcEvalInline`, qui a la même signature dans `cynrc` (FP16) et dans `cynrc_coopvec` (vecteurs coopératifs lorsque les tampons CoopVec du réseau sont prêts, FP16 sinon). Le réseau est atteint soit par des tampons liés (`CynnlInlineBuffers`), soit par des adresses de périphérique (`CynnlInlineAddresses`) :

```hlsl
import cynrc;
#if defined(CYVEYL_COOPVEC)
import cynrc_coopvec;               // construction : -profile spirv_1_6 -capability spvCooperativeVectorNV
#endif

float3 cachedRadiance = cynrcEvalInline(
    position, viewDir, normal, roughness, kd, ks, space, desc, network);
```

Construisez le shader deux fois, avec et sans la définition CoopVec : rien d’autre ne change. Les tampons liés suivent `cynnl::vk::InlineBinding` (tranches d’encodage, niveaux de grille, paramètres d’encodage FP16, couches du MLP, paramètres FP16 du MLP, couches, poids et biais CoopVec) ; un réseau sans tampons CoopVec peut lier à leur place n’importe quel petit tampon. `cynrcEvalInlineFp16` et `cynrcEvalInlineCoopVec` restent pour les shaders de la 0.1.

## Adresses de périphérique {#addresses}

Un shader hôte dont les liaisons sont comptées (les crochets de chemin de Cyveyl) atteint toute la session par une seule adresse 64 bits. Créez la session avec `VkNrcCreateInfo::deviceAddressBuffers = true` (le périphérique doit offrir `bufferDeviceAddress` et `shaderInt64`). `recordBeginFrame` écrit alors un bloc `NrcDeviceData` (336 octets) et le rend visible à toutes les étapes ; passez `deviceDataAddress()` au shader (Cyveyl : `PathHookContext::hostData`) :

```hlsl
NrcDeviceData d = cynrcLoadDeviceData(hostData);
float3 cached = cynrcEvalInline(p, wo, n, roughness, kd, ks, d.space, d.desc, d.network);
cynrcAppendQueryAt(d, query);                       // requêtes du mode 1
uint first = cynrcReserveTrainVerticesAt(d, count); // suffixes d’entraînement
cynrcWriteTrainVertexAt(d, first + i, vertex);
cynrcAppendTrainRecordAt(d, record);
```

Le bloc contient le descripteur inline (poids EMA lorsqu’elle est active), les `NrcSpaceParams` fixés avant `recordBeginFrame`, les capacités, les adresses du réseau (`cynnl::vk::inlineInferAddresses`) et celles des tampons de requêtes, d’enregistrements et de sommets avec leurs compteurs. `deviceData(useEma)` renvoie les mêmes valeurs côté processeur, pour un moteur qui préfère les placer dans ses propres constantes poussées ou dans un tampon uniforme.

## Vecteurs coopératifs {#coopvec}

Utilisez `import cynrc_coopvec;` et `cynrcEvalInlineCoopVec` uniquement lorsque `supportsInlineCoopVec()` est vrai : le périphérique expose `VK_NV_cooperative_vector`, la configuration convient à l’évaluateur CoopVec de CyNNL et les tampons CoopVec suivent l’entraînement (`InlineWeightBuffers::coopVecLive`). Compilez avec la capacité `spvCooperativeVectorNV` et SPIR-V 1.6. Liez `network.forPath(cynnl::vk::InlinePath::CoopVec)` : tranches d’encodage, niveaux de grille, paramètres d’encodage FP16, couches, poids et biais CoopVec. La disposition des poids, par lignes ou optimisée pour l’inférence, vient du descripteur.

Conservez le chemin FP16 pour les autres périphériques. `recordInlineEval(cmd, samples, out, count, preferCoopVec, useEma)` fournit l’alternative de la bibliothèque par dispatch compute pour un tampon d’échantillons `NrcQuery` ; elle lit les mêmes tampons vivants et commence par sa propre barrière compute vers compute.

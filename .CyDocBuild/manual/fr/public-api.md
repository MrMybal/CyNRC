---
id: public-api
title: API publique
description: En-têtes publics, opérations de session CPU, enregistrement Vulkan et disposition des données GPU partagées.
section: Référence
kind: api
order: 20
sourceRevision: 4
---

## Session CPU {#cpu}

Incluez `cynrc/core/cpu_session.hpp`. `CpuNrcSession::create(const NrcConfig&)` renvoie `Result<CpuNrcSession>`. Vérifiez `ok()` et lisez `status().message` en cas d’échec avant de déplacer sa valeur.

```cpp
#include "cynrc/core/cpu_session.hpp"
#include <iostream>
#include <utility>

int main() {
    auto config = cynrc::NrcConfig::makePreset(cynrc::NrcPreset::Lite);
    auto result = cynrc::CpuNrcSession::create(config);
    if (!result.ok()) {
        std::cerr << result.status().message << '\n';
        return 1;
    }
    auto session = std::move(result.value());
    cynrc::NrcSurfaceSample surface{};
    const cynrc::Vec3 radiance = session.querySurface(surface);
    std::cout << radiance.x << ' ' << radiance.y << ' ' << radiance.z << '\n';
}
```

Cet exemple vérifie la construction et l’interrogation ; un nouveau modèle n’a pas appris l’éclairage de la scène. Fournissez des [suffixes d’entraînement](doc:training) pour obtenir des prédictions utiles.

| Méthode | Contrat d’entrée et de sortie |
| --- | --- |
| `querySurface(sample, useEma, precision)` | Un `NrcSurfaceSample` ; renvoie une radiance remodulée `Vec3` |
| `querySurfaces(samples, outRadiance, remodulate, useEma, precision)` | La sortie contient un `Vec3` par échantillon ; choix entre résultat démodulé et remodulé |
| `resolveQueries(queries, hdrFramebuffer, useEma, precision)` | Ajoute les contributions aux indices de pixel valides ; n’efface pas le framebuffer |
| `resolveTrainingTargets(records, vertices, allowBootstrap)` | Renvoie `ResolvedTrainingData` : 16 flottants par entrée et 3 par cible, avec les compteurs d’échantillons |
| `resolveAndTrain(records, vertices, stepsOverride)` | Optimise et renvoie les statistiques d’échantillons, d’amorçage, d’étapes et de perte |
| `resetCache(newSeed)` | Réinitialise les poids et compteurs ; zéro utilise la graine configurée ; renvoie `Status` |
| `setSpaceParams(params)` | Met à jour les paramètres spatiaux et radiométriques partagés ; renvoie `Status` et garde les anciens s’ils sont invalides |
| `notifySceneChange(intensity, frames)` / `sceneReaction()` | Fait oublier plus vite l’ancienne lumière aux prochains appels d’entraînement ([entraînement](doc:training#reset)) ; renvoie `Status` |

## Session Vulkan {#vulkan}

Incluez `cynrc/vk/session.hpp`. `VkNrcSession::create(const VkContext&, const VkNrcCreateInfo&)` renvoie une session déplaçable et non copiable. Son contexte est non propriétaire. Toutes les méthodes signalent les erreurs par `Result` ou `Status`, y compris les méthodes d’enregistrement : ne soumettez pas un tampon de commandes dont l’enregistrement a échoué. L’enregistrement nécessite toujours des ressources correctement synchronisées.

| Méthode | Rôle |
| --- | --- |
| `recordBeginFrame(cmd)` | Réinitialise les compteurs de requêtes, d’enregistrements et de sommets de l’image |
| `recordResolveQueries(cmd, hdrFramebuffer, maxPixels, useEma, useAtomicAccum, profiler, tsBaseIdx)` | Résout les requêtes du mode 1 dans un tampon de pixels `float4` |
| `recordTrain(cmd, stepsOverride, profiler, tsBaseIdx)` | Résout les cibles et enregistre les étapes d’optimisation |
| `recordResolveTrainingOnly(cmd, allowBootstrap, profiler, tsBaseIdx)` | Résout les cibles sans optimisation |
| `beginFrame(slot)` | Choisit le slot d’image lorsque `maxFramesInFlight` est défini |
| `inlineWeights(useEma)` | Renvoie les tampons CyNNL vivants et le descripteur pour les shaders inline |
| `recordInlineEval(cmd, samplesBuf, outRadBuf, sampleCount, preferCoopVec, useEma)` | Évalue des échantillons `NrcQuery` en radiances `float4` |
| `recordRasterGi(cmd, gbuf, indirectGiOut, useEma, profiler, tsBaseIdx)` | Résout les entrées G-buffer et reconstruit la GI raster |
| `uploadFromCpu(queue, pool, cpu)` / `downloadToCpu(queue, pool, cpu)` | Transfère l’état réseau entre sessions compatibles |
| `resetCache(queue, pool, newSeed)` | Réinitialise le cache GPU |
| `recordUploadFromCpu(cmd, cpu, staging)` / `recordDownloadToCpu(cmd, staging)` + `applyDownloadToCpu(data, bytes, cpu)` | Les mêmes transferts, enregistrés : ni file ni attente (`uploadStagingBytes()`, `downloadStagingBytes()`) |
| `recordResetCache(cmd, staging, seed)` | Réinitialisation enregistrée : les poids d’une session neuve de graine `seed` |
| `recordTrainStateReadback(cmd, dst)` | Copie l’état d’entraînement CyNNL (`kTrainStateBytes`) pour `VkNetwork::decodeTrainState` |
| `setWeightsFrozen(frozen)` / `weightsFrozen()` | Inférence seule : `recordTrain` laisse intacts poids, EMA et état de l’optimiseur |
| `deviceData(useEma)` / `deviceDataAddress()` / `deviceDataBuffer()` | Le bloc `NrcDeviceData` (sessions créées avec `deviceAddressBuffers`) |
| `setSpaceParams(params)` | Même contrat que la session CPU ; à appeler avant `recordBeginFrame` |
| `notifySceneChange(intensity, frames)` / `sceneReaction()` | Même contrat que la session CPU ; compte les appels à `recordTrain` |
| `modes()` | Les modes avec lesquels la session a été créée (`VkNrcCreateInfo::modes`) |
| `activeInferBackend()` / `activeTrainBackend()` | Moteurs d’exécution CyNNL utilisés (`cynnl::executionBackendName`) |
| `allocatedDeviceMemoryBytes()` | Mémoire du périphérique occupée par la session et son réseau |
| `readLastLoss(queue, pool)` | Lit la dernière perte sous forme de `Result<float>` ; synchrone |
| `readTotalTrainSteps(queue, pool)` / `readTrainState(queue, pool)` | Lit le compteur d’étapes de l’optimiseur ou l’état d’entraînement CyNNL ; synchrone |
| `recordLossReadback(cmd, dst)` | Copie la dernière perte dans `dst` sans attendre |

Le profilage optionnel utilise quatre emplacements temporels à partir de `tsBaseIdx` pour chaque passe profilée documentée. Les slices des accesseurs désignent des tampons appartenant à la session ; ne les détruisez pas séparément.

## Disposition des données {#layout}

Incluez `cynrc/core/records.hpp`. Les structures C++ utilisent un alignement de 16 octets et correspondent au module Slang public :

| Structure | Taille | Rôle |
| --- | --- | --- |
| `NrcSpaceParams` | 48 octets | Normalisation spatiale, démodulation, plafonnement et étalement |
| `NrcQuery` | 96 octets | Échantillon de surface, indice du pixel, indicateurs et poids accumulé |
| `NrcTrainVertex` | 112 octets | Échantillon de surface, radiance directe et poids local de rebond |
| `NrcTrainRecord` | 16 octets | Plage de sommets, sommet terminal et indicateurs d’amorçage |

L’entrée canonique contient 16 flottants : position normalisée [0–2], direction de vue [3–5], normale [6–8], rugosité [9], albédo diffus [10–12] et albédo spéculaire [13–15]. La sortie contient trois canaux de radiance. Préservez les dispositions, indicateurs et types de descripteurs à la frontière avec le moteur.

## Fonctions mathématiques et Slang {#shaders}

Incluez `cynrc/core/math.hpp` pour la normalisation, l’étalement, la factorisation de radiance, l’assainissement et le compactage des entrées. Les noms Slang correspondants utilisent le préfixe `cynrc`, par exemple `normalizeScenePosition` / `cynrcNormalizePosition` et `updatePathSpread` / `cynrcUpdatePathSpread`.

`import cynrc;` expose les structures partagées (dont `NrcDeviceData`), indicateurs, fonctions d’ajout et de réservation (tampons liés, ou `…At` par adresse de périphérique), compactage des entrées, `cynrcEvalInline` et `cynrcEvalInlineFp16`. `import cynrc_coopvec;` ajoute les surcharges CoopVec de `cynrcEvalInline` (même appel) et `cynrcEvalInlineCoopVec`. `cynrc/vk/shader_source.hpp` énumère les programmes de calcul et fournit `SpirvLibrary`. Le [guide inline](doc:inline) décrit les poids et fonctions matérielles nécessaires.

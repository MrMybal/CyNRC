---
id: troubleshooting
title: Dépannage
description: Résoudre les dépendances manquantes, les entrées de cache invalides et les problèmes courants d’intégration GPU.
section: Guide
parent: overview
order: 3
sourceRevision: 3
---

## CyNNL introuvable {#cynnl}

Vérifiez que `CYNNL_DIR` contient le `CMakeLists.txt` de CyNNL, et non un dossier de binaires. Placez les dépôts sources côte à côte ou fournissez un chemin source absolu. CyNRC nécessite CyNNL 0.4.0 ou plus récent ; pour utiliser un paquet CyNNL installé, passez `-DCYNRC_USE_INSTALLED_CYNNL=ON` et faites pointer `CMAKE_PREFIX_PATH` vers lui. Relancez la configuration après avoir corrigé le chemin source.

## Compilateur, Ninja ou Slang manquant {#tools}

Lancez le preset CMake depuis un terminal trouvant le compilateur choisi et Ninja. Sous Windows, utilisez un terminal développeur Visual Studio. Pour Slang, fournissez `CYNNL_SLANGC_PATH` ou autorisez le téléchargement configuré du compilateur. Les presets CPU seuls ne nécessitent ni Slang ni SDK Vulkan. Après le rétablissement du réseau, un téléchargement échoué en cache peut nécessiter un nouveau dossier de compilation.

## Échec d’initialisation Vulkan ou de création du pipeline {#vulkan}

Lisez le `Status.message` renvoyé. Vérifiez la version Vulkan du pilote, les fonctions disponibles et celles réellement activées à la création du périphérique. Sélectionnez un backend d’inférence et d’entraînement compatible. Les matrices et vecteurs coopératifs dépendent du périphérique ; conservez une solution de repli adaptée. Pour l’exécutable fourni, utilisez `CYNRC_VK_DEVICE` afin de choisir un autre GPU compatible.

## Sortie sombre, surexposée ou périmée {#radiance}

Vérifiez les masques et indicateurs de validité, les coordonnées monde, les normales, les directions de vue, la profondeur linéaire et les albédos et radiances linéaires. Contrôlez les capacités des tampons et les dépassements des ajouts de requêtes. Vérifiez que les suffixes d’entraînement sont remplis et que les étapes d’optimisation sont effectivement enregistrées.

Pour la GI raster, utilisez un entraînement indirect seul cohérent et ajoutez une seule fois l’éclairage direct. Pour les shaders inline, enregistrez une barrière écriture compute vers lecture shader après `recordTrain` : les tampons inline sont les tampons d’entraînement vivants. Quand une lumière s’allume ou s’éteint, appelez [`notifySceneChange()`](doc:training#reset) : l’ancienne lumière disparaît en quelques images. Après un remplacement de scène ou un changement incompatible de coordonnées, réinitialisez le cache et fournissez de nouvelles données d’entraînement.

## Scintillement, tampons corrompus ou erreurs de validation {#synchronization}

Vérifiez les tailles des structures partagées, les plages de descripteurs et les usages storage-buffer. Ajoutez des dépendances mémoire depuis les étapes productrices hôtes vers CyNRC, puis de CyNRC vers les lecteurs des sorties. Synchronisez la propriété des files et les images en vol. Les opérations d’enregistrement réutilisent le stockage de session ; un chevauchement non synchronisé peut écraser les compteurs ou les données temporaires.

## Consommation mémoire GPU excessive {#memory}

Ne nommez que les modes que vous enregistrez dans `VkNrcCreateInfo::modes`, puis réduisez `maxQueries`, les dimensions raster maximales et les capacités d’entraînement à la charge nécessaire. Utilisez une résolution de requête raster inférieure ou un préréglage plus petit. Recréez la session après avoir changé ses capacités. Consultez les [performances](doc:performance#memory).

## Lire le manuel localement {#manual}

Téléchargez ou clonez le dépôt complet et ouvrez `Documentation/Documentation.html` avec son dossier `DocData/` à côté. La vue des sources GitHub n’exécute pas le lecteur. Les deux langues, la recherche et les images incluses sont locales ; la lecture ne nécessite ni serveur ni Node.js.

Signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyNRC/issues), avec le préréglage, les options de compilation, le périphérique et le backend, ainsi qu’un exemple minimal.

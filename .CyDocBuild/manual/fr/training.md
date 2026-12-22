---
id: training
title: Entraîner et réinitialiser
description: Construire les suffixes d’entraînement, amorcer leurs cibles et réinitialiser lors des changements de scène.
section: Intégration
parent: integration
order: 14
sourceRevision: 3
---

## Enregistrer les suffixes {#suffixes}

Le moteur trace des suffixes d’entraînement sélectionnés en parallèle des chemins de rendu. Stockez des éléments `NrcTrainVertex` contigus et un `NrcTrainRecord` contenant `vertexOffset` et `vertexCount`. Respectez la capacité allouée et `maxSuffixBounces`.

Chaque sommet contient son échantillon de surface, `directRadiance` (radiance directe ou émise, diffusée vers le sommet précédent) et `bounceThroughput` (poids local BSDF × cosinus / PDF vers le sommet suivant). Ces poids locaux sont différents du poids accumulé du chemin caméra d’une requête.

Chaque sommet doit être la surface atteinte depuis le précédent par son `bounceThroughput` : ne sautez jamais un rebond entre deux sommets enregistrés. Un chemin qui se termine par un poids BSDF nul ou sous la surface clôt le suffixe. Activez les indicateurs de validité des sommets. Pour un suffixe se terminant par une estimation du cache, activez l’indicateur d’amorçage de l’enregistrement et faites pointer `terminalVertex` vers la surface terminale valide. Pour un chemin explicitement terminé sans amorçage, laissez cet indicateur désactivé. Les fonctions GPU `cynrcReserveTrainVertices` et `cynrcAppendTrainRecord` réservent de la place et renvoient `CYNRC_INVALID_INDEX` en cas de dépassement ; vérifiez ce résultat avant toute écriture.

## Résoudre et optimiser {#resolve}

Le résolveur parcourt chaque suffixe à rebours avec `L_i = direct_i + weight_i * L_(i+1)`. Il peut évaluer la surface terminale avec les poids EMA, démodule les cibles, filtre les valeurs non finies et borne la radiance HDR. La configuration indirecte seule retire la composante directe locale de la cible d’entraînement.

Sur GPU, `recordTrain(cmd, stepsOverride)` enregistre l’amorçage, la résolution des cibles, la préparation déterministe des lots et les étapes Adam/EMA CyNNL. Zéro sélectionne `trainStepsPerFrame`. `recordResolveTrainingOnly(cmd, allowBootstrap)` construit les cibles sans optimisation. Ces commandes nécessitent que les écritures d’entraînement du moteur soient déjà visibles.

Sur CPU, `resolveAndTrain(records, vertices, stepsOverride)` effectue le traitement correspondant et renvoie `NrcTrainStats`. `resolveTrainingTargets(records, vertices, allowBootstrap)` renvoie les entrées compactées et les cibles sans étape d’optimisation. Utilisez `sampleCount` et `bootstrapCount` pour interpréter les tableaux obtenus.

## Réinitialiser et adapter {#reset}

Pour les lumières mobiles, continuez de fournir des suffixes représentatifs afin que l’apprentissage en ligne puisse s’adapter. Utilisez `resetCache()` lorsque les anciens poids ne sont plus pertinents, par exemple après un remplacement de scène ou une modification importante de la normalisation spatiale. Sur Vulkan, fournissez une file et un pool de commandes valides et synchronisez les accès avec le moteur.

Quand la lumière change brusquement (une lampe allumée ou éteinte, une porte ouverte), appelez `notifySceneChange(intensity, frames)` sur la session. Les `frames` prochains appels d’entraînement (8 par défaut) exécutent plus d’étapes d’optimisation (à l’intensité 1, 8 au lieu de 2 avec Ultra et Balanced, ou de 1 avec Lite) et ne moyennent les poids que sur les toutes dernières étapes. Dans une scène de test où l’on éteint une lampe qui éclaire 10 % de l’espace, il reste 14 % de sa lumière dans le cache après 4 images au lieu de 89 %. Ces appels coûtent plus cher, et le reste de la scène est plus bruité tant qu’ils durent. Envoyez si possible davantage de suffixes là où la lumière a changé. Un nouvel appel prolonge une réaction en cours, des poids gelés la suspendent et une réinitialisation y met fin. Un `stepsOverride` explicite garde son nombre d’étapes.

`bootstrapMinTrainSteps` retarde l’amorçage automatique au début de l’apprentissage. L’EMA lisse les poids d’inférence mais peut ralentir la réaction aux changements brusques. Ajustez-la avec la couverture des échantillons, le taux d’apprentissage et les étapes par image, sans supposer un délai de convergence fixe.

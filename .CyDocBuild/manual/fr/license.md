---
id: license
title: Licences et références
description: Licence CyNRC, périmètre des composants et références sur le cache de radiance.
section: À propos
order: 30
sourceRevision: 1
---

## Licence de CyNRC {#license}

CyNRC est distribué sous licence MIT. Le texte complet est fourni dans le fichier `LICENSE` du dépôt. Conservez les mentions de copyright et d’autorisation lors de la redistribution du logiciel.

## Composants {#components}

| Composant / sources | Licence / conditions | Périmètre |
| --- | --- | --- |
| [CyNNL](https://github.com/MrMybal/CyNNL) | MIT | Encodages neuronaux, réseaux, exécution CPU et GPU optionnelle |
| [doctest](https://github.com/doctest/doctest/tree/v2.4.11) | MIT | Tests uniquement |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | MIT | Chargeur Vulkan optionnel |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | Apache-2.0 OU MIT pour la plupart des en-têtes ; conserver les conditions par fichier et les notices du dépôt | En-têtes Vulkan optionnels |
| [Slang](https://github.com/shader-slang/slang) | Apache-2.0 WITH LLVM-exception ; notices supplémentaires des tiers inclus | Compilateur de shaders à la génération |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | MIT | Manuel généré et outils de rédaction |
| [marked](https://github.com/markedjs/marked) | MIT | Génération documentaire |
| [Prism](https://github.com/PrismJS/prism) | MIT | Coloration syntaxique à la génération |
| [esbuild](https://github.com/evanw/esbuild) | MIT | Assemblage documentaire |

Le manuel généré contient les notices du lecteur et des outils sous `DocData/notices/`. Le dépôt source comprend aussi `THIRD_PARTY_NOTICES.md` et les textes correspondants dans `licenses/`. Cet index ne remplace pas les notices complètes des distributions des dépendances. Aucun compilateur Slang, pilote Vulkan ni binaire d’exécution CyNNL n’est redistribué dans cet instantané source. Conservez les notices du compilateur si vous redistribuez séparément son paquet.

## Références {#references}

- [Real-time Neural Radiance Caching for Path Tracing](https://research.nvidia.com/publication/2021-06_real-time-neural-radiance-caching-path-tracing), Müller et al., SIGGRAPH 2021 — contexte scientifique du cache de radiance et de l’étalement des chemins.
- [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) — contexte de la contraction des scènes non bornées.
- [Dépôt CyNRC](https://github.com/MrMybal/CyNRC) et [suivi des problèmes](https://github.com/MrMybal/CyNRC/issues).

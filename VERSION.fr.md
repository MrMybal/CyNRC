# CyNRC 0.1.0

Distribution des sources. Cette version identifie la bibliothèque C++ dans `CMakeLists.txt` ; le lecteur documentaire est un composant distinct, **CyDoc 0.2.0**. Aucun SDK précompilé ni aucune release d’application autonome n’accompagne cet instantané.

## Contenu

- Sessions de cache CPU, dispositions de données et fonctions mathématiques C++/Slang correspondantes.
- Résolution des requêtes wavefront Vulkan, consultations inline FP16/vecteurs coopératifs et GI raster avec reconstruction bilatérale.
- Entraînement en ligne par suffixes, amorçage, factorisation de la réflectance, Adam et EMA via CyNNL.
- Configurations Ultra, Balanced et Lite, exemple Cornell Box et benchmarks GPU.
- README anglais/français complets et manuel bilingue hors ligne.

## Limites actuelles

- CyNNL est une dépendance source obligatoire. CMake ne fournit pas encore de paquet install/export.
- Les chemins Vulkan dépendent du pilote, des fonctions activées par l’hôte et du backend CyNNL choisi. Les vecteurs coopératifs sont optionnels.
- La synchronisation des poids inline effectue un aller-retour CPU et expose un instantané. Actualisez-le lorsque des poids d’entraînement plus récents sont nécessaires.
- L’hôte gère le rendu, la durée de vie des ressources, la soumission des files et la synchronisation avec ses passes et images en vol.
- Les mesures de performance et de qualité décrivent la charge fournie, sans couvrir toutes les scènes ni tous les GPU.
- Téléchargez le dépôt complet puis ouvrez `Documentation/Documentation.html` localement. La vue des sources GitHub n’exécute pas la documentation HTML.

Utilisez le [suivi des problèmes](https://github.com/MrMybal/CyNRC/issues) pour les défauts confirmés et les signalements reproductibles.

[English](VERSION.md) · [README](README.fr.md)

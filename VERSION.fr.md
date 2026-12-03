# CyNRC 0.1.0

Distribution des sources. Cette version identifie la bibliothèque C++ dans `CMakeLists.txt` ; le lecteur documentaire est un composant distinct, **CyDoc 0.2.0**. Aucun SDK précompilé ni aucune release d’application autonome n’accompagne cet instantané.

## Contenu

- Sessions de cache CPU, dispositions de données et fonctions mathématiques C++/Slang correspondantes.
- Résolution des requêtes wavefront Vulkan, consultations inline FP16/vecteurs coopératifs et GI raster avec reconstruction bilatérale.
- Entraînement en ligne par suffixes, amorçage, factorisation de la réflectance, Adam et EMA via CyNNL.
- Configurations Ultra, Balanced et Lite, exemple Cornell Box et benchmarks GPU.
- README anglais/français complets et manuel bilingue hors ligne.

## Limites actuelles

- CyNNL 0.3.0 ou plus récent est obligatoire, en dépôt source voisin (par défaut) ou en paquet installé (`CYNRC_USE_INSTALLED_CYNNL=ON`). CyNRC ne fournit pas encore lui-même de paquet install/export.
- Les chemins Vulkan dépendent du pilote, des fonctions activées par l’hôte et du backend CyNNL choisi. Les vecteurs coopératifs sont optionnels.
- Les shaders inline lient les tampons d’entraînement vivants de CyNNL (contrat inline CyNNL) : ni copie ni synchronisation au-delà d’une barrière après l’entraînement.
- L’hôte gère le rendu, la durée de vie des ressources, la soumission des files et la synchronisation avec ses passes et images en vol.
- Les mesures de performance et de qualité décrivent la charge fournie, sans couvrir toutes les scènes ni tous les GPU.
- Téléchargez le dépôt complet puis ouvrez `Documentation/Documentation.html` localement. La vue des sources GitHub n’exécute pas la documentation HTML.

Utilisez le [suivi des problèmes](https://github.com/MrMybal/CyNRC/issues) pour les défauts confirmés et les signalements reproductibles.

[English](VERSION.md) · [README](README.fr.md)

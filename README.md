# Faire ses courses dans le bon ordre : le voyageur de commerce, en 3D

Un problème de recherche opérationnelle que tout le monde rencontre : 7 courses à faire en partant de la maison et en y revenant. Dans quel ordre y aller pour rouler le moins possible ?
La vidéo est une vraie scène 3D rendue par lancer de rayons (bâtiments, rues, parcs, voiture, ombres, éclairage de fin de journée), pas un graphique.

## Le problème et la méthode

- Ville fictive en grille (7 × 7 carrefours), distances en blocs le long des rues (distance de Manhattan).
- Longueur d'une tournée : somme des distances maison → course 1 → … → course 7 → maison. Il y a 7! = 5 040 ordres possibles.
- **Ordre de la liste** : on suit la liste telle qu'on y a pensé.
- **Plus proche voisin** : on va toujours à la course non faite la plus proche.
- **Optimal** : programmation dynamique de Held-Karp sur les sous-ensembles de courses (2⁷ · 7 · 7 opérations), vérifiée contre l'énumération des 5 040 ordres.

## Résultats (`results/resultats.md`)

Instance de la vidéo (maison en (0, 3), 7 courses tirées au hasard avec la graine 3, sans choix d'une configuration favorable) :

| Ordre | Longueur | Distance | Conduite |
|---|---|---|---|
| Liste | 28 blocs | 3,36 km | 6,7 min |
| Plus proche voisin | 20 blocs | 2,40 km | 4,8 min |
| Optimal | 18 blocs | 2,16 km | 4,3 min |

L'ordre optimal raccourcit le trajet de 36 % par rapport à la liste (1,20 km, environ 2 min, 0,08 L d'essence).

Sur 3 000 listes aléatoires de 7 courses (mêmes règles) : économie moyenne de l'ordre optimal sur l'ordre de la liste de 39 % (10e centile 27 %, 90e centile 50 %). Le plus proche voisin économise 33 % en moyenne et reste en moyenne 10 % au-dessus de l'optimum (jusqu'à 58 % au pire).

## Limites à connaître

- Les conversions en km, minutes et litres reposent sur des hypothèses : 120 m par bloc, 30 km/h de moyenne (feux compris), 7 L/100 km. Dans une ville aussi petite, l'économie absolue est modeste (1,2 km) : c'est le pourcentage qui se transpose, l'économie absolue grandit avec les distances.
- Ville fictive, pas une vraie carte : ni sens uniques, ni circulation, ni horaires d'ouverture, ni stationnement.
- Held-Karp est exact mais son coût double à chaque course ajoutée (environ 20 courses au plus) ; au-delà il faut des heuristiques (plus proche voisin suivi de 2-opt, recuit simulé) qui ne garantissent pas l'optimum.
- Les statistiques sur 3 000 listes dépendent de la taille de la grille et de la position de la maison.
- Le rendu 3D est un moteur écrit pour ce projet (lancer de rayons dans un shader WebGL, rendu logiciel dans Chromium) ; la ville est générée procéduralement.

## Lancer

    pip install numpy playwright     # + Chromium pour Playwright et ffmpeg
    python courses_core.py           # résultats d'optimisation et auto-tests
    python render_frames.py render   # rend les images (environ 30 minutes sans GPU)
    python render_frames.py assemble # assemble results/courses_ville.mp4

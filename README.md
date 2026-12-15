# VGLC Pattern Mining

Projet d'analyse de structures de niveaux de jeux vidéo à partir de **The Video Game Level Corpus (VGLC)**.

## Objectif
Le projet recherche des motifs structurels récurrents dans des niveaux de jeux vidéo. Il combine deux approches :
- **Analyse spatiale** : découpage des grilles en fenêtres glissantes, extraction de caractéristiques et regroupement par K-Means.
- **Analyse par graphes** : extraction de caractéristiques topologiques et sémantiques de graphes de donjons, puis regroupement par K-Means.

## Prérequis
- Python 3.10 ou plus récent
- pip
- Les fichiers de données VGLC présents dans `data/TheVGLC/`

## Installation (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Si PowerShell bloque l'activation, utiliser l'invite de commandes :
```bat
.venv\Scripts\activate.bat
```

## Exécution
Depuis le dossier racine du projet :
```powershell
python src/main.py
```
Pour lancer une seule analyse :
```powershell
python src/main.py --mode spatial
python src/main.py --mode graph
```
Les résultats sont enregistrés dans `outputs/`.

## Scripts principaux
| Fichier | Rôle |
|---|---|
| `src/main.py` | Point d'entrée central |
| `src/run_clustering.py` | Pipeline spatial |
| `src/cluster_compare.py` | Extraction, K-Means et comparaison des jeux |
| `src/features.py` | Calcul des caractéristiques des fenêtres |
| `src/legend.py` | Interprétation des symboles via les légendes JSON |
| `src/cluster_graphs.py` | Clustering des graphes de donjons |
| `src/graph_features.py` | Extraction des caractéristiques des graphes |
| `src/audit_graphs.py` | Inspection des fichiers DOT |
| `src/audit_legends.py` | Vérification des légendes |
| `src/inspect_archetypes.py` | Affichage de fenêtres représentatives |
| `src/tune_k.py` | Étude du nombre de clusters |

## Principaux résultats
- `clustered_windows.csv` : fenêtres spatiales et cluster attribué.
- `archetype_summary.csv` : profils moyens des clusters spatiaux.
- `model_explanation.png` : visualisation explicative du clustering spatial.
- `clustered_graphs.csv` : graphes de donjons et cluster attribué.
- `graph_archetype_summary.csv` : profils des clusters de graphes.
- `graph_model_explanation.png` : visualisation du clustering des graphes.

## Méthodologie en bref
1. Lecture des niveaux sous forme de grilles de caractères.
2. Lecture des légendes pour associer les symboles à des rôles.
3. Découpage des niveaux en fenêtres de largeur 16 avec un pas de 8.
4. Calcul de ratios de tuiles et de mesures géométriques.
5. Standardisation des caractéristiques avec `StandardScaler`.
6. Regroupement avec `KMeans` (`random_state=42`, `n_init=20`).
7. Évaluation indicative avec le score de silhouette.
8. Pour les donjons, calcul de mesures de graphes avec NetworkX et sélection du K testé ayant le meilleur score de silhouette.

## Limites connues
- La vérification des symboles montre une couverture particulièrement faible pour Rainbow Islands et MegaMan : une grande partie des cellules de ces jeux n'est pas associée à un rôle par les légendes disponibles. Les ratios de ces jeux doivent donc être interprétés avec beaucoup de prudence.
- Les rôles `walkable` et `collectible` peuvent être identifiés par certaines légendes, mais ils ne sont pas tous inclus dans le vecteur de caractéristiques spatiales actuel.
- Les légendes VGLC ne sont pas toutes uniformes. Certains symboles ne sont pas associés aux catégories utilisées par l'analyse ; les ratios peuvent donc ne pas représenter toutes les tuiles.
- Une légende JSON mal formée de Super Mario Bros est ignorée par le chargeur, qui continue avec les autres fichiers disponibles.
- Le score de silhouette spatial obtenu lors du test est de 0,281 ; le score du meilleur K testé pour les graphes est de 0,183. Ces valeurs indiquent une séparation modérée/faible : les groupes doivent être interprétés comme des similarités exploratoires, pas comme des classes parfaites.
- Les numéros de clusters sont des identifiants techniques. Ils ne constituent pas un classement.
- Les résultats dépendent des jeux inclus, des légendes, des caractéristiques et des paramètres choisis.

## Dépannage
- **Module introuvable** : vérifier que l'environnement virtuel est activé et que `pip install -r requirements.txt` a été exécuté.
- **Données introuvables** : vérifier le dossier `data/TheVGLC/` et les noms de jeux utilisés dans `src/run_clustering.py`.
- **Aucun graphe détecté** : vérifier la présence des fichiers `.dot` dans les dossiers VGLC.
- **Avertissement JSON** : un fichier de légende invalide est ignoré ; vérifier que les autres légendes sont chargées et que l'analyse se termine.

## Crédits et données
The VGLC est distribué sous licence MIT dans le dossier `data/TheVGLC/License.md`. Conserver le fichier de licence avec les données redistribuées.

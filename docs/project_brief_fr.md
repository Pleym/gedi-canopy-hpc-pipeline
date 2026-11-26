# Prompt — Carte de hauteur de canopée GEDI pour l'Europe

## Objectif
Reproduire pour l'Europe la visualisation de NASA GEDI faite pour le Brésil
(@matthewwmullin, nov. 2026) : une carte de hauteur de canopée à partir des
waveforms lidar GEDI, plus une animation qui construit la carte trace par
trace, dans l'ordre des passages de l'ISS.

## Périmètre v1 (pilote)
- Zone : **France métropolitaine** (couverte par GEDI, et LiDAR HD IGN dispo
  pour valider). Extension ensuite au reste de l'Europe **au sud de ~51,6°N**.
- Hors périmètre v1 : le nord de 51,6°N (Scandinavie, Baltes, Benelux nord,
  Allemagne/Pologne nord, UK hors sud) n'a aucun tir GEDI. Lister seulement
  les options (ICESat-2 ATL08, lidar aérien nationaux), sans les coder.
- Période : 2019 → dernière donnée dispo, **feuillage présent uniquement**
  (mai–septembre), sinon les feuillus sortent trop bas.

## Données
- GEDI **L2A version 3** (sortie juillet 2026, sinon V002) : `rh98` = hauteur
  de canopée, `lat_lowestmode`, `lon_lowestmode`, `delta_time`, `beam`,
  `quality_flag`, `degrade_flag`, `sensitivity`.
- Accès : `earthaccess` (compte NASA Earthdata). **Estimer le volume avant de
  télécharger** (les granules font plusieurs Go) ; lire seulement les
  variables utiles avec `h5py`. Comparer avec Google Earth Engine
  (`LARSE/GEDI/...`) si le volume est déraisonnable, et me dire lequel tu
  choisis et pourquoi.
- Validation : MNH LiDAR HD IGN (ou FORMS-H / carte européenne 10 m
  2019–2022) sur quelques dalles forestières.

## Filtres
`quality_flag == 1`, `degrade_flag == 0`, `sensitivity >= 0.95`, mois 5–9,
`rh98` dans [0, 60] m. Justifie tout seuil que tu changes.

## Étapes (s'arrêter et me montrer le résultat à chaque ★)
1. Lister les granules sur la France, estimer le volume. ★
2. Extraire + filtrer → un GeoParquet de points (lon/lat, rh98, delta_time, beam).
3. Contrôle visuel (voir garde-fous). ★
4. Carte statique des points colorés par `rh98` (datashader si > 1 M points).
5. Animation trace par trace (tri par `delta_time`) → MP4.
6. Grille 1 km de moyenne `rh98` en **EPSG:3035** (LAEA Europe).
7. Validation contre LiDAR HD sur 2–3 massifs connus. ★

## Garde-fous de vérification (obligatoires, dans cet ordre)
**Regarder avant de lire les métadonnées.**
1. Tracer les tirs GEDI et les frontières sur **le même axe, coordonnées
   brutes, axes visibles**. Attendu : x ≈ -5…10, y ≈ 41…51,6 pour la France.
   Si ce n'est pas le cas, stop : ne rien coder de plus.
2. Zoomer à l'échelle d'un massif (Landes, Fontainebleau) avec le MNH IGN
   en dessous : les tirs hauts doivent tomber sur la forêt.
3. Afficher CRS **et** bounds avant/après chaque reprojection (`to_crs`,
   jamais `set_crs` pour reprojeter). Vérifier l'ordre lon/lat à la création
   des points depuis les tableaux HDF5.
4. Comptage de lignes à chaque filtre et jointure (tirs bruts → qualité →
   sensibilité → saison → forêt), journalisé.
5. Compter NaN / valeurs de remplissage (-9999) avant tout calcul.
6. Plausibilité annoncée **avant** de regarder : `rh98` forêt médiane
   ~15–25 m, > 50 m suspect. Aires et grilles en EPSG:3035, jamais en 3857
   (3857 = affichage web seulement).
7. Un point vérifié à la main de bout en bout contre le MNH LiDAR HD.
8. Axes masqués **uniquement** à l'export final.

## Contraintes de code
Python, le plus simple qui marche : `earthaccess`, `h5py`, `geopandas`,
`matplotlib`/`datashader`, `ffmpeg`. Pas d'abstraction inutile, peu de
fichiers. Un check exécutable (assert) par étape non triviale.

## Livrables
- Scripts reproductibles + `README` (comment relancer).
- `gedi_france.parquet`, carte PNG, animation MP4, grille 1 km GeoTIFF.
- Note de validation : biais et MAE de GEDI `rh98` vs LiDAR HD.

## Avant de coder, pose-moi tes questions sur
la zone exacte, la période, et le budget disque/temps de téléchargement.

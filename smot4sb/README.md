# SMOTP4SB (MVA2027) — détection/tracking d'oiseaux avec les modèles de ce repo

Sous-projet pour adapter les architectures de `ultralytics-osias` (Y11, Y11GL, Y11GLCCP, Y11CCP, Y11CCPSCC, Y11SCC, Y11T, ...)
au challenge SMOTP4SB (Small Multi-Object Tracking and Prediction for Spotting Birds, MVA2027).

Challenge : https://www.mva-org.jp/mva2027/challenge/
Repo baseline officiel : https://github.com/IIM-TTIJ/MVA2027-SMOTP4SB

## Structure

- `baseline/` — clone du repo officiel (TrackEval SO-HOTA, scripts de soumission, docs Track 1/2, submodule YOLOv8-SMOT). Ne pas modifier directement : sert de référence et d'outils d'évaluation.
- `data/` — dataset SMOTP4SB (vidéos + annotations), téléchargé depuis les liens Google Drive du README du baseline.
- `configs/` — fichiers `*.yaml` dataset au format Ultralytics (générés depuis les annotations COCO du challenge).
- `scripts/` — scripts de conversion :
  - `coco_to_yolo.py` — convertit les annotations COCO du challenge en labels YOLO (`.txt`).
  - `track_to_motchallenge.py` — convertit les sorties de tracking (Ultralytics) en fichiers MOT (`frame, id, x, y, w, h, conf`) attendus par `baseline/evaluation/` (SO-HOTA).
- `runs/` — sorties d'entraînement/tracking locales à ce sous-projet.
- `submissions/` — archives prêtes à soumettre (Track 1 : zip de `.txt` par séquence ; Track 2 : archives prediction/tracking).

## Flux de travail prévu

1. Convertir les annotations COCO du challenge en YOLO (`scripts/coco_to_yolo.py`) → `data/` + `configs/smotp4sb.yaml`.
2. Entraîner un modèle de `ultralytics-osias` (ex: Y11GLCCP) sur ce yaml via `train.py` du repo parent.
3. Tracker (ByteTrack/BoT-SORT Ultralytics) sur les séquences de validation/test.
4. Convertir les résultats en MOT (`scripts/track_to_motchallenge.py`) → `submissions/`.
5. Évaluer en local avec `baseline/evaluation/` (SO-HOTA) avant soumission sur CodaBench.

## Note

`smot4sb/baseline/` est un clone git indépendant (pas un submodule du repo parent) — `git status` à la racine
du repo le voit comme un dossier non suivi unique ; pas d'action requise sauf si on veut l'ajouter en vrai
submodule git plus tard.

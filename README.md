# Projet 11 — Détection du non-port du casque et des EPI en usine (IA Sécurité)

Chaîne complète **YOLO (personnes) → CNN (casque / gilet portés) → règles de conformité → alertes**,
avec suivi des personnes, statistiques par zone, tableau de conformité, vidéo annotée et application
temps réel (webcam) fonctionnant sur CPU Intel sans GPU NVIDIA.

> **Intégrité** : aucun résultat n'est inventé. Les métriques, graphiques et livrables sont produits
> uniquement à partir des fichiers générés par le notebook Kaggle (`ppe_artifacts.zip`) et par les scripts
> locaux. Les générateurs refusent les résultats de smoke-test.

## Architecture

```
webcam / vidéo / image
  └─ 1. YOLOv8n fine-tuné SH17 (classe person) + ByteTrack (IDs temporaires)
      └─ 2. ROI : recadrage de chaque personne (+10 %), letterbox 224, normalisation ImageNet
          └─ 3. MobileNetV3-Small multi-label : P(casque porté), P(gilet porté)
              └─ 4. Association 1 recadrage = 1 personne ; lissage temporel par track
                  └─ 5. Règles par zone : seuils bas/haut calibrés + visibilité
                         → CONFORME (vert) / NON CONFORME (rouge) / INDÉTERMINÉ (jaune)
                      └─ 6. Annotation, alertes dédupliquées, statistiques par zone, CSV, vidéo
```

Choix détaillés et justifiés : [`PLAN.md`](PLAN.md). Licences : [`docs/LICENCES.md`](docs/LICENCES.md).

| Dossier | Contenu |
|---|---|
| `ppe/` | package partagé (constantes, prétraitement, CNN, détecteur, conformité, suivi, événements, zones, vidéo) |
| `ppe/training/` | préparation SH17, split anti-fuite, entraînement/évaluation (exécuté par le notebook) |
| `notebooks/train_ppe.ipynb` | notebook Kaggle autonome **généré** par `scripts/build_notebook.py` (embarque `ppe/`) |
| `apps/streamlit_app.py` | application principale (webcam temps réel, images, vidéo, tableau de bord) |
| `apps/webcam_opencv.py` | application webcam OpenCV autonome (repli) |
| `scripts/` | import des artefacts, inférence CLI, benchmark CPU, export OpenVINO, démo, livrables |
| `configs/default.yaml` | seuils, zones et EPI requis par zone, paramètres de suivi et d'alerte |
| `tests/` | 39 tests unitaires et d'intégration (pytest) |
| `livrables/` | rapport, présentation, script oral, vidéo annotée, tableaux (générés après entraînement) |

## Installation (Windows 11, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest            # vérifie l'installation (télécharge yolov8n.pt, 6 Mo, au premier lancement)
```
Versions exactes testées : `requirements-lock.txt`.

## 1. Entraînement sur Kaggle (GPU gratuit)

1. kaggle.com → *Create* → *New Notebook* → *File* → *Import Notebook* → `notebooks/train_ppe.ipynb`.
2. Panneau *Settings* : **Accelerator = GPU** (T4 ou P100), **Internet = On**.
3. **Run All** (ou *Save Version* → *Save & Run All* pour exécuter en arrière-plan).
   Le dataset SH17 est récupéré automatiquement par `kagglehub` (sans identifiant).
   S'il ne l'est pas : *Add Input* → rechercher `sh17-dataset-for-ppe-detection` → *Add*, puis relancer.
4. Télécharger `/kaggle/working/ppe_artifacts.zip` (onglet *Output*).

Le notebook vérifie l'intégrité et la correspondance des classes, réalise un split groupé sans fuite,
entraîne YOLOv8n puis MobileNetV3-Small, mesure mAP/IoU/P/R/F1, matrices de confusion, ROC, conformité de
bout en bout et vitesse, puis exporte l'archive. Chaque étape est reprenable (`state.json`, `last.pt`).

Vérifier le notebook localement sans GPU (mini-dataset synthétique, résultats **non significatifs**) :
```powershell
python scripts/smoke_test_notebook.py
```

## 2. Import des modèles entraînés

```powershell
python scripts/import_artifacts.py C:\chemin\vers\ppe_artifacts.zip
```
Contrôles : chemins de l'archive, SHA-256 du manifeste, fichiers obligatoires, **empreinte du code partagé**
(prétraitement/architecture/classes identiques à l'entraînement), chargement et inférence des deux modèles.
Puis, optionnel mais recommandé sur Intel (Iris Xe) :
```powershell
python scripts/export_openvino.py      # YOLO → OpenVINO (utilisé automatiquement, iGPU si disponible)
python scripts/benchmark_cpu.py        # mesure réelle → results/benchmark_cpu.json
```

## 3. Lancer l'application

```powershell
streamlit run apps/streamlit_app.py
```
Onglets : **Webcam temps réel** (DÉMARRER / ARRÊTER, enregistrement, alertes, statistiques par zone, exports),
**Images**, **Vidéo**, **Tableau de bord** (historique réel), **Modèles & résultats**.
Sans modèles importés, l'application fonctionne en **mode partiel** clairement signalé
(YOLOv8n COCO, pas de CNN ⇒ toutes les personnes « indéterminées ») ; aucun résultat n'est simulé.

Repli si la webcam ne passe pas par le navigateur :
```powershell
python apps/webcam_opencv.py --zone "Batiment A - Production"   # q quitter, r enregistrer, z zone, s capture
```

Inférence en ligne de commande :
```powershell
python scripts/run_inference.py chemin\image.jpg
python scripts/run_inference.py chemin\video.mp4 --zone "Batiment B - Logistique"
```

## 4. Livrables finaux (après import des artefacts)

```powershell
python scripts/make_demo.py chemin\video_usine.mp4 --source "Pexels — auteur, URL, licence Pexels" --zones-split
python scripts/make_deliverables.py     # rapport DOCX+PDF (4 pages, vérifié), PPTX ~10 diapos + script oral
```
Renseigner d'abord les auteurs dans `livrables/meta.yaml`.

## Gestion des cas difficiles

* **Porté ≠ présent** : labels dérivés de la géométrie casque↔tête de *la même personne* ; le CNN voit la personne entière.
* **Occlusion / tête hors champ / personne trop petite / détection peu sûre** : une absence ne peut pas être affirmée → *indéterminé*.
* **Faible confiance** : bande d'incertitude [t_bas, t_haut] calibrée sur la validation.
* **Vidéo** : une personne suivie = une ligne du tableau ; alerte seulement si la non-conformité persiste
  (5 images) ; une alerte par personne et par EPI manquant (réarmement 30 s).

## Limites connues
Gants non traités (extension future) ; U-Net (option du sujet) non implémenté ; SH17 = photos Pexels
(écart de domaine avec des caméras d'usine) ; labels « porté » dérivés géométriquement.

## Dépannage
* *Webcam noire dans le navigateur* : autoriser la caméra (Windows → Confidentialité → Caméra), fermer Teams/Zoom, ou utiliser `apps/webcam_opencv.py`.
* *Premier traitement lent* : les modèles sont préchauffés au chargement (~10 s une seule fois).
* *Notebook Kaggle sans GPU* : vérifier *Accelerator* et le quota GPU hebdomadaire.

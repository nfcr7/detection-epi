# PLAN — Projet 11 : Détection du non-port du casque et des EPI en usine

Source de vérité : sujet officiel « Projet 11 » (`Projets master SIDA11.pdf`, p. 11).

> Chaîne imposée : **détection des personnes (YOLO/SSD) → classification casque/gilet (CNN) → alerte**,
> statistiques par zone (bâtiment A, B…), U-Net optionnel.
> Livrables officiels : vidéo rouge/vert, tableau de conformité, rapport sécurité.

---

## Phase A — Analyse de l'environnement et faisabilité

| Élément | Constat (vérifié le 2026-11-22) | Conséquence |
|---|---|---|
| OS | Windows 11 Pro 22621 | Scripts PowerShell + chemins `pathlib` |
| CPU | Intel Core i7-1165G7 (4c/8t), 15,7 Go RAM | Inférence CPU : modèles « nano/small » |
| GPU | Intel Iris Xe, **pas de CUDA** | Entraînement sur **Kaggle GPU** ; option OpenVINO en local |
| Python | 3.11 et 3.14 installés | venv `.venv` en **3.11** (3.14 non supporté par PyTorch/Ultralytics de façon fiable) |
| Office | Microsoft Word présent | Conversion DOCX → PDF via `docx2pdf` |

**Faisabilité** : l'entraînement YOLO sur ~8 000 images haute résolution n'est pas réaliste sur CPU →
Kaggle (T4/P100 gratuit, sous réserve de quota). L'inférence YOLOv8n + MobileNetV3-Small sur CPU
est faisable en temps quasi réel (objectif ≥ 8 FPS en 640 px, à mesurer — pas d'estimation présentée comme résultat).

## Phase B — Datasets et architecture

### Datasets candidats (métadonnées lues via l'API publique Kaggle et les dépôts officiels)

| | **SH17** (retenu) | Construction Site Safety (Roboflow) | Safety Helmet Detection (Hard Hat Workers) |
|---|---|---|---|
| Source | github.com/ahmadmughees/SH17dataset · kaggle `mugheesahmad/sh17-dataset-for-ppe-detection` · arXiv 2407.04590 | kaggle `snehilsanyal/construction-site-safety-image-dataset-roboflow` (collection Roboflow Universe) | kaggle `andrewmvd/hard-hat-detection` (crédit Make ML) |
| Licence | **CC BY-NC-SA 4.0** (+ licence Pexels des images) | CC BY 4.0 | CC0 : Public Domain |
| Classes | 17 : Person, Head, Face, Glasses, Face-mask-medical, Face-guard, Ear, Earmuffs, Hands, **Gloves**, Foot, Shoes, **Safety-vest**, Tools, **Helmet**, Medical-suit, Safety-suit | 10 : Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle | 3 : Helmet, Person, Head |
| Images | 8 099 (75 994 instances) | non indiqué dans la description (fichiers `count.csv` fournis) | 5 000 |
| Annotations | YOLO txt + VOC xml, `train_files.txt` / `val_files.txt` | YOLOv8 txt, splits fournis | PASCAL VOC |
| Taille | ~14,2 Go | ~228 Mo | ~1,3 Go |
| Contexte | industrie / manufacture (requêtes « manufacturing worker », « industrial worker ») | chantiers BTP | chantiers, pas de gilet |
| Compatibilité YOLO + CNN | **Excellente** : boîtes Person + Head + Helmet + Safety-vest → labels « porté » dérivables par personne | Bonne (classes négatives NO-*), mais export Roboflow (risque de copies augmentées dans les splits), pas d'usine | Partielle : pas de gilet |

**Choix : SH17.** C'est le seul des trois qui (1) correspond au contexte « usine », (2) annote à la fois
les personnes, les têtes, les casques, les gilets (et les gants), ce qui permet de construire
proprement des labels **« casque porté »** (et non « casque présent dans l'image »), (3) est accessible
depuis un notebook Kaggle sans identifiants (`kagglehub`). Licence non commerciale : compatible avec un
projet universitaire ; les poids entraînés sont des dérivés, partagés sous les mêmes conditions (CC BY-NC-SA).

**Fuites de données** : les images Pexels proviennent souvent de séances photo (séries quasi identiques).
Le notebook calcule un **dHash 64 bits** par image, regroupe les quasi-doublons (distance de Hamming ≤ 6,
union-find) et réalise un **split groupé** train/val/test (70/15/15). Le nombre de groupes qui
chevauchent le split officiel est mesuré et rapporté (analyse réelle, non supposée).

**Attention — indices de classes** : l'ordre de la liste du README (1. Person … 17. Safety-suit) ne
correspond pas aux indices des fichiers YOLO. Le fichier officiel `sh17.yaml` (branche `master`) donne :
`0 person, 1 ear, 2 ear-mufs, 3 face, 4 face-guard, 5 face-mask, 6 foot, 7 tool, 8 glasses, 9 gloves,
10 helmet, 11 hands, 12 head, 13 medical-suit, 14 shoes, 15 safety-suit, 16 safety-vest`.
Le notebook contrôle cette correspondance sur les données (têtes contenues dans les personnes, casques
recouvrant des têtes) avant tout entraînement.

### Labels du CNN (absents tels quels → dérivés et vérifiés)

Pour chaque boîte `Person` (vérité terrain) :
- **casque = 1** si une boîte `Helmet` recouvre une boîte `Head` appartenant à cette personne
  (Head ⊂ Person, IoA ≥ 0,7 ; ≥ 50 % du casque dans la « zone de tête » = boîte tête élargie de 60 % vers
  le haut et 25 % sur les côtés, ce qui couvre les deux conventions d'annotation : tête incluant le casque
  ou tête tracée sous le casque) ;
  **casque = 0** si la tête est visible et qu'aucun casque ne la recouvre ;
  **inconnu (-1, masqué dans la perte)** si aucune tête n'est visible (occlusion, dos…).
- **gilet = 1** si une boîte `Safety-vest` est contenue à ≥ 60 % dans la personne ; **0** si aucun gilet
  ne la recouvre ; **inconnu** si recouvrement ambigu (entre 20 % et 60 %).
- personnes trop petites (< 48 px de haut) exclues.

Vérification : statistiques des labels, planche d'exemples visuels par classe exportée dans l'archive,
tests unitaires de la règle d'association.

### Architectures comparées

| Option | Principe | + | − | Décision |
|---|---|---|---|---|
| 1. YOLO multi-classe EPI seul | YOLO détecte casques/gilets/personnes, association géométrique | Rapide, simple | Ne respecte pas la chaîne YOLO→CNN du sujet ; « présence » ≠ « porté » ; heuristique d'association en inférence | Non retenue |
| 2. SSD-MobileNet personnes + CNN | SSD (torchvision) + CNN | Léger | mAP inférieure, moins d'outillage (tracking, export) | Non retenue |
| **3. YOLOv8n personnes + MobileNetV3-Small multi-label** | YOLO fine-tuné sur SH17 (classe Person), CNN sur le recadrage de chaque personne → P(casque porté), P(gilet porté) | Conforme au sujet ; l'association personne↔EPI est **par construction** ; CPU-friendly ; tracking ByteTrack intégré | Personnes qui se chevauchent : le recadrage contient des voisins | **Retenue** |

### Architecture retenue

```
Image / vidéo / webcam
   │
   ▼
[1] YOLOv8n (fine-tuné SH17, classe person) + ByteTrack (IDs temporaires)
   │  boîtes personnes + score + track_id
   ▼
[2] Extraction ROI : recadrage personne + marge 10 %, letterbox 224×224, normalisation ImageNet
   ▼
[3] CNN MobileNetV3-Small (ImageNet) → 2 sorties sigmoïdes : casque_porté, gilet_porté
   ▼
[4] Association : 1 prédiction CNN ↔ 1 personne (même ROI) ; lissage temporel par track (moyenne glissante)
   ▼
[5] Règles de conformité (EPI requis par zone) avec seuils bas/haut :
      p ≥ t_haut → porté ; p ≤ t_bas → absent ; sinon incertain
      visibilité insuffisante (boîte trop petite, tronquée, confiance YOLO faible) → INDÉTERMINÉ
      absent ⇒ NON CONFORME (rouge) ; incertain ⇒ INDÉTERMINÉ (jaune) ; sinon CONFORME (vert)
   ▼
[6] Annotation (boîtes, ID, EPI manquants, confiance, FPS)
   ▼
[7] Événements dédupliqués (1 alerte par track et par infraction, délai de réarmement),
    statistiques par zone, export CSV, vidéo annotée
```

Gants : annotés dans SH17 mais petits et souvent invisibles ; **documentés comme extension future**
(non requis par défaut). U-Net : non implémenté (optionnel, pas de bénéfice démontré pour la conformité).

## Phase C — Environnement et dépôt
- venv Python 3.11, PyTorch CPU, `requirements.txt`, `pyproject.toml`.
- Package `ppe/` partagé entre l'application locale et le notebook (le notebook est **généré**
  par `scripts/build_notebook.py` en y embarquant le code de `ppe/` → architecture, classes et
  prétraitement identiques par construction).

**Validation** : `python -c "import ppe"` ; `pytest` passe.

## Phase D — Implémentation YOLO + CNN
Modules : `config`, `preprocess`, `cnn`, `detector`, `classifier`, `compliance`, `tracking/events`,
`zones`, `annotate`, `pipeline`, `labels` (dérivation SH17), `splitting` (dHash, split groupé), `metrics`.

**Validation** : tests unitaires (règles, association, dédoublonnage, IoU/mAP, split sans fuite) ;
test d'intégration du pipeline sur image et vidéo courte.

## Phase E — Entraînement et évaluation (Kaggle)
Notebook unique `notebooks/train_ppe.ipynb` : installation, GPU, téléchargement `kagglehub`,
vérification d'intégrité, prétraitement (réduction à 1280 px), split groupé, entraînement YOLOv8n
(reprise `last.pt`), extraction des recadrages, entraînement CNN (reprise de checkpoint, ETA),
évaluation (mAP50, mAP50-95, IoU moyen, P/R/F1, matrices de confusion, ROC, courbes),
évaluation de bout en bout de la conformité, vitesse d'inférence, export `ppe_artifacts.zip`.
Mode `SMOKE_TEST` exécutable localement sur CPU pour vérifier le code (résultats non significatifs,
jamais utilisés dans le rapport).

**Validation** : smoke-test local OK ; puis exécution réelle sur Kaggle (**action utilisateur**).

## Phase F — Intégration et application
- `scripts/import_artifacts.py` : extraction, validation (hash, schéma, chargement des modèles), intégration dans `models/`.
- `apps/streamlit_app.py` : webcam temps réel (streamlit-webrtc, fonction principale), image, vidéo ;
  zones, historique, statistiques, export CSV, vidéo annotée. Mode « démo » (modèles non entraînés)
  explicitement signalé et séparé.
- `apps/webcam_opencv.py` : application OpenCV autonome (repli).

**Validation** : lancement de l'app, traitement d'une image et d'une vidéo, export CSV/vidéo.

## Phase G — Tests et optimisation
- Benchmark CPU (`scripts/benchmark_cpu.py`) PyTorch vs OpenVINO, mesures réelles.
- Classification CNN par track toutes les k images ; modèles chargés une seule fois.

## Phase H — Livrables (`livrables/`)
Après retour de `ppe_artifacts.zip` : vidéo annotée réelle, tableau de conformité (CSV/XLSX),
graphiques, rapport 4 pages (DOCX + PDF), présentation ~10 slides (PPTX) + script oral, README.
Structures préparées avant l'entraînement, **remplies uniquement avec les résultats réels**.

## État d'avancement (mis à jour le 2026-11-22)

| Phase | État | Vérification effectuée |
|---|---|---|
| A, B | ✅ | Environnement inspecté ; datasets vérifiés via API Kaggle + `sh17.yaml` |
| C | ✅ | venv 3.11, dépendances installées, `requirements-lock.txt` |
| D | ✅ | 39 tests pytest (unitaires + intégration pipeline image/vidéo + app Streamlit) |
| E (code) | ✅ | Notebook **exécuté de bout en bout** en local (SMOKE_TEST, CPU, dataset synthétique) ; archive validée par `import_artifacts.py` |
| E (entraînement réel) | ⏳ | **Action utilisateur** : exécuter `train_ppe.ipynb` sur Kaggle GPU |
| F | ✅ (mode partiel) | App Streamlit testée (AppTest) ; webcam réelle testée via l'app OpenCV : 11,4 FPS mesurés (YOLOv8n COCO, PyTorch CPU) |
| G | ✅ partiel | Mesure locale YOLOv8n 640 px : PyTorch CPU ~51 ms, OpenVINO CPU ~38 ms, OpenVINO iGPU Iris Xe ~21 ms ⇒ OpenVINO-iGPU par défaut si exporté ; préchauffage (1re image 10,8 s → supprimée) |
| H | ⏳ | Générateurs rapport/présentation testés en brouillon (4 pages, 10 diapos) ; finalisation après `ppe_artifacts.zip` + vidéo de démo |

## Règles d'intégrité
- Aucune métrique, courbe ou résultat inventé ; toute valeur du rapport provient d'un fichier de l'archive.
- Toute étape déclarée terminée a été exécutée et vérifiée.

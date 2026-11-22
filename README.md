<a id="readme-top"></a>

<!-- BADGES -->
<div align="center">

[![Python][python-shield]][python-url]
[![PyTorch][pytorch-shield]][pytorch-url]
[![Ultralytics][yolo-shield]][yolo-url]
[![Streamlit][streamlit-shield]][streamlit-url]
[![OpenVINO][openvino-shield]][openvino-url]
[![Tests][tests-shield]](#tests)

</div>

<!-- EN-TÊTE -->
<br />
<div align="center">
  <img src="docs/images/logo.svg" alt="Logo" width="96" height="96">

  <h2 align="center">Détection du non-port du casque et des EPI en usine</h2>

  <p align="center">
    YOLOv8n détecte et suit les personnes, un CNN MobileNetV3 vérifie le casque et le gilet <i>portés</i>,
    puis des règles par zone déclenchent des alertes — en temps réel, sur un PC portable sans GPU NVIDIA.
    <br />
    <a href="PLAN.md"><strong>Lire la conception détaillée »</strong></a>
    <br />
    <br />
    <a href="#démarrage-rapide">Installer</a>
    &middot;
    <a href="#utilisation">Utiliser</a>
    &middot;
    <a href="#résultats">Résultats</a>
    &middot;
    <a href="livrables/">Livrables</a>
  </p>
</div>

<!-- SOMMAIRE -->
<details>
  <summary>Sommaire</summary>
  <ol>
    <li><a href="#à-propos">À propos</a>
      <ul>
        <li><a href="#fonctionnalités">Fonctionnalités</a></li>
        <li><a href="#technologies">Technologies</a></li>
        <li><a href="#architecture">Architecture</a></li>
      </ul>
    </li>
    <li><a href="#résultats">Résultats</a></li>
    <li><a href="#démarrage-rapide">Démarrage rapide</a>
      <ul>
        <li><a href="#prérequis">Prérequis</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#utilisation">Utilisation</a></li>
    <li><a href="#entraînement-sur-kaggle">Entraînement sur Kaggle</a></li>
    <li><a href="#structure-du-projet">Structure du projet</a></li>
    <li><a href="#feuille-de-route">Feuille de route</a></li>
    <li><a href="#limites">Limites</a></li>
    <li><a href="#licences">Licences</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#remerciements">Remerciements</a></li>
  </ol>
</details>

---

## À propos

<div align="center">
  <img src="results/kaggle/examples/test_03_pexels-photo-4492077.jpg" alt="Prédiction réelle sur une image test SH17" width="720">
  <br />
  <sub>Prédiction réelle du pipeline sur une image test SH17 : rouge = non conforme, jaune = indéterminé (détection peu sûre).</sub>
</div>
<br />

Projet 11 du module **Traitement du Signal et des Images** (Master Data Science & IA). Dans une usine, un casque
**posé sur une table** n'est pas un casque **porté**. Le système distingue les deux : il ne cherche pas des objets
dans l'image, il juge **chaque personne** détectée.

> **Intégrité des résultats** — aucun chiffre n'est inventé. Toutes les métriques, figures et livrables sont
> générés à partir des fichiers produits par le notebook d'entraînement Kaggle et par les scripts locaux ;
> les générateurs refusent les résultats de test technique (smoke-test).

### Fonctionnalités

- 🎥 **Webcam en temps réel** dans le navigateur (Streamlit + WebRTC), plus modes **image** et **vidéo**
- 🟩🟥🟨 **Statut à trois états** : conforme, non conforme, indéterminé (tête hors champ, personne trop petite, détection peu sûre)
- 🆔 **Suivi des personnes** (ByteTrack) et **alertes dédupliquées** : une alerte par personne et par EPI manquant
- 🏭 **Zones** (bâtiments A, B, C, parking) avec des EPI requis différents par zone
- 📊 **Tableau de bord** : statistiques par zone, historique, export CSV, vidéo annotée
- ⚡ **OpenVINO** sur CPU / iGPU Intel Iris Xe, avec repli automatique sur PyTorch
- 🔁 **Notebook Kaggle reproductible** : split sans fuite, reprise après coupure, archive vérifiée par empreinte SHA-256

### Technologies

* [![PyTorch][pytorch-shield]][pytorch-url] — entraînement et inférence du CNN (torchvision)
* [![Ultralytics][yolo-shield]][yolo-url] — détection YOLOv8n et suivi ByteTrack
* [![OpenVINO][openvino-shield]][openvino-url] — accélération de l'inférence sur matériel Intel
* [![Streamlit][streamlit-shield]][streamlit-url] — application web temps réel (streamlit-webrtc)
* [![OpenCV][opencv-shield]][opencv-url] — vidéo, annotation, application de repli
* [![Kaggle][kaggle-shield]][kaggle-url] — entraînement sur GPU T4 gratuit

### Architecture

```mermaid
flowchart LR
    A[Webcam / vidéo / image] --> B[YOLOv8n<br/>personnes + ByteTrack]
    B --> C[Recadrage de chaque<br/>personne 224×224]
    C --> D[MobileNetV3-Small<br/>P casque porté · P gilet porté]
    D --> E[Lissage temporel<br/>par identifiant]
    E --> F{Règles de la zone<br/>+ visibilité}
    F -->|vert| G[Conforme]
    F -->|rouge| H[Non conforme → alerte]
    F -->|jaune| I[Indéterminé]
```

**Pourquoi ce découpage ?** Le CNN voit une personne à la fois : l'association EPI ↔ personne est faite par
construction, sans heuristique de position. Les labels « porté » sont dérivés de la géométrie casque ↔ tête de
la même personne dans SH17 (règles détaillées dans [`PLAN.md`](PLAN.md)).

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Résultats

Mesurés sur le **split test** (jamais vu à l'entraînement), après un split groupé par quasi-doublons
(0 groupe à cheval entre train et test, contre 8 dans le split officiel). Entraînement : GPU Tesla T4,
SH17 complet (8 099 images).

| Détection des personnes | AP50 | AP50-95 | Précision | Rappel | IoU moyen |
|---|:-:|:-:|:-:|:-:|:-:|
| YOLOv8n COCO (sans fine-tuning) | 0,857 | 0,663 | 0,874 | 0,815 | 0,887 |
| YOLOv8n fine-tuné SH17 | 0,854 | 0,656 | 0,889 | 0,818 | 0,886 |

| Classification (CNN) | Précision | Rappel | F1 | AUC ROC |
|---|:-:|:-:|:-:|:-:|
| Casque porté | 0,767 | 0,710 | 0,737 | 0,970 |
| Gilet porté | 0,683 | 0,549 | 0,609 | 0,962 |

| De bout en bout (1 922 personnes) | Valeur |
|---|:-:|
| Infractions détectées (rappel) | 86,1 % |
| Alertes justifiées (précision, statut connu) | 99,3 % |
| Personnes conformes reconnues | 16 / 35 |
| Personnes non détectées | 12,4 % |

| Vitesse sur le PC cible (i7-1165G7, sans GPU NVIDIA) | Détection | Total / image | FPS |
|---|:-:|:-:|:-:|
| PyTorch CPU | 150 ms | 250 ms | 4,0 |
| OpenVINO | 47 ms | 131 ms | 7,6 |

> **À lire avec recul.** Le fine-tuning de YOLO n'apporte pas de gain mesurable sur la classe personne.
> SH17 est très déséquilibré (98 % de personnes non conformes) : la précision des alertes en profite, et les
> personnes conformes, rares, sont le point faible. Courbes, matrices de confusion et fichiers bruts :
> [`results/kaggle/`](results/kaggle/).

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Démarrage rapide

### Prérequis

* Windows 11 (testé), Linux ou macOS
* Python **3.11**
* Une webcam pour le mode temps réel (facultatif)

### Installation

1. Cloner le dépôt
   ```sh
   git clone https://github.com/nfcr7/projet11-detection-epi.git
   cd projet11-detection-epi
   ```
2. Créer l'environnement virtuel
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```
3. Installer PyTorch (version CPU) puis les dépendances
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
4. *(Recommandé sur Intel)* Exporter le détecteur vers OpenVINO
   ```powershell
   python scripts/export_openvino.py
   ```
5. Vérifier l'installation
   ```powershell
   python -m pytest
   ```

Les modèles entraînés (`models/yolo_person.pt`, `models/cnn_ppe.pt`) sont inclus dans le dépôt.
Versions exactes testées : [`requirements-lock.txt`](requirements-lock.txt).

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Utilisation

**Application principale**

```powershell
python -m streamlit run apps/streamlit_app.py
```

Puis ouvrir <http://localhost:8501>. Onglets : **Webcam temps réel** (démarrer / arrêter, enregistrement,
alertes, statistiques), **Images**, **Vidéo**, **Tableau de bord**, **Modèles & résultats**.
Dans la barre latérale, choisir le moteur **openvino** pour la meilleure vitesse.

**Application webcam autonome** (si la webcam ne passe pas par le navigateur)

```powershell
python apps/webcam_opencv.py --zone "Batiment A - Production"   # q quitter · r enregistrer · z zone · s capture
```

**Ligne de commande**

```powershell
python scripts/run_inference.py chemin\image.jpg
python scripts/run_inference.py chemin\video.mp4 --zone "Batiment B - Logistique"
```

**Configuration** : seuils, zones et EPI requis par zone dans [`configs/default.yaml`](configs/default.yaml).

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Entraînement sur Kaggle

1. Sur kaggle.com : *Create → New Notebook → File → Import Notebook* → [`notebooks/train_ppe.ipynb`](notebooks/train_ppe.ipynb)
2. Panneau *Settings* : **Accelerator = GPU T4 x2** (pas P100), **Internet = On** (compte vérifié par téléphone)
3. *Add Input* → rechercher **SH17 Dataset for PPE Detection** → *Add*
4. **Run All** (environ 1 h), puis télécharger `ppe_artifacts.zip` dans l'onglet *Output*
5. Importer l'archive en local (vérification du manifeste SHA-256 et de l'empreinte du code) :
   ```powershell
   python scripts/import_artifacts.py C:\chemin\vers\ppe_artifacts.zip
   python scripts/benchmark_cpu.py
   ```

La première cellule du notebook diagnostique le GPU, Internet, le disque et le dataset, et explique quoi
corriger. Pour tester le notebook en local sans GPU : `python scripts/smoke_test_notebook.py`
(mini-dataset synthétique, résultats non significatifs).

**Livrables** (rapport DOCX/PDF de 4 pages, présentation, script oral) :

```powershell
python scripts/make_demo.py chemin\video.mp4 --source "Pexels — auteur, URL, licence" --zones-split
python scripts/make_deliverables.py
```

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Structure du projet

```
├── apps/                  # application Streamlit + application webcam OpenCV
├── configs/default.yaml   # seuils, zones, suivi, alertes
├── docs/                  # licences, images du README
├── livrables/             # rapport, présentation, script oral (générés)
├── models/                # modèles entraînés (YOLO personnes, CNN EPI)
├── notebooks/             # notebook Kaggle autonome (généré par scripts/build_notebook.py)
├── ppe/                   # package partagé : prétraitement, CNN, détecteur, conformité, suivi, zones
│   └── training/          # préparation SH17, split anti-fuite, entraînement, évaluation
├── results/kaggle/        # métriques, courbes, matrices de confusion, provenance
├── scripts/               # import, inférence, benchmark, export OpenVINO, démo, livrables
└── tests/                 # 39 tests unitaires et d'intégration (pytest)
```

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Feuille de route

- [x] Labels « porté » dérivés de SH17, contrôle empirique des indices de classes
- [x] Split groupé sans fuite (dHash + union-find)
- [x] Fine-tuning YOLOv8n et entraînement MobileNetV3-Small sur Kaggle
- [x] Statut à trois états, suivi, alertes dédupliquées, zones
- [x] Application Streamlit temps réel et export OpenVINO
- [ ] Vidéo de démonstration annotée et livrables finaux
- [ ] Rééquilibrage des personnes conformes (classe rare)
- [ ] Détection des gants et des chaussures de sécurité
- [ ] Adaptation de domaine sur de vraies caméras d'usine
- [ ] Floutage des visages (RGPD) et quantification INT8

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Limites

- Photos SH17 (Pexels) ≠ caméras de surveillance : une validation sur site reste nécessaire.
- Labels « porté » dérivés géométriquement : erreurs possibles dans les foules.
- Gants annotés mais non traités ; segmentation U-Net (option du sujet) non implémentée.

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Licences

Projet académique. Licences des composants détaillées dans [`docs/LICENCES.md`](docs/LICENCES.md) :

| Composant | Licence |
|---|---|
| Dataset SH17 | CC BY-NC-SA 4.0 (usage non commercial ; images Pexels) |
| Ultralytics YOLOv8 | AGPL-3.0 |
| PyTorch, torchvision, OpenCV, Streamlit, OpenVINO | licences permissives (BSD / Apache-2.0) |

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Contact

Dépôt : [github.com/nfcr7/projet11-detection-epi](https://github.com/nfcr7/projet11-detection-epi)

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

## Remerciements

* [SH17 Dataset](https://github.com/ahmadmughees/SH17dataset) — Ahmad & Rahimi, *Journal of Safety Science and Resilience*, 2025
* [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
* [MobileNetV3](https://arxiv.org/abs/1905.02244) — Howard et al., ICCV 2019
* [ByteTrack](https://arxiv.org/abs/2110.06864) — Zhang et al., ECCV 2022
* [Best-README-Template](https://github.com/othneildrew/Best-README-Template)
* [Shields.io](https://shields.io)

<p align="right">(<a href="#readme-top">retour en haut</a>)</p>

<!-- LIENS ET BADGES -->
[python-shield]: https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[pytorch-shield]: https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white
[pytorch-url]: https://pytorch.org/
[yolo-shield]: https://img.shields.io/badge/YOLOv8-Ultralytics-111F68?style=for-the-badge
[yolo-url]: https://docs.ultralytics.com/
[streamlit-shield]: https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white
[streamlit-url]: https://streamlit.io/
[openvino-shield]: https://img.shields.io/badge/OpenVINO-0071C5?style=for-the-badge&logo=intel&logoColor=white
[openvino-url]: https://docs.openvino.ai/
[opencv-shield]: https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white
[opencv-url]: https://opencv.org/
[kaggle-shield]: https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white
[kaggle-url]: https://www.kaggle.com/
[tests-shield]: https://img.shields.io/badge/tests-39%20passed-2ea44f?style=for-the-badge

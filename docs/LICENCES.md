# Licences des données, modèles et dépendances

Vérifié le 2026-11-22 (métadonnées des paquets installés, API publique Kaggle, dépôts officiels).
Usage visé : **projet universitaire non commercial**. Aucun service payant ni API commerciale n'est utilisé.

## Données

| Élément | Licence | Conséquence pour le projet |
|---|---|---|
| SH17 (`mugheesahmad/sh17-dataset-for-ppe-detection`, github.com/ahmadmughees/SH17dataset) | **CC BY-NC-SA 4.0** ; images issues de Pexels (licence Pexels) | Usage non commercial, attribution (citation de l'article), partage à l'identique. Les modèles entraînés sont des œuvres dérivées : partagés sous CC BY-NC-SA 4.0. Le dataset n'est pas redistribué dans ce dépôt. |
| Vidéo(s) de démonstration | à préciser dans `results/demo/SOURCE.txt` | Utiliser une vidéo libre (ex. licence Pexels) ou tournée soi-même avec le consentement des personnes filmées. |

Candidats écartés (documentés dans `PLAN.md`) : *Construction Site Safety* (Roboflow, CC BY 4.0) et
*Safety Helmet Detection* (Hard Hat Workers, CC0).

## Modèles pré-entraînés

| Modèle | Source | Licence |
|---|---|---|
| YOLOv8n (COCO) | Ultralytics (téléchargé depuis le dépôt GitHub `ultralytics/assets`) | AGPL-3.0 (poids et code Ultralytics) |
| MobileNetV3-Small (ImageNet) | torchvision | code BSD-3 ; poids entraînés sur ImageNet (conditions ImageNet : recherche / non commercial) |

## Dépendances Python (versions testées, voir `requirements-lock.txt`)

| Paquet | Version | Licence |
|---|---|---|
| torch | 2.15.0+cpu | BSD-3 / Apache-2.0 (multiples) |
| torchvision | 0.29.2+cpu | BSD |
| **ultralytics** | 8.4.216 | **AGPL-3.0** |
| opencv-python | 5.1.0.95 | Apache-2.0 |
| openvino | 2026.4.1 | Apache-2.0 |
| streamlit | 1.67.0 | Apache-2.0 |
| streamlit-webrtc | 0.79.1 | MIT |
| av (PyAV) | 18.1.1 | BSD-3 (FFmpeg embarqué sous ses propres licences) |
| lap | 0.5.14 | BSD-2 |
| numpy / pandas / scikit-learn | 2.4.6 / 3.1.1 / 1.9.1 | BSD |
| plotly | 7.1.0 | MIT |
| matplotlib | 3.11.2 | licence matplotlib (type PSF) |
| python-docx / python-pptx / docx2pdf | 1.2.0 / 1.0.2 / 0.1.8 | MIT |
| pypdfium2 | 5.15.2 | BSD-3 / Apache-2.0 |

## Point d'attention : AGPL-3.0 (Ultralytics)

L'AGPL impose de fournir le code source de l'application si elle est **distribuée ou exposée en réseau**
à des tiers. Pour un projet académique dont le code est remis/publié, c'est compatible.
Une exploitation commerciale fermée nécessiterait une licence Ultralytics Enterprise ou un autre détecteur
(par ex. SSD/Faster R-CNN de torchvision, BSD) — **ne pas le faire sans validation**.

`docx2pdf` utilise Microsoft Word installé localement (déjà présent sur le poste) ; aucune licence supplémentaire.

## Données personnelles

La webcam filme des personnes : usage démonstratif local uniquement, pas de stockage d'images par défaut
(seuls les tableaux et alertes sont enregistrés ; l'enregistrement vidéo est volontaire). En contexte réel,
informer les personnes et respecter le RGPD / la loi 09-08 (Maroc) ; le floutage des visages est une perspective.

# Script oral de la soutenance

Durée visée : 12 à 15 minutes (≈ 1 min 15 par diapositive).

## Diapositive 1 — Détection du non-port du casque et du gilet de sécurité en usine par YOLO + CNN

Bonjour. Je présente le projet 11 : un système de vision par ordinateur qui vérifie automatiquement le port du casque et du gilet de sécurité en usine, de la détection des personnes jusqu'à l'alerte.

## Diapositive 2 — Contexte et problématique

Dans les usines, une grande partie des accidents graves survient quand les EPI ne sont pas portés. Le contrôle humain est ponctuel. La difficulté n'est pas de voir un casque dans l'image, mais de savoir s'il est porté par la bonne personne, malgré les occlusions et les personnes lointaines, et de le faire en temps réel sur un simple PC portable.

## Diapositive 3 — Objectifs

Nos objectifs suivent la chaîne imposée par le sujet : détecter les personnes avec YOLO, classifier casque et gilet avec un CNN, puis décider et alerter. Nous avons ajouté un statut indéterminé, le suivi des personnes pour ne pas compter chaque image, des statistiques par zone et une application webcam en temps réel.

## Diapositive 4 — Dataset SH17 et labels « porté »

Nous utilisons SH17, un dataset industriel public de 8099 images, sous licence CC BY-NC-SA. Il annote séparément personnes, têtes, casques et gilets. Nous en dérivons pour chaque personne un label casque porté quand un casque recouvre sa tête, et inconnu quand la tête est invisible. Pour éviter les fuites, les images quasi identiques sont regroupées par hachage perceptuel : le split officiel en mélangeait 8 groupes entre train et validation ; notre split groupé en a 0.

## Diapositive 5 — Architecture globale

Le pipeline : YOLO détecte et suit les personnes ; chaque personne est recadrée et envoyée au CNN, qui renvoie la probabilité de casque porté et de gilet porté. L'association est donc directe, sans heuristique. Les règles par zone décident du statut avec une bande d'incertitude, puis l'application annote, alerte et calcule les statistiques. Le même code est utilisé à l'entraînement sur Kaggle et à l'inférence locale.

## Diapositive 6 — Détection des personnes : YOLOv8n

Nous avons fine-tuné YOLOv8n sur la classe personne de SH17. Sur le test, l'AP50 vaut 0,857 pour le modèle COCO d'origine et 0,854 après fine-tuning, avec un IoU moyen de 0,886 pour les détections appariées : le fine-tuning n'apporte pas de gain mesurable (écart d'AP50 -0,003) : la classe personne est déjà bien apprise sur COCO. La comparaison utilise exactement la même procédure d'évaluation pour les deux modèles.

## Diapositive 7 — Classification casque / gilet : MobileNetV3-Small

Le CNN MobileNetV3-Small classe chaque personne. Sur le test, le F1 vaut 0,737 pour le casque et 0,609 pour le gilet, avec une AUC de 0,970 et 0,962. Les seuils sont choisis sur la validation ; entre seuil bas et seuil haut, le système répond indéterminé plutôt que de produire une fausse alerte. Sur ce run, la précision visée n'a pas été atteinte : les deux seuils sont confondus et l'indéterminé ne vient que des règles de visibilité.

## Diapositive 8 — Résultats de bout en bout

De bout en bout, sur 1922 personnes du test, le système retrouve 86,1 % des infractions, avec une précision de 99,3 % sur les personnes dont le statut est connu. Attention : 97,8 % des personnes du test sont non conformes, donc cette précision est en partie portée par le déséquilibre. Le point faible est la reconnaissance des personnes conformes : 16 sur 35 seulement.

## Diapositive 9 — Application : détection webcam en temps réel

L'application Streamlit fonctionne en direct sur la webcam : boîtes vertes, rouges ou jaunes, identifiants, EPI manquants, FPS, alertes horodatées et statistiques par zone. Sur le PC portable cible, nous mesurons 7,6 images par seconde. Elle traite aussi images et vidéos, exporte le tableau de conformité en CSV et la vidéo annotée. Observation visuelle : les deux personnes portent casque et gilet. Le gilet jaune est reconnu, le gilet orange ne l'est pas (P(gilet) moyenne 0,06) : fausse alerte « gilet manquant », cohérente avec le F1 gilet modeste et la rareté des gilets dans SH17.

## Diapositive 10 — Conclusion et perspectives

En conclusion, la chaîne détection, classification et alerte est complète, évaluée sans fuite et utilisable en temps réel sur CPU. Ses limites principales sont l'écart entre photos et caméras d'usine, le fort déséquilibre du dataset, qui pénalise la reconnaissance des personnes conformes, et l'absence des gants. Les perspectives sont l'adaptation à de vraies vidéos d'usine, l'ajout des gants et l'anonymisation des visages. Merci.

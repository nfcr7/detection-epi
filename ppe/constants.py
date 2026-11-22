"""Constantes partagées (classes, prétraitement). Toute modification doit être faite ici
afin que le notebook d'entraînement et l'application locale restent identiques."""

# Indices officiels SH17 (fichier sh17.yaml du dépôt github.com/ahmadmughees/SH17dataset, branche master).
SH17_NAMES = {
    0: "person", 1: "ear", 2: "ear-mufs", 3: "face", 4: "face-guard", 5: "face-mask",
    6: "foot", 7: "tool", 8: "glasses", 9: "gloves", 10: "helmet", 11: "hands",
    12: "head", 13: "medical-suit", 14: "shoes", 15: "safety-suit", 16: "safety-vest",
}
SH17_PERSON = 0
SH17_GLOVES = 9
SH17_HELMET = 10
SH17_HEAD = 12
SH17_VEST = 16

# Sorties du CNN (ordre figé).
ATTRIBUTES = ("helmet", "vest")
ATTRIBUTE_LABELS_FR = {"helmet": "Casque", "vest": "Gilet"}

# Prétraitement CNN.
CNN_ARCH = "mobilenet_v3_small"
CNN_INPUT_SIZE = 224
CNN_PAD_RATIO = 0.10          # marge ajoutée autour de la boîte personne
CNN_FILL_VALUE = 114          # gris du letterbox (comme YOLO)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Détecteur.
DETECTOR_CLASSES = {0: "person"}
COCO_PERSON_CLASS = 0

# Statuts de conformité.
STATUS_COMPLIANT = "CONFORME"
STATUS_NON_COMPLIANT = "NON_CONFORME"
STATUS_INDETERMINATE = "INDETERMINE"
STATUSES = (STATUS_COMPLIANT, STATUS_NON_COMPLIANT, STATUS_INDETERMINATE)

# Couleurs BGR (OpenCV).
STATUS_COLORS = {
    STATUS_COMPLIANT: (40, 180, 40),       # vert
    STATUS_NON_COMPLIANT: (30, 30, 230),   # rouge
    STATUS_INDETERMINATE: (0, 200, 255),   # jaune
}
STATUS_LABELS_FR = {
    STATUS_COMPLIANT: "Conforme",
    STATUS_NON_COMPLIANT: "Non conforme",
    STATUS_INDETERMINATE: "Indéterminé",
}

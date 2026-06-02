#!/usr/bin/env python3
"""
Détection de cadres (albums illustrés du monde islamique) — YOLO11n
Version autonome pour serveur SLURM (mésocentre Hedy) : ni Colab, ni Google Drive.

Pipeline :
  1. Lire l'export Label Studio (polygones en %), convertir en boîtes YOLO.
  2. Construire le dataset YOLO (train/val) en excluant doublons et images de test.
  3. Entraîner YOLO11n (le plus léger).
  4. Évaluer sur la validation PUIS sur le vrai jeu de test annoté.
  5. Inférer sur tout le dataset -> JSON d'annotations.
  6. Découper (crop) les cadres détectés.

Toutes les figures sont SAUVEGARDÉES dans RUNS_DIR (pas d'affichage : exécution batch).
Chemins configurables via la variable d'environnement CADRE_BASE (défaut: ~/memoire).
"""

import os
import gc
import json
import random
import shutil
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")            # backend sans écran (indispensable sur SLURM)
import matplotlib.pyplot as plt
from PIL import Image
import torch
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# 1. Reproductibilité
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

# ---------------------------------------------------------------------------
# 2. Configuration (chemins relatifs à BASE — adapte BASE à ton arborescence Hedy)
# ---------------------------------------------------------------------------
BASE          = Path(os.environ.get("CADRE_BASE", Path.home() / "memoire"))
IMAGES_LB     = BASE / "images_annotations_lb"          # images annotées (entraînement)
ANN_JSON      = BASE / "annotations_enrichies.json"    # export Label Studio (train, label "cadre")
ANN_TEST_JSON = BASE / "annotations_enrichies_test.json"          # vérité terrain test (labels "image"/"region")
DATASET_ALBUM = BASE / "dataset_albums"                # corpus complet (inférence)
CROPS_DIR     = BASE / "images_annotations_cadres"     # sortie : cadres découpés
RUNS_DIR      = BASE / "runs_yolo"                     # traces (poids, courbes, figures)
PRED_JSON     = BASE / "predictions_dataset_album.json"

WORK    = BASE / "cadres_yolo"
YOLO_DS = WORK / "dataset"
VIZ_DIR = RUNS_DIR / "visualisations"

# Label entraîné / labels acceptés comme vérité terrain au test (region ≈ cadre)
TARGET_LABEL = "cadre"
CLASSES      = [TARGET_LABEL]
TEST_LABELS  = ("cadre", "region")

# Hyperparamètres
MODEL_WEIGHTS = "yolo11n.pt"
EPOCHS        = 150
IMGSZ         = 1024
BATCH         = 8
PATIENCE      = 30
VAL_FRACTION  = 0.2
CONF_INFER    = 0.25

# GPU si dispo, sinon CPU
DEVICE = "0" if torch.cuda.is_available() else "cpu"

for d in (WORK, YOLO_DS, RUNS_DIR, VIZ_DIR, CROPS_DIR):
    d.mkdir(parents=True, exist_ok=True)
print(f"BASE={BASE} | device={DEVICE} | torch={torch.__version__}")


# ---------------------------------------------------------------------------
# 3. Outils de lecture Label Studio
# ---------------------------------------------------------------------------
def ls_basename(task):
    """Nom de fichier 'propre' à partir d'une tâche Label Studio."""
    raw = task.get("file_upload") or os.path.basename(task.get("data", {}).get("image", ""))
    raw = os.path.basename(raw)
    cleaned = re.sub(r"^[0-9a-fA-F]{6,}-", "", raw)   # retire un préfixe de hash éventuel
    return raw, cleaned


def index_images(folder):
    """Indexe les images d'un dossier par nom (matching insensible à la casse)."""
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    by_name = {}
    if not folder.exists():
        print(f"⚠️  dossier introuvable : {folder}")
        return by_name
    for p in folder.rglob("*"):
        if p.suffix.lower() in exts:
            by_name[p.name] = p
            by_name[re.sub(r"^[0-9a-fA-F]{6,}-", "", p.name)] = p
    return by_name


def polygon_to_bbox_pct(points):
    """Polygone (liste [x%, y%]) -> bbox (xmin, ymin, xmax, ymax) en pourcentages."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def bbox_pct_to_yolo(xmin, ymin, xmax, ymax):
    """bbox en % -> (cx, cy, w, h) normalisés 0–1, bornés au cadre image."""
    xmin, xmax = sorted((max(0, xmin), min(100, xmax)))
    ymin, ymax = sorted((max(0, ymin), min(100, ymax)))
    return ((xmin + xmax) / 2 / 100, (ymin + ymax) / 2 / 100,
            (xmax - xmin) / 100, (ymax - ymin) / 100)


def extract_records(tasks, image_index, labels):
    """Apparie chaque tâche à son image et récupère les boîtes du 1er label trouvé."""
    index_lower = {k.lower(): v for k, v in image_index.items()}
    records, unmatched = [], []
    for task in tasks:
        raw, cleaned = ls_basename(task)
        img_path = (image_index.get(raw) or image_index.get(cleaned)
                    or index_lower.get(raw.lower()) or index_lower.get(cleaned.lower()))
        if img_path is None:
            unmatched.append(cleaned)
            continue
        boxes = []
        for cible in labels:
            for ann in task.get("annotations", []):
                for r in ann.get("result", []):
                    labs = r.get("value", {}).get("polygonlabels") or r.get("value", {}).get("rectanglelabels") or []
                    if cible in labs:
                        pts = r.get("value", {}).get("points")
                        if pts:
                            boxes.append(polygon_to_bbox_pct(pts))
            if boxes:
                break   # on garde le 1er label disponible (cadre prioritaire)
        if boxes:
            records.append({"path": img_path, "boxes": boxes})
    return records, unmatched


def write_yolo_split(records, split):
    """Copie les images et écrit les labels YOLO pour un split donné."""
    (YOLO_DS / "images" / split).mkdir(parents=True, exist_ok=True)
    (YOLO_DS / "labels" / split).mkdir(parents=True, exist_ok=True)
    for rec in records:
        src = rec["path"]
        shutil.copy(src, YOLO_DS / "images" / split / src.name)
        lines = [f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                 for (a, b, c, d) in rec["boxes"]
                 for (cx, cy, w, h) in [bbox_pct_to_yolo(a, b, c, d)]]
        (YOLO_DS / "labels" / split / f"{src.stem}.txt").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# 4. Lecture des annotations (train + test)
# ---------------------------------------------------------------------------
tasks      = json.loads(ANN_JSON.read_text())
img_index  = index_images(IMAGES_LB)
print(f"{len(tasks)} tâches train | {len(set(img_index.values()))} images dans {IMAGES_LB.name}")

records, unmatched = extract_records(tasks, img_index, [TARGET_LABEL])
print(f"{len(records)} images train appariées ({len(unmatched)} non trouvées)")

# Jeu de test : labels image/region uniquement -> region ≈ cadre
test_tasks  = json.loads(ANN_TEST_JSON.read_text())
album_index = index_images(DATASET_ALBUM)
print(f"{len(test_tasks)} tâches test | {len(set(album_index.values()))} images dans {DATASET_ALBUM.name}")

test_records, test_unmatched = extract_records(test_tasks, album_index, TEST_LABELS)
test_names = {rec["path"].name for rec in test_records}
print(f"{len(test_records)} images test appariées ({len(test_unmatched)} non trouvées)")

# ---------------------------------------------------------------------------
# 5. Split train/val (dédoublonnage + retrait des images de test)
# ---------------------------------------------------------------------------
vus, records_propres = set(), []
for rec in records:
    if rec["path"] in vus or rec["path"].name in test_names:
        continue
    vus.add(rec["path"])
    records_propres.append(rec)
print(f"{len(records)} -> {len(records_propres)} images train/val (doublons + test retirés)")
records = records_propres

random.Random(SEED).shuffle(records)
n_val = max(1, round(len(records) * VAL_FRACTION))
splits = {"val": records[:n_val], "train": records[n_val:]}
print(f"Train: {len(splits['train'])} | Val: {len(splits['val'])}")

if YOLO_DS.exists():
    shutil.rmtree(YOLO_DS)
for split, recs in splits.items():
    write_yolo_split(recs, split)

data_yaml = YOLO_DS / "data.yaml"
data_yaml.write_text(
    f"path: {YOLO_DS}\ntrain: images/train\nval: images/val\n"
    f"nc: {len(CLASSES)}\nnames: {CLASSES}\n"
)

# ---------------------------------------------------------------------------
# 6. Entraînement
# ---------------------------------------------------------------------------
model = YOLO(MODEL_WEIGHTS)
results = model.train(
    data=str(data_yaml), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
    patience=PATIENCE, seed=SEED, deterministic=True, device=DEVICE,
    project=str(RUNS_DIR), name="cadre_yolo11n", exist_ok=True, plots=True,
    # Data augmentation (petit dataset)
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    translate=0.1, scale=0.5,
    fliplr=0.5, flipud=0.0, degrees=0.0,
    mosaic=0.5, close_mosaic=10, erasing=0.4,
)
RUN_DIR = Path(results.save_dir)
best_weights = RUN_DIR / "weights" / "best.pt"
print("Traces :", RUN_DIR)

# ---------------------------------------------------------------------------
# 7. Évaluation validation
# ---------------------------------------------------------------------------
val_metrics = model.val(data=str(data_yaml), split="val", plots=True, device=DEVICE)
print(f"[VAL]  mAP50={val_metrics.box.map50:.3f} mAP50-95={val_metrics.box.map:.3f} "
      f"P={val_metrics.box.mp:.3f} R={val_metrics.box.mr:.3f}")

# Visualisation des prédictions de validation -> fichier
val_imgs = sorted((YOLO_DS / "images" / "val").glob("*"))[:6]
if val_imgs:
    preds = model.predict(val_imgs, conf=CONF_INFER, device=DEVICE, verbose=False)
    cols = 3; rows = (len(preds) + cols - 1) // cols
    plt.figure(figsize=(5 * cols, 5 * rows))
    for i, r in enumerate(preds):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(r.plot()[:, :, ::-1]); plt.axis("off")
        plt.title(Path(r.path).name, fontsize=8)
    plt.tight_layout(); plt.savefig(VIZ_DIR / "val_predictions.png", dpi=150); plt.close()

# ---------------------------------------------------------------------------
# 8. Évaluation sur le VRAI jeu de test (mémoire libérée + modèle rechargé)
# ---------------------------------------------------------------------------
gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None

if test_records:
    write_yolo_split(test_records, "test")
    data_test_yaml = YOLO_DS / "data_test.yaml"
    data_test_yaml.write_text(
        f"path: {YOLO_DS}\ntrain: images/train\nval: images/test\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n"
    )
    eval_model = YOLO(str(best_weights))
    test_metrics = eval_model.val(
        data=str(data_test_yaml), split="val", imgsz=IMGSZ, batch=2,
        device=DEVICE, plots=True,
        project=str(RUNS_DIR), name="cadre_yolo11n_test", exist_ok=True,
    )
    print(f"[TEST] mAP50={test_metrics.box.map50:.3f} mAP50-95={test_metrics.box.map:.3f} "
          f"P={test_metrics.box.mp:.3f} R={test_metrics.box.mr:.3f}")
    del eval_model
    gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
else:
    print("⚠️  Aucun enregistrement de test : évaluation test ignorée.")

# ---------------------------------------------------------------------------
# 9. Inférence sur tout le dataset -> JSON
# ---------------------------------------------------------------------------
model = YOLO(str(best_weights))
exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
dataset_imgs = sorted(p for p in DATASET_ALBUM.rglob("*") if p.suffix.lower() in exts)
print(f"{len(dataset_imgs)} images à annoter dans {DATASET_ALBUM.name}")

annotations, n_boxes_total = [], 0
# stream=True conserve l'ordre d'entrée -> on zippe avec dataset_imgs pour garder
# le chemin source EXACT (le matching par nom via r.path est non fiable sur le cluster).
preds_iter = model.predict(dataset_imgs, conf=CONF_INFER, device=DEVICE, stream=True, verbose=False)
for src_path, r in zip(dataset_imgs, preds_iter):
    H, W = r.orig_shape
    dets = []
    for box in r.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        dets.append({
            "label": CLASSES[int(box.cls)],
            "score": round(float(box.conf), 4),
            "bbox_xyxy_px": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "bbox_pct": [round(x1 / W * 100, 3), round(y1 / H * 100, 3),
                         round(x2 / W * 100, 3), round(y2 / H * 100, 3)],
        })
    n_boxes_total += len(dets)
    annotations.append({"image": src_path.name, "path": str(src_path),
                        "width": W, "height": H, "detections": dets})
    # Image ENTIÈRE avec la boîte "cadre" + label dessinés -> images_annotations_cadres
    lw = max(2, round(min(H, W) / 300))
    Image.fromarray(r.plot(line_width=lw)[:, :, ::-1]).save(CROPS_DIR / f"{src_path.stem}.jpg", quality=95)

PRED_JSON.write_text(json.dumps(annotations, ensure_ascii=False, indent=2))
print(f"JSON écrit : {PRED_JSON} | {len(annotations)} images, {n_boxes_total} cadres")
print(f"{sum(1 for a in annotations if not a['detections'])} images sans détection")

# Analyse d'erreurs : 0 ou >1 cadre -> figure
problemes = [a for a in annotations if len(a["detections"]) != 1]
print(f"{len(problemes)} images avec 0 ou >1 cadre")
apercu = problemes[:6]
if apercu:
    plt.figure(figsize=(15, 8))
    for i, ann in enumerate(apercu):
        r = model.predict(ann["path"], conf=CONF_INFER, device=DEVICE, verbose=False)[0]
        plt.subplot(2, 3, i + 1)
        plt.imshow(r.plot()[:, :, ::-1]); plt.axis("off")
        plt.title(f"{ann['image']} : {len(ann['detections'])} cadre(s)", fontsize=8)
    plt.tight_layout(); plt.savefig(VIZ_DIR / "cas_problematiques.png", dpi=150); plt.close()

# ---------------------------------------------------------------------------
# 10. (les images annotées sont déjà enregistrées dans la section 9)
# ---------------------------------------------------------------------------
n_saved = sum(1 for _ in CROPS_DIR.glob("*.jpg"))
print(f"{n_saved} images annotées (boîte + label) -> {CROPS_DIR}")
print("Terminé.")

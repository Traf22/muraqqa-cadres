#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Segmentation des cadres (anneau décoratif) — YOLO11n-seg
Version autonome pour SLURM (Hedy) : ni Colab, ni Google Drive.

Différence avec la version détection :
  - on N'écrit PLUS une boîte, mais le POLYGONE complet (format YOLO-seg).
  - le polygone "cadre" est un anneau (contour externe + interne) -> masque en anneau.
  - le modèle est yolo11n-seg ; il prédit des MASQUES, pas des rectangles.

Sortie : masques prédits superposés sur l'image (images_annotations_cadres) + JSON.
Chemins via la variable d'environnement CADRE_BASE (défaut: ~/memoire).
"""
import os, gc, json, random, shutil, re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch
from ultralytics import YOLO

# --- Reproductibilité ---
SEED = 42
random.seed(SEED); np.random.seed(SEED); os.environ["PYTHONHASHSEED"] = str(SEED)

# --- Configuration ---
BASE          = Path(os.environ.get("CADRE_BASE", Path.home() / "memoire"))
IMAGES_LB     = BASE / "images_annotations_lb"
ANN_JSON      = BASE / "annotations_enrichies.json"
ANN_TEST_JSON = BASE / "annotations_enrichies_test.json"
DATASET_ALBUM = BASE / "dataset_albums"
CADRES_DIR    = BASE / "images_annotations_cadres"     # images + masque dessiné
RUNS_DIR      = BASE / "runs_yolo"
PRED_JSON     = BASE / "predictions_seg.json"
WORK    = BASE / "cadres_yolo"
YOLO_DS = WORK / "dataset_seg"
VIZ_DIR = RUNS_DIR / "visualisations_seg"

TARGET_LABEL = "cadre"
CLASSES      = [TARGET_LABEL]

MODEL_WEIGHTS = "yolo11n-seg.pt"   # /!\ à pré-télécharger (pas d'internet sur le nœud)
EPOCHS        = 150
IMGSZ         = 1024
BATCH         = 8
PATIENCE      = 30
VAL_FRACTION  = 0.2
CONF_INFER    = 0.25
DEVICE        = "0" if torch.cuda.is_available() else "cpu"

for d in (WORK, RUNS_DIR, VIZ_DIR, CADRES_DIR):
    d.mkdir(parents=True, exist_ok=True)
print(f"BASE={BASE} | device={DEVICE} | torch={torch.__version__}")


# --- Outils Label Studio ---
def ls_basename(task):
    raw = task.get("file_upload") or os.path.basename(task.get("data", {}).get("image", ""))
    raw = os.path.basename(raw)
    return raw, re.sub(r"^[0-9a-fA-F]{6,}-", "", raw)


def index_images(folder):
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    by = {}
    if not folder.exists():
        print(f"⚠️  dossier introuvable : {folder}"); return by
    for p in folder.rglob("*"):
        if p.suffix.lower() in exts:
            by[p.name] = p
            by[re.sub(r"^[0-9a-fA-F]{6,}-", "", p.name)] = p
    return by


def extract_polys(tasks, image_index, label):
    """Récupère, pour chaque tâche, le(s) POLYGONE(S) du label (points en %)."""
    low = {k.lower(): v for k, v in image_index.items()}
    records, unmatched = [], []
    for task in tasks:
        raw, cleaned = ls_basename(task)
        img = (image_index.get(raw) or image_index.get(cleaned)
               or low.get(raw.lower()) or low.get(cleaned.lower()))
        if img is None:
            unmatched.append(cleaned); continue
        polys = []
        for ann in task.get("annotations", []):
            for r in ann.get("result", []):
                labs = r.get("value", {}).get("polygonlabels") or []
                pts = r.get("value", {}).get("points")
                if label in labs and pts and len(pts) >= 3:
                    polys.append(pts)
        if polys:
            records.append({"path": img, "polys": polys})
    return records, unmatched


def poly_to_seg_line(points):
    """Polygone (points en %) -> ligne YOLO-seg : '0 x1 y1 ... xn yn' (normalisé 0–1)."""
    coords = []
    for x, y in points:
        coords.append(min(1.0, max(0.0, x / 100.0)))
        coords.append(min(1.0, max(0.0, y / 100.0)))
    return "0 " + " ".join(f"{c:.6f}" for c in coords)


def write_split(records, split):
    (YOLO_DS / "images" / split).mkdir(parents=True, exist_ok=True)
    (YOLO_DS / "labels" / split).mkdir(parents=True, exist_ok=True)
    for rec in records:
        src = rec["path"]
        shutil.copy(src, YOLO_DS / "images" / split / src.name)
        lines = [poly_to_seg_line(poly) for poly in rec["polys"]]
        (YOLO_DS / "labels" / split / f"{src.stem}.txt").write_text("\n".join(lines))


# --- Lecture annotations ---
tasks = json.loads(ANN_JSON.read_text())
img_index = index_images(IMAGES_LB)
records, unmatched = extract_polys(tasks, img_index, TARGET_LABEL)
print(f"{len(tasks)} tâches train | {len(set(img_index.values()))} images | "
      f"{len(records)} appariées ({len(unmatched)} non trouvées)")

test_tasks = json.loads(ANN_TEST_JSON.read_text())
album_index = index_images(DATASET_ALBUM)
test_records, test_unmatched = extract_polys(test_tasks, album_index, TARGET_LABEL)
test_names = {r["path"].name for r in test_records}
print(f"{len(test_tasks)} tâches test | {len(test_records)} appariées ({len(test_unmatched)} non trouvées)")

# --- Split train/val (dédoublonnage + retrait du test) ---
vus, clean = set(), []
for rec in records:
    if rec["path"] in vus or rec["path"].name in test_names:
        continue
    vus.add(rec["path"]); clean.append(rec)
records = clean
random.Random(SEED).shuffle(records)
n_val = max(1, round(len(records) * VAL_FRACTION))
splits = {"val": records[:n_val], "train": records[n_val:]}
print(f"Train: {len(splits['train'])} | Val: {len(splits['val'])}")

if YOLO_DS.exists():
    shutil.rmtree(YOLO_DS)
for split, recs in splits.items():
    write_split(recs, split)

data_yaml = YOLO_DS / "data.yaml"
data_yaml.write_text(f"path: {YOLO_DS}\ntrain: images/train\nval: images/val\n"
                     f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")

# --- Entraînement (segmentation) ---
model = YOLO(MODEL_WEIGHTS)
results = model.train(
    data=str(data_yaml), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
    patience=PATIENCE, seed=SEED, deterministic=True, device=DEVICE,
    project=str(RUNS_DIR), name="cadre_yolo11n_seg", exist_ok=True, plots=True,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5,
    fliplr=0.5, flipud=0.0, degrees=0.0, mosaic=0.5, close_mosaic=10,
)
RUN_DIR = Path(results.save_dir)
best = RUN_DIR / "weights" / "best.pt"
print("Traces :", RUN_DIR)

# --- Évaluation validation (masques) ---
vm = model.val(data=str(data_yaml), split="val", plots=True, device=DEVICE)
print(f"[VAL]  box mAP50={vm.box.map50:.3f} | MASK mAP50={vm.seg.map50:.3f} mAP50-95={vm.seg.map:.3f}")

# --- Évaluation test ---
gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
if test_records:
    write_split(test_records, "test")
    data_test = YOLO_DS / "data_test.yaml"
    data_test.write_text(f"path: {YOLO_DS}\ntrain: images/train\nval: images/test\n"
                         f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    em = YOLO(str(best))
    tm = em.val(data=str(data_test), split="val", imgsz=IMGSZ, batch=2, device=DEVICE,
                plots=True, project=str(RUNS_DIR), name="cadre_yolo11n_seg_test", exist_ok=True)
    print(f"[TEST] box mAP50={tm.box.map50:.3f} | MASK mAP50={tm.seg.map50:.3f} mAP50-95={tm.seg.map:.3f}")
    del em; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
else:
    print("⚠️  pas de test annoté en 'cadre'.")

# --- Inférence sur tout le dataset : masque dessiné + JSON ---
model = YOLO(str(best))
exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
dataset_imgs = sorted(p for p in DATASET_ALBUM.rglob("*") if p.suffix.lower() in exts)
print(f"{len(dataset_imgs)} images à annoter")

annotations, n_masks, n_saved = [], 0, 0
preds = model.predict(dataset_imgs, conf=CONF_INFER, device=DEVICE, stream=True, verbose=False)
for src, r in zip(dataset_imgs, preds):
    H, W = r.orig_shape
    inst = []
    polys_xy = r.masks.xy if r.masks is not None else []
    for k, poly in enumerate(polys_xy):
        conf = float(r.boxes.conf[k]) if r.boxes is not None and len(r.boxes) > k else None
        inst.append({
            "label": TARGET_LABEL,
            "score": round(conf, 4) if conf is not None else None,
            "polygon_px": [[round(float(x), 1), round(float(y), 1)] for x, y in poly],
            "polygon_pct": [[round(float(x) / W * 100, 3), round(float(y) / H * 100, 3)] for x, y in poly],
        })
    n_masks += len(inst)
    annotations.append({"image": src.name, "path": str(src), "width": W, "height": H, "cadres": inst})
    # image entière avec le MASQUE + contour + label dessinés
    lw = max(2, round(min(H, W) / 300))
    Image.fromarray(r.plot(line_width=lw)[:, :, ::-1]).save(CADRES_DIR / f"{src.stem}.jpg", quality=95)
    n_saved += 1

PRED_JSON.write_text(json.dumps(annotations, ensure_ascii=False, indent=2))
print(f"JSON : {PRED_JSON} | {len(annotations)} images, {n_masks} cadres (masques)")
print(f"{n_saved} images annotées -> {CADRES_DIR}")
print("Terminé.")

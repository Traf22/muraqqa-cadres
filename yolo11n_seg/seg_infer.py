#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Réutilise le modèle de SEGMENTATION déjà entraîné (best.pt) pour refaire :
  - l'inférence (masques) sur tout le dataset
  - le JSON (polygones prédits)
  - l'image entière avec le masque "cadre" dessiné dessus
Lancer sur un nœud GPU :  python seg_infer.py
"""
import os, json
from pathlib import Path
from PIL import Image
import torch
from ultralytics import YOLO

BASE          = Path(os.environ.get("CADRE_BASE", Path.home() / "memoire"))
DATASET_ALBUM = BASE / "dataset_albums"
CADRES_DIR    = BASE / "images_annotations_cadres"
PRED_JSON     = BASE / "predictions_seg.json"
BEST          = BASE / "runs_yolo" / "cadre_yolo11n_seg" / "weights" / "best.pt"
CONF_INFER    = 0.25
TARGET_LABEL  = "cadre"
DEVICE        = "0" if torch.cuda.is_available() else "cpu"
CADRES_DIR.mkdir(parents=True, exist_ok=True)

exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
dataset_imgs = sorted(p for p in DATASET_ALBUM.rglob("*") if p.suffix.lower() in exts)
print(f"{len(dataset_imgs)} images | device={DEVICE} | modèle={BEST}")

model = YOLO(str(BEST))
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
    lw = max(2, round(min(H, W) / 300))
    Image.fromarray(r.plot(line_width=lw)[:, :, ::-1]).save(CADRES_DIR / f"{src.stem}.jpg", quality=95)
    n_saved += 1

PRED_JSON.write_text(json.dumps(annotations, ensure_ascii=False, indent=2))
print(f"JSON : {PRED_JSON} | {len(annotations)} images, {n_masks} cadres (masques)")
print(f"{n_saved} images annotées -> {CADRES_DIR}")

#!/usr/bin/env python3
"""
Réutilise le modèle DÉJÀ entraîné (best.pt) pour refaire uniquement :
  - l'inférence sur tout le dataset
  - le JSON d'annotations
  - la SAUVEGARDE de l'image entière avec la boîte "cadre" + label DESSINÉS
    (visualisation, comme la capture d'écran de référence).
Évite de ré-entraîner 150 epochs.
Lancer sur un nœud GPU (ou CPU, plus lent) :  python crop_only.py
"""
import os, json
from pathlib import Path
from PIL import Image
import torch
from ultralytics import YOLO

BASE          = Path(os.environ.get("CADRE_BASE", Path.home() / "memoire"))
DATASET_ALBUM = BASE / "dataset_albums"
CADRES_DIR    = BASE / "images_annotations_cadres"   # images annotées (boîte + label dessinés)
PRED_JSON     = BASE / "predictions_dataset_album.json"
BEST          = BASE / "runs_yolo" / "cadre_yolo11n" / "weights" / "best.pt"
CONF_INFER    = 0.25
CLASSES       = ["cadre"]
DEVICE        = "0" if torch.cuda.is_available() else "cpu"
CADRES_DIR.mkdir(parents=True, exist_ok=True)

exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
dataset_imgs = sorted(p for p in DATASET_ALBUM.rglob("*") if p.suffix.lower() in exts)
print(f"{len(dataset_imgs)} images | device={DEVICE} | modèle={BEST}")

model = YOLO(str(BEST))
annotations, n_boxes, n_saved = [], 0, 0
preds = model.predict(dataset_imgs, conf=CONF_INFER, device=DEVICE, stream=True, verbose=False)
for src_path, r in zip(dataset_imgs, preds):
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
    n_boxes += len(dets)
    annotations.append({"image": src_path.name, "path": str(src_path),
                        "width": W, "height": H, "detections": dets})

    # Image ENTIÈRE avec la boîte "cadre" + le label/score tracés (épaisseur adaptée
    # à la taille de l'image). r.plot() renvoie un tableau BGR -> on repasse en RGB.
    lw = max(2, round(min(H, W) / 300))
    annotated = r.plot(line_width=lw)
    Image.fromarray(annotated[:, :, ::-1]).save(CADRES_DIR / f"{src_path.stem}.jpg", quality=95)
    n_saved += 1

PRED_JSON.write_text(json.dumps(annotations, ensure_ascii=False, indent=2))
print(f"JSON : {PRED_JSON} | {len(annotations)} images, {n_boxes} cadres")
print(f"{n_saved} images annotées (boîte + label) -> {CADRES_DIR}")

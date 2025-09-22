#!/usr/bin/env python3
"""
face_organizer_final.py

Kullanım:
    python face_organizer_final.py --root /path/to/ana_klasor --out /path/to/output_dir

Özellikler:
- RetinaFace ile yüz tespiti, ArcFace ile embedding (InsightFace).
- Incremental: embeddings.npz yüklenir/güncellenir.
- merge.json: manuel grup/isim eşlemeleri.
- NoFace klasörü: yüz bulunmayan resimler buraya kopyalanır.
- cropped/: yüz kırpmaları, kişi/etiket bazlı klasörlerde.
- by_people/: orijinal resimler kopyalanır, kişi/etiket bazlı klasörlerde.
- metadata.json & errors.json güncellenir.
"""

import os
import argparse
import json
import logging
from pathlib import Path
from tqdm import tqdm
import numpy as np
import cv2
import shutil
import insightface

# ---------- Yardımcı Fonksiyonlar ----------
def is_image_file(p: Path):
    return p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def cosine_similarity(a, b):
    an = np.linalg.norm(a)
    bn = np.linalg.norm(b)
    if an == 0 or bn == 0:
        return 0.0
    return float(np.dot(a, b) / (an * bn))

def make_folder_name_from_ids(id_list):
    if not id_list:
        return "NoFace"
    if len(id_list) == 1:
        return f"{id_list[0]}"
    else:
        return ", ".join(id_list)

def map_id_to_label(assigned_id, merge_map):
    for label, id_list in merge_map.items():
        if assigned_id in id_list:
            return label
    return assigned_id  # merge.json’da eşleşme yoksa id kalır

# ---------- Ana İşlev ----------
def process_folder(root_dir, output_dir, threshold=0.7, det_thresh=0.6):
    root_dir = Path(root_dir)
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    ensure_dir(output_dir / "cropped")
    ensure_dir(output_dir / "by_people")

    # logging
    logger = logging.getLogger("face_organizer")
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(output_dir / "process.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.handlers = []
    logger.addHandler(fh)
    logger.info("Başlatıldı. Root: %s, Output: %s", root_dir, output_dir)

    # InsightFace modeli
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    app = insightface.app.FaceAnalysis(name='buffalo_l', providers=providers)
    app.prepare(ctx_id=0, det_size=(640,640))

    # Embedding verisi
    emb_file = output_dir / "embeddings.npz"
    if emb_file.exists():
        data = np.load(emb_file, allow_pickle=True)
        known_ids = list(data["ids"])
        known_embeddings = list(data["embeddings"])
        next_id_counter = int(max([int(i.split("_")[1]) for i in known_ids])) + 1
        logger.info("Önceki embeddingler yüklendi: %d kişi", len(known_ids))
    else:
        known_ids = []
        known_embeddings = []
        next_id_counter = 1

    # merge.json
    merge_file = output_dir / "merge.json"
    if merge_file.exists():
        with open(merge_file, "r", encoding="utf-8") as f:
            merge_map = json.load(f)
    else:
        merge_map = {}
        with open(merge_file, "w", encoding="utf-8") as f:
            json.dump(merge_map, f, ensure_ascii=False, indent=2)

    # Metadata & Errors
    metadata = []
    errors = []

    all_images = [p for p in root_dir.rglob("*") if p.is_file() and is_image_file(p)]
    logger.info("Toplam resim bulundu: %d", len(all_images))

    for img_path in tqdm(all_images, desc="Processing images"):
        try:
            rel_path = str(img_path.resolve())
            img = cv2.imread(str(img_path))
            if img is None:
                errors.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "hata": "cv2_read_failed"})
                continue

            faces = app.get(img)

            if not faces:
                logger.warning("Yüz bulunamadı: %s", rel_path)
                errors.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "hata": "no_face"})
                metadata.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "yuz_idleri": []})

                # NoFace klasörüne kopyala
                noface_folder = output_dir / "by_people" / "NoFace"
                ensure_dir(noface_folder)
                dst_file = noface_folder / img_path.name
                if dst_file.exists():
                    base, ext = os.path.splitext(img_path.name)
                    i = 1
                    while (noface_folder / f"{base}_copy{i}{ext}").exists():
                        i += 1
                    dst_file = noface_folder / f"{base}_copy{i}{ext}"
                shutil.copy2(img_path, dst_file)
                continue

            yuz_ids_for_image = []

            logger.info("Resim %s - tespit edilen yüz sayısı: %d", img_path.name, len(faces))

            for face_index, f in enumerate(faces):
                try:
                    if f.det_score < det_thresh:
                        continue

                    emb_np = f.embedding
                    assigned_id = None
                    best_sim = -1.0
                    best_idx = None
                    for idx, known_emb in enumerate(known_embeddings):
                        sim = cosine_similarity(emb_np, known_emb)
                        if sim > best_sim:
                            best_sim = sim
                            best_idx = idx

                    if best_sim >= threshold and best_idx is not None:
                        assigned_id = known_ids[best_idx]
                    else:
                        assigned_id = f"id_{next_id_counter}"
                        next_id_counter += 1
                        known_ids.append(assigned_id)
                        known_embeddings.append(emb_np)

                    # merge.json ile etikete çevir
                    label = map_id_to_label(assigned_id, merge_map)
                    yuz_ids_for_image.append(label)

                    # yüz kırp ve kaydet
                    x1, y1, x2, y2 = f.bbox.astype(int)
                    face_img = img[y1:y2, x1:x2]
                    crop_dir = output_dir / "cropped"   
                    ensure_dir(crop_dir)
                    crop_name = f"{label}_{img_path.stem}_face{face_index}{img_path.suffix}"
                    face_save_path = crop_dir / crop_name
                    cv2.imwrite(str(face_save_path), face_img)

                except Exception as fe:
                    logger.exception("Yüz işleme hatası: %s (resim: %s)", fe, img_path)
                    errors.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "hata": f"face_process_error: {str(fe)}"})

            metadata.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "yuz_idleri": yuz_ids_for_image})

            # by_people içine orijinal kopya
            folder_name = make_folder_name_from_ids(yuz_ids_for_image)
            target_folder = output_dir / "by_people" / folder_name
            ensure_dir(target_folder)

            dst_file = target_folder / img_path.name
            if dst_file.exists():
                base, ext = os.path.splitext(img_path.name)
                i = 1
                while (target_folder / f"{base}_copy{i}{ext}").exists():
                    i += 1
                dst_file = target_folder / f"{base}_copy{i}{ext}"

            shutil.copy2(img_path, dst_file)

        except Exception as e:
            logger.exception("İşleme hatası: %s", img_path)
            errors.append({"resim_adi": img_path.name, "resim_yolu": str(img_path.resolve()), "hata": str(e)})
            metadata.append({"resim_adi": img_path.name, "resim_yolu": str(img_path.resolve()), "yuz_idleri": []})

    # final JSON yaz
    meta_file = output_dir / "metadata.json"
    errors_file = output_dir / "errors.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    with open(errors_file, "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)

    # embeddings kaydet
    np.savez(emb_file, ids=np.array(known_ids), embeddings=np.array(known_embeddings))

    logger.info("Tamamlandı. Metadata: %s, Errors: %s", meta_file, errors_file)
    print("Bitti. Metadata:", meta_file, "Errors:", errors_file)


# ---------- CLI ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Ana klasör yolu (taransın).")
    ap.add_argument("--out", required=True, help="Çıktı klasörü (metadata, cropped, by_people vs).")
    ap.add_argument("--threshold", type=float, default=0.7, help="Cosine benzerlik eşiği (0-1). Default 0.7")
    ap.add_argument("--det-thresh", type=float, default=0.6, help="Yüz tespiti güven skoru eşiği. Default 0.6")
    args = ap.parse_args()

    process_folder(args.root, args.out, threshold=args.threshold, det_thresh=args.det_thresh)

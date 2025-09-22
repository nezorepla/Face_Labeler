#!/usr/bin/env python3
"""
face_organizer.py (düzeltilmiş)

Kullanım:
    python face_organizer.py --root /path/to/ana_klasor --out /path/to/output_dir

Açıklama:
- Belirtilen root klasördeki tüm resimleri (alt klasörler dahil) tarar.
- Yüzleri tespit eder (MTCNN), embedding alır (InceptionResnetV1).
- Embedding benzerliği eşik değerine göre yüzlere tekil ID atar.
- Kırpılmış yüzleri output_dir/cropped/{face_id}/ içinde saklar.
- Her resim için metadata JSON'a yazılır: resim_adi, resim_yolu, yuz_idleri.
- Hatalar (yüz bulunamadı, exception vb.) ayrı bir errors.json'a kaydedilir.
"""

import os
import sys
import argparse
import json
import logging
from pathlib import Path
from tqdm import tqdm
import numpy as np
from PIL import Image, ImageOps
import shutil

# facenet-pytorch
from facenet_pytorch import MTCNN, InceptionResnetV1
import torch

# ---------- Yardımcı fonksiyonlar ----------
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
        return "Bilinmeyen"
    nums = [s.split('_',1)[1] if '_' in s else s for s in id_list]
    if len(nums) == 1:
        return f"{nums[0]} Kişisi"
    else:
        return f"{', '.join(nums)} Kişileri"

def create_copy(src_path, dst_path):
    if os.path.exists(dst_path):
        return
    shutil.copy(src_path, dst_path)

def _face_to_hwc_uint8(face):
    """
    Take face object (PIL.Image, np.ndarray, torch.Tensor) and return a HWC uint8 numpy array (0-255).
    """
    # PIL
    if isinstance(face, Image.Image):
        arr = np.array(face)
    # torch tensor
    elif torch.is_tensor(face):
        arr = face.detach().cpu().numpy()
        # if shape is (C,H,W) convert to (H,W,C)
        if arr.ndim == 3 and arr.shape[0] in (1,3):
            arr = np.transpose(arr, (1,2,0))
        # if shape is (1,C,H,W)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
            if arr.ndim == 3 and arr.shape[0] in (1,3):
                arr = np.transpose(arr, (1,2,0))
    # numpy array
    elif isinstance(face, np.ndarray):
        arr = face
        # CHW -> HWC
        if arr.ndim == 3 and arr.shape[0] in (1,3) and arr.shape[2] != 3:
            # probably CHW
            if arr.shape[0] == 3:
                arr = np.transpose(arr, (1,2,0))
    else:
        # Last resort: try to convert to string repr and fail
        raise TypeError("Unsupported face type: " + str(type(face)))

    # At this point expect arr to be HWC or maybe grayscale HxW
    if arr.ndim == 2:
        # grayscale -> convert to 3 channels
        arr = np.stack([arr]*3, axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.concatenate([arr]*3, axis=2)

    # Normalize dtype to uint8 0-255
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        # assume in 0-1 range if max<=1.0 else already 0-255 floats
        if arr.max() <= 1.01:
            arr = (arr * 255.0).clip(0,255).astype(np.uint8)
        else:
            arr = arr.clip(0,255).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)

    # final safety: ensure shape last dim == 3
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unexpected face array shape after conversion: {arr.shape}")
    return arr

# ---------- Ana işlev ----------
def process_folder(root_dir, output_dir, threshold=0.7, device=None, skip_existing=False):
    root_dir = Path(root_dir)
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    ensure_dir(output_dir / "cropped")

    # logging
    logger = logging.getLogger("face_organizer")
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(output_dir / "process.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.handlers = []  # reset handlers to avoid duplicates
    logger.addHandler(fh)
    logger.info("Başlatıldı. Root: %s, Output: %s, threshold: %s, device: %s", root_dir, output_dir, threshold, device)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Cihaz: %s", device)

    # modeller
    mtcnn = MTCNN(keep_all=True, device=device)  # yüz tespit
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)  # embedding

    known_embeddings = []
    known_ids = []
    next_id_counter = 1

    metadata = []
    errors = []

    all_images = [p for p in root_dir.rglob("*") if p.is_file() and is_image_file(p)]
    logger.info("Toplam resim bulundu: %d", len(all_images))

    for img_path in tqdm(all_images, desc="Processing images"):
        try:
            rel_path = str(img_path.resolve())
            img = Image.open(img_path)
            img = ImageOps.exif_transpose(img)
            img_pil = img.convert('RGB')

            # detect faces
            boxes, probs = mtcnn.detect(img_pil)
            if boxes is None or len(boxes) == 0:
                #logger.warning("Yüz bulunamadı: %s", rel_path)
                #errors.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "hata": "no_face"})
                #metadata.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "yuz_idleri": []})
                
      
                logger.warning("Yüz bulunamadı: %s", rel_path)
                errors.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "hata": "no_face"})
                metadata.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "yuz_idleri": []})
                
                # Yüz bulunmayanları özel klasöre kopyala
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

            # Try to extract aligned crops from MTCNN.
            # mtcnn.extract may return PIL, numpy or torch tensors depending on versions — treat robustly.
            try:
                cropped_faces = mtcnn.extract(img_pil, boxes, save_path=None)
            except Exception as e:
                logger.warning("mtcnn.extract hata verdi, fallback cropping kullanılıyor: %s", e)
                cropped_faces = None

            if cropped_faces is None:
                cropped_faces = []
                for b in boxes:
                    x1, y1, x2, y2 = [int(max(0, v)) for v in b]
                    cropped = img_pil.crop((x1, y1, x2, y2)).resize((160,160))
                    cropped_faces.append(cropped)

            yuz_ids_for_image = []

            logger.info("Resim %s - tespit edilen yüz sayısı: %d", img_path.name, len(cropped_faces))

            for face_index, face_obj in enumerate(cropped_faces):
                try:
                    # Convert whatever type to HWC uint8 numpy array
                    arr = _face_to_hwc_uint8(face_obj)

                    # Save a PIL copy for human inspection (before any resizing)
                    pil_face = Image.fromarray(arr)

                    # Prepare tensor for embedding model: CHW, normalized to [-1,1]
                    face_tensor = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0).float() / 255.0
                    face_tensor = torch.nn.functional.interpolate(face_tensor, size=(160,160))
                    face_tensor = (face_tensor - 0.5) / 0.5
                    face_tensor = face_tensor.to(device)

                    with torch.no_grad():
                        emb = resnet(face_tensor)
                    emb_np = emb[0].cpu().numpy()

                    # find best match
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
                        logger.info("Yüz eşleşti: %s -> %s (sim=%.4f)", img_path.name, assigned_id, best_sim)
                    else:
                        assigned_id = f"id_{next_id_counter}"
                        next_id_counter += 1
                        known_ids.append(assigned_id)
                        known_embeddings.append(emb_np)
                        logger.info("Yeni yüz id atandı: %s -> %s", img_path.name, assigned_id)

                    yuz_ids_for_image.append(assigned_id)

                    # kaydet: output_dir/cropped/{id}/image_faceX.ext
                    crop_dir = output_dir / "cropped" 
                    ensure_dir(crop_dir)
                    # keep same extension as source image (but ensure valid)
                    ext = img_path.suffix if img_path.suffix else ".jpg"
                    crop_name = f"{assigned_id}_{img_path.stem}_face{face_index}{ext}"
                    face_save_path = crop_dir / crop_name

                    # save PIL face (guaranteed RGB uint8)
                    pil_face.save(face_save_path)
                except Exception as fe:
                    logger.exception("Yüz işleme hatası: %s (resim: %s, face_index: %d)", fe, img_path, face_index)
                    errors.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "hata": f"face_process_error: {str(fe)}"})
                    # continue with next face

            # metadata kaydet
            metadata.append({"resim_adi": img_path.name, "resim_yolu": rel_path, "yuz_idleri": yuz_ids_for_image})

            # klasörleme: "X Kişisi" veya "X, Y Kişileri" klasörüne kopya
            folder_name = make_folder_name_from_ids(yuz_ids_for_image)
            target_folder = output_dir / "by_people" / folder_name
            ensure_dir(target_folder)
            dst_link = target_folder / img_path.name
            create_copy(rel_path, str(dst_link))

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

    logger.info("Tamamlandı. Metadata: %s, Errors: %s", meta_file, errors_file)
    print("Bitti. Metadata:", meta_file, "Errors:", errors_file)


# ---------- CLI ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Ana klasör yolu (taransın).")
    ap.add_argument("--out", required=True, help="Çıktı klasörü (metadata, cropped, by_people vs).")
    ap.add_argument("--threshold", type=float, default=0.7, help="Cosine benzerlik eşiği (0-1). Default 0.7")
    ap.add_argument("--device", type=str, default=None, help="cuda veya cpu (otomatik algılanır).")
    ap.add_argument("--skip-existing", action="store_true", help="Varsa önceki çıktıların üzerine yazma (henüz tam implement edilmedi).")
    args = ap.parse_args()

    process_folder(args.root, args.out, threshold=args.threshold, device=args.device, skip_existing=args.skip_existing)
import os
import shutil
import json
from pathlib import Path
import argparse

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def normalize_group(labels):
    """Etiketleri alfabetik sıraya sokup string döner"""
    return ", ".join(sorted(set(labels)))

def reorganize(output_dir):
    output_dir = Path(output_dir)
    by_people = output_dir / "by_people"
    merge_file = output_dir / "merge.json"

    if not merge_file.exists():
        print("merge.json bulunamadı!")
        return

    with open(merge_file, "r", encoding="utf-8") as f:
        merge_map = json.load(f)

    # ID -> label eşleme
    id_to_label = {}
    for label, ids in merge_map.items():
        for i in ids:
            id_to_label[i] = label

    print("ID -> Label eşleme:", id_to_label)

    for folder in list(by_people.iterdir()):
        if not folder.is_dir():
            continue

        folder_name = folder.name.strip()
        ids_in_folder = [x.strip() for x in folder_name.split(",")]

        # id'leri etikete çevir
        labels = []
        for id_candidate in ids_in_folder:
            if id_candidate in id_to_label:
                labels.append(id_to_label[id_candidate])
            elif id_candidate in merge_map:
                labels.append(id_candidate)  # zaten label
            else:
                labels.append(id_candidate)  # eşleşmeyen ID kalır

        new_folder_name = normalize_group(labels)

        # aynı klasöre taşınacaksa atla
        if new_folder_name == folder_name:
            continue

        target_folder = by_people / new_folder_name
        ensure_dir(target_folder)

        for file in folder.iterdir():
            dst_file = target_folder / file.name
            if dst_file.exists():
                base, ext = os.path.splitext(file.name)
                i = 1
                while (target_folder / f"{base}_copy{i}{ext}").exists():
                    i += 1
                dst_file = target_folder / f"{base}_copy{i}{ext}"
            shutil.move(str(file), str(dst_file))

        # eski klasörü sil
        try:
            folder.rmdir()
        except OSError:
            pass

        print(f"{folder_name} -> {new_folder_name} taşındı.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Çıktı klasörü (by_people ve merge.json burada olmalı)")
    args = ap.parse_args()

    reorganize(args.out)

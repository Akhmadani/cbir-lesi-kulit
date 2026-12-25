import os
import pickle
import zipfile
import numpy as np
from PIL import Image

PKL_PATH = "database_mobilenet.pkl"
OUT_NPZ = "features_index.npz"
OUT_ZIP = "ham10000_thumbs.zip"

IMAGE_DIRS = [
    os.path.join("..", "HAM10000_images_part_1"),
    os.path.join("..", "HAM10000_images_part_2"),
]

def main():
    print(f"Memuat {PKL_PATH}...")
    with open(PKL_PATH, "rb") as f:
        raw_db = pickle.load(f)

    filenames = np.array([item["filename"] for item in raw_db], dtype=str)
    # Aktivasi GlobalAvgPooling MobileNetV2 (ReLU6) berada di rentang 0-6, aman di float16
    features = np.vstack([item["features"] for item in raw_db]).astype(np.float16)

    print(f"Menyimpan indeks terkompresi ke {OUT_NPZ}...")
    np.savez_compressed(OUT_NPZ, filenames=filenames, features=features)
    print(f"Ukuran {OUT_NPZ}: {os.path.getsize(OUT_NPZ) / (1024 * 1024):.2f} MB")

    print(f"Membuat thumbnail 224x224 dan mengemas ke {OUT_ZIP}...")
    found_count = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
        for fname in filenames:
            src_path = None
            for d in IMAGE_DIRS:
                candidate = os.path.join(d, fname)
                if os.path.exists(candidate):
                    src_path = candidate
                    break
            if src_path is None:
                continue

            with Image.open(src_path) as img:
                thumb = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                from io import BytesIO
                buf = BytesIO()
                thumb.save(buf, format="JPEG", quality=75, optimize=True)
                zf.writestr(f"images/{fname}", buf.getvalue())
                found_count += 1

            if found_count % 1000 == 0:
                print(f"[{found_count}] thumbnail selesai...")

    print(f"Selesai! {found_count} gambar dikemas ke {OUT_ZIP}")
    print(f"Ukuran {OUT_ZIP}: {os.path.getsize(OUT_ZIP) / (1024 * 1024):.2f} MB")

if __name__ == "__main__":
    main()
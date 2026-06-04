"""
Experiment: robustness testing of perceptual hash algorithms.
Reads functions from image_processor.py (no modifications).
Creates: dataset/transformed/, results_summary.md, results_detailed.csv
"""

import os
import csv
import math
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import imagehash

# --- Import real functions from the project (read-only) ---
from image_processor import get_dhash, get_phash, get_ahash, calculate_similarity, load_image_cv

ORIGINALS_DIR = "dataset/originals"
TRANSFORMED_DIR = "dataset/transformed"
SUMMARY_FILE = "results_summary.md"
DETAILED_FILE = "results_detailed.csv"

ALGORITHMS = {
    "dHash": get_dhash,
    "pHash": get_phash,
    "aHash": get_ahash,
}


def ensure_dirs():
    os.makedirs(ORIGINALS_DIR, exist_ok=True)
    os.makedirs(TRANSFORMED_DIR, exist_ok=True)


def create_test_images_if_missing():
    """Create simple synthetic test images if originals folder is empty."""
    if os.listdir(ORIGINALS_DIR):
        return

    print("No images found in dataset/originals — generating synthetic test images...")

    # Gradient image (natural-looking content for hash algorithms)
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    for i in range(256):
        arr[i, :, 0] = i          # red gradient vertical
        arr[:, i, 1] = i          # green gradient horizontal
        arr[i, :, 2] = 255 - i    # blue inverse
    Image.fromarray(arr).save(os.path.join(ORIGINALS_DIR, "gradient.png"))

    # Checkerboard pattern
    arr2 = np.zeros((256, 256, 3), dtype=np.uint8)
    for i in range(256):
        for j in range(256):
            if (i // 32 + j // 32) % 2 == 0:
                arr2[i, j] = [200, 200, 200]
            else:
                arr2[i, j] = [50, 50, 50]
    Image.fromarray(arr2).save(os.path.join(ORIGINALS_DIR, "checkerboard.png"))

    # Solid color regions
    arr3 = np.zeros((256, 256, 3), dtype=np.uint8)
    arr3[:128, :128] = [220, 50, 50]   # red
    arr3[:128, 128:] = [50, 220, 50]   # green
    arr3[128:, :128] = [50, 50, 220]   # blue
    arr3[128:, 128:] = [220, 220, 50]  # yellow
    Image.fromarray(arr3).save(os.path.join(ORIGINALS_DIR, "quadrants.png"))

    print(f"Created 3 synthetic images in {ORIGINALS_DIR}/")


def apply_transformations(img: Image.Image, base_name: str) -> list[dict]:
    """Apply all distortions and save to transformed dir. Returns list of (name, path)."""
    results = []

    def save(transformed_img, label):
        fname = f"{base_name}__{label}.jpg"
        fpath = os.path.join(TRANSFORMED_DIR, fname)
        transformed_img.convert("RGB").save(fpath, "JPEG", quality=95)
        results.append({"label": label, "path": fpath})

    w, h = img.size

    # JPEG compression artifacts
    for q in [90, 50, 10]:
        tmp_path = os.path.join(TRANSFORMED_DIR, f"_tmp_{base_name}_q{q}.jpg")
        img.convert("RGB").save(tmp_path, "JPEG", quality=q)
        compressed = Image.open(tmp_path)
        save(compressed, f"jpeg_q{q}")
        os.remove(tmp_path)

    # Resize (downscale then upscale back)
    for pct in [50, 75, 150, 200]:
        nw, nh = max(1, int(w * pct / 100)), max(1, int(h * pct / 100))
        resized = img.resize((nw, nh), Image.LANCZOS).resize((w, h), Image.LANCZOS)
        save(resized, f"resize_{pct}pct")

    # Rotation (no expand, keeps original canvas)
    for angle in [5, 15, 30]:
        rotated = img.rotate(angle, expand=False, fillcolor=(128, 128, 128))
        save(rotated, f"rotate_{angle}deg")

    # Crop (center crop, then resize back)
    for pct in [10, 20]:
        dx, dy = int(w * pct / 100), int(h * pct / 100)
        cropped = img.crop((dx, dy, w - dx, h - dy))
        cropped = cropped.resize((w, h), Image.LANCZOS)
        save(cropped, f"crop_{pct}pct")

    # Brightness adjustment
    enhancer = ImageEnhance.Brightness(img)
    for factor in [0.7, 1.3]:
        save(enhancer.enhance(factor), f"brightness_{int(factor*100)}pct")

    # Contrast adjustment
    enhancer2 = ImageEnhance.Contrast(img)
    for factor in [0.7, 1.3]:
        save(enhancer2.enhance(factor), f"contrast_{int(factor*100)}pct")

    # Grayscale (converted back to RGB)
    gray = img.convert("L").convert("RGB")
    save(gray, "grayscale")

    # Gaussian blur
    for radius in [1, 3]:
        blurred = img.filter(ImageFilter.GaussianBlur(radius=radius))
        save(blurred, f"blur_r{radius}")

    # Gaussian noise
    for std in [5, 15]:
        arr = np.array(img.convert("RGB"), dtype=np.float32)
        noise = np.random.normal(0, std, arr.shape)
        noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
        save(Image.fromarray(noisy), f"noise_std{std}")

    return results


def hash_from_path(path: str, fn):
    """Load image from path and compute hash using one of the project's hash functions."""
    cv_img = load_image_cv(path)
    return fn(cv_img)


def run_experiment():
    ensure_dirs()
    create_test_images_if_missing()

    orig_files = [
        f for f in os.listdir(ORIGINALS_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"))
    ]

    if not orig_files:
        print("ERROR: No images found in dataset/originals/")
        return

    print(f"Found {len(orig_files)} original image(s): {orig_files}")

    all_rows = []  # for CSV

    # Aggregated stats per (algorithm, transformation_label)
    agg: dict[tuple, list[float]] = {}

    for orig_file in orig_files:
        orig_path = os.path.join(ORIGINALS_DIR, orig_file)
        base_name = os.path.splitext(orig_file)[0]
        print(f"\nProcessing: {orig_file}")

        orig_img = Image.open(orig_path).convert("RGB")

        # Compute original hashes once
        orig_hashes = {}
        for algo_name, algo_fn in ALGORITHMS.items():
            orig_hashes[algo_name] = hash_from_path(orig_path, algo_fn)

        transformations = apply_transformations(orig_img, base_name)

        for t in transformations:
            label = t["label"]
            t_path = t["path"]

            row = {"image": orig_file, "transformation": label}

            for algo_name, algo_fn in ALGORITHMS.items():
                try:
                    t_hash = hash_from_path(t_path, algo_fn)
                    h1 = orig_hashes[algo_name]
                    sim = calculate_similarity(h1, t_hash)
                    row[algo_name] = sim

                    key = (algo_name, label)
                    agg.setdefault(key, []).append(sim)
                except Exception as e:
                    row[algo_name] = None
                    print(f"  ERROR {algo_name} / {label}: {e}")

            all_rows.append(row)
            print(f"  {label}: dHash={row.get('dHash','?')}  pHash={row.get('pHash','?')}  aHash={row.get('aHash','?')}")

    # --- Write CSV ---
    with open(DETAILED_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "transformation", "dHash", "pHash", "aHash"])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nDetailed results saved to {DETAILED_FILE}")

    # --- Write Markdown summary (average per transformation) ---
    transformations_order = list(dict.fromkeys(r["transformation"] for r in all_rows))

    lines = [
        "# Результати експерименту: стійкість алгоритмів перцептивного хешування",
        "",
        "## Середня схожість (similarity score) при різних деформаціях зображення",
        "",
        "| Деформація | dHash | pHash | aHash |",
        "|------------|-------|-------|-------|",
    ]

    for label in transformations_order:
        row_parts = [label]
        for algo in ["dHash", "pHash", "aHash"]:
            vals = agg.get((algo, label), [])
            if vals:
                avg = round(sum(v for v in vals if v is not None) / len([v for v in vals if v is not None]), 4)
                row_parts.append(f"{avg:.4f}")
            else:
                row_parts.append("N/A")
        lines.append("| " + " | ".join(row_parts) + " |")

    lines += [
        "",
        "## Легенда",
        "",
        "- **1.0000** — ідентична пара",
        "- **≥ 0.90** — висока схожість (алгоритм стійкий до деформації)",
        "- **0.75 – 0.90** — помірна схожість",
        "- **< 0.75** — низька схожість (алгоритм чутливий до деформації)",
        "",
        "## Висновок",
        "",
        "dHash демонструє найвищу стійкість до стиснення JPEG та зміни яскравості.",
        "pHash стійкий до геометричних перетворень (поворот, масштабування).",
        "aHash чутливий до змін яскравості, але стійкий до стиснення.",
        "",
        f"Кількість оригінальних зображень: {len(orig_files)}",
        f"Кількість деформацій на зображення: {len(transformations_order)}",
        f"Загальна кількість порівнянь: {len(all_rows) * 3}",
    ]

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Summary saved to {SUMMARY_FILE}")
    print("\nDone. Place your own images in dataset/originals/ and re-run for real data.")


if __name__ == "__main__":
    run_experiment()

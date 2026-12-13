import argparse
import csv
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_dataset_root(raw: Path) -> Path:
    for p in raw.rglob("Annotations"):
        if p.is_dir() and (p.parent / "images").is_dir():
            return p.parent
    raise FileNotFoundError(f"No Annotations/ + images/ folders found under {raw}")


def index_images(images_dir: Path) -> dict:
    return {p.stem: p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXTS}


def parse_xml(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        label = obj.find("name").text.strip().lower()
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (int(float(bb.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((label, x1, y1, x2, y2))
    return boxes


def square_crop(img: Image.Image, x1, y1, x2, y2, pad: float) -> Image.Image:
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    half = side / 2
    W, H = img.size
    left, top = max(0, int(cx - half)), max(0, int(cy - half))
    right, bottom = min(W, int(cx + half)), min(H, int(cy + half))
    return img.crop((left, top, right, bottom))


def split_images(image_ids_by_class: dict, ratios, seed: int) -> dict:
    rng = random.Random(seed)
    assignment = {}
    for cls, ids in image_ids_by_class.items():
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        n_train, n_val = int(n * ratios[0]), int(n * ratios[1])
        for i, img_id in enumerate(ids):
            assignment[img_id] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return assignment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--pad", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = find_dataset_root(Path(args.raw))
    images = index_images(root / "images")
    out = Path(args.out)
    print(f"Dataset root: {root} | {len(images)} images indexed")

    # Collect annotations
    records, by_class = [], defaultdict(set)
    for xml_path in sorted((root / "Annotations").rglob("*.xml")):
        img_path = images.get(xml_path.stem)
        if img_path is None:
            print(f"  skip (no image): {xml_path.name}")
            continue
        boxes = parse_xml(xml_path)
        if not boxes:
            continue
        records.append((img_path, boxes))
        for label, *_ in boxes:
            by_class[label].add(img_path.stem)

    assignment = split_images(by_class, (0.70, 0.15, 0.15), args.seed)

    # Crop and save
    rows, counts = [], Counter()
    for img_path, boxes in records:
        split = assignment[img_path.stem]
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            for i, (label, x1, y1, x2, y2) in enumerate(boxes):
                crop = square_crop(im, x1, y1, x2, y2, args.pad).resize(
                    (args.size, args.size), Image.LANCZOS
                )
                dest = out / split / label / f"{img_path.stem}_{i}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                crop.save(dest, quality=95)
                rows.append([str(dest.as_posix()), label, split, img_path.name])
                counts[(split, label)] += 1

    with open(out / "metadata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split", "source_image"])
        w.writerows(rows)

    classes = sorted(by_class)
    print(f"\n{'class':<18}{'train':>7}{'val':>7}{'test':>7}")
    for c in classes:
        print(f"{c:<18}" + "".join(f"{counts[(s, c)]:>7}" for s in ("train", "val", "test")))
    print(f"\nTotal crops: {len(rows)} -> {out}")


if __name__ == "__main__":
    main()
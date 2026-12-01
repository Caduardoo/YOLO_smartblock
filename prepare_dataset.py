import json
import random
import shutil
from pathlib import Path

PROJECT_ROOT = Path.cwd()
RAW_IMAGES_DIR = PROJECT_ROOT / "dataset" / "yolo" / "images" / "train"
OUT_BASE_DIR = PROJECT_ROOT / "dataset" / "yolo_seg"

CLASS_MAP = {"smartblock": 0}
VAL_RATIO = 0.2
RANDOM_SEED = 42


def convert_polygon_to_yolo(json_path: Path) -> list[str]:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    img_w = float(data["imageWidth"])
    img_h = float(data["imageHeight"])
    yolo_lines: list[str] = []

    for shape in data.get("shapes", []):
        if shape.get("shape_type") != "polygon":
            continue
        label = shape.get("label", "")
        if label not in CLASS_MAP:
            continue

        points = shape.get("points", [])
        if len(points) < 3:
            continue

        class_id = CLASS_MAP[label]
        coords = []
        for x, y in points:
            nx = min(max(float(x) / img_w, 0.0), 1.0)
            ny = min(max(float(y) / img_h, 0.0), 1.0)
            coords.append(f"{nx:.6f} {ny:.6f}")

        yolo_lines.append(f"{class_id} " + " ".join(coords))

    return yolo_lines


def main() -> None:
    pairs: list[tuple[Path, Path]] = []
    for json_path in sorted(RAW_IMAGES_DIR.glob("*.json")):
        img_path = json_path.with_suffix(".png")
        if img_path.exists():
            pairs.append((img_path, json_path))

    if not pairs:
        raise RuntimeError(f"No .png + .json pairs found in {RAW_IMAGES_DIR}")

    random.seed(RANDOM_SEED)
    random.shuffle(pairs)

    val_count = max(1, int(len(pairs) * VAL_RATIO))
    splits = {
        "val": pairs[:val_count],
        "train": pairs[val_count:],
    }

    for split_name, split_pairs in splits.items():
        img_out_dir = OUT_BASE_DIR / "images" / split_name
        lbl_out_dir = OUT_BASE_DIR / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for img_path, json_path in split_pairs:
            yolo_lines = convert_polygon_to_yolo(json_path)
            if not yolo_lines:
                continue

            shutil.copy2(img_path, img_out_dir / img_path.name)
            lbl_path = lbl_out_dir / f"{img_path.stem}.txt"
            lbl_path.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

    yaml_path = OUT_BASE_DIR / "data.yaml"
    yaml_content = (
        f"path: {OUT_BASE_DIR.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        "  0: smartblock\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")

    print(f"Total pairs converted: {len(pairs)}")
    print(f"Train: {len(splits['train'])} | Val: {len(splits['val'])}")
    print(f"Dataset config written to: {yaml_path}")


if __name__ == "__main__":
    main()

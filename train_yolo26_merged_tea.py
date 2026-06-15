from __future__ import annotations

import re
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent

# Hardcoded training configuration. Edit values here directly when needed.
MODEL_PATH = ROOT / "yolo26n.pt"
OUTPUT_DATASET_DIR = Path(r"O:\yolo_tea\datasets\merged_tea_yolo26_8cls")
PROJECT_DIR = ROOT / "runs" / "train_yolo26_merged"
RUN_NAME = "tea_yolo26_8cls_cuda"

DEVICE = "0"
EPOCHS = 300
PATIENCE = 30
IMG_SIZE = 640
BATCH_SIZE = 16
WORKERS = 8
SEED = 42
CACHE = False
EXIST_OK = True

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Final class list. The merged dataset will only contain these 8 classes.
TARGET_NAMES = [
    "Black rot of tea",
    "Brown blight of tea",
    "Leaf rust of tea",
    "Red Spider infested tea leaf",
    "Tea Mosquito bug infested leaf",
    "Tea leaf",
    "White spot of tea",
    "disease",
]

# All source datasets are read-only. The script writes a new normalized dataset.
SOURCE_DATASETS = [
    Path(r"O:\yolo_tea\datasets\TeaLeafDisease.v1i.yolo26"),
    Path(r"O:\yolo_tea\datasets\Tea Leaves Health Check 2.0.v2i.yolo26"),
    Path(r"O:\yolo_tea\datasets\tea.v4i.yolo26"),
    Path(r"O:\yolo_tea\datasets\Tea-Leaf-Detection.yolo26"),
    Path(r"O:\yolo_tea\datasets\sub\red-spider-infested.v1i.yolo26"),
    Path(r"O:\yolo_tea\datasets\sub\tea-mosquito-bug-infested.v1i.yolo26"),
    Path(r"O:\yolo_tea\datasets\sub\white-spot.v1i.yolo26"),
    Path(r"O:\yolo_tea\datasets\sub\black-rot.v1i.yolo26"),
    Path(r"O:\yolo_tea\datasets\sub\brown-blight.v1i.yolo26"),
    Path(r"O:\yolo_tea\datasets\sub\leaf-rust.v1i.yolo26"),
    Path(r"O:\yolo_tea\datasets\healthy_leaves.v1i.yolo26"),
    Path(r"O:\yolo_tea\datasets\datasets"),
]

NEGATIVE_ONLY_DATASETS = {
    "healthy leaves v1i yolo26",
}

CLASS_ALIASES = {
    "black rot of tea": "Black rot of tea",
    "black rot": "Black rot of tea",
    "black-rot": "Black rot of tea",
    "brown blight of tea": "Brown blight of tea",
    "brown blight": "Brown blight of tea",
    "brown-blight": "Brown blight of tea",
    "leaf rust of tea": "Leaf rust of tea",
    "leaf rust": "Leaf rust of tea",
    "leaf-rust": "Leaf rust of tea",
    "red spider infested tea leaf": "Red Spider infested tea leaf",
    "red spider infested": "Red Spider infested tea leaf",
    "red-spider-infested": "Red Spider infested tea leaf",
    "tea mosquito bug infested leaf": "Tea Mosquito bug infested leaf",
    "tea mosquito bug infested": "Tea Mosquito bug infested leaf",
    "tea-mosquito-bug-infested": "Tea Mosquito bug infested leaf",
    "tea leaf": "Tea leaf",
    "tea leaves": "Tea leaf",
    "tea-leaf": "Tea leaf",
    "white spot of tea": "White spot of tea",
    "white spot": "White spot of tea",
    "white-spot": "White spot of tea",
    "disease": "disease",
}


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return slug or "dataset"


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_class_names(dataset_dir: Path) -> list[str]:
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        return []

    data = load_yaml(yaml_path)
    names = data.get("names", [])
    if isinstance(names, dict):
        return [str(names[index]) for index in sorted(names)]
    return [str(name) for name in names]


def build_class_mapping(dataset_dir: Path) -> dict[int, int | None]:
    dataset_key = normalize_text(dataset_dir.name)
    class_names = get_class_names(dataset_dir)

    if dataset_key in NEGATIVE_ONLY_DATASETS:
        return {index: None for index in range(len(class_names))}

    mapping: dict[int, int | None] = {}
    target_index = {name: index for index, name in enumerate(TARGET_NAMES)}

    for old_id, old_name in enumerate(class_names):
        normalized = normalize_text(old_name)
        target_name = CLASS_ALIASES.get(normalized)
        mapping[old_id] = target_index[target_name] if target_name in target_index else None

    return mapping


def find_split_dir(dataset_dir: Path, split: str, kind: str) -> Path | None:
    candidates = []
    if split == "valid":
        candidates.extend(["valid", "val"])
    elif split == "val":
        candidates.extend(["val", "valid"])
    else:
        candidates.append(split)

    for split_name in candidates:
        path = dataset_dir / split_name / kind
        if path.exists():
            return path
    return None


def image_to_label_path(image_path: Path, image_dir: Path, label_dir: Path | None) -> Path | None:
    if label_dir is None:
        return None

    relative = image_path.relative_to(image_dir)
    return (label_dir / relative).with_suffix(".txt")


def backup_source_metadata(dataset_dir: Path, source_slug: str) -> None:
    backup_dir = OUTPUT_DATASET_DIR / "_backup_original" / source_slug
    backup_dir.mkdir(parents=True, exist_ok=True)

    yaml_path = dataset_dir / "data.yaml"
    if yaml_path.exists():
        shutil.copy2(yaml_path, backup_dir / "data.yaml")

    for split in ("train", "valid", "test"):
        label_dir = find_split_dir(dataset_dir, split, "labels")
        if label_dir is None:
            continue

        target_label_dir = backup_dir / split / "labels"
        target_label_dir.mkdir(parents=True, exist_ok=True)
        for label_path in label_dir.rglob("*.txt"):
            target_path = target_label_dir / label_path.relative_to(label_dir)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(label_path, target_path)


def remap_label_file(label_path: Path | None, class_mapping: dict[int, int | None]) -> list[str]:
    if label_path is None or not label_path.exists():
        return []

    output_lines: list[str] = []
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            try:
                old_class_id = int(float(parts[0]))
            except ValueError:
                continue

            new_class_id = class_mapping.get(old_class_id)
            if new_class_id is None:
                continue

            output_lines.append(" ".join([str(new_class_id), *parts[1:5]]))

    return output_lines


def merge_dataset(dataset_dir: Path, split: str, image_counter: int) -> int:
    image_dir = find_split_dir(dataset_dir, split, "images")
    label_dir = find_split_dir(dataset_dir, split, "labels")
    if image_dir is None:
        return image_counter

    source_slug = slugify(dataset_dir.name)
    class_mapping = build_class_mapping(dataset_dir)

    out_image_dir = OUTPUT_DATASET_DIR / split / "images"
    out_label_dir = OUTPUT_DATASET_DIR / split / "labels"
    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)

    for image_path in sorted(path for path in image_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES):
        image_counter += 1
        output_stem = f"{source_slug}_{split}_{image_counter:08d}_{slugify(image_path.stem)}"
        output_image_path = out_image_dir / f"{output_stem}{image_path.suffix.lower()}"
        output_label_path = out_label_dir / f"{output_stem}.txt"

        source_label_path = image_to_label_path(image_path, image_dir, label_dir)
        remapped_lines = remap_label_file(source_label_path, class_mapping)

        shutil.copy2(image_path, output_image_path)
        with output_label_path.open("w", encoding="utf-8") as f:
            if remapped_lines:
                f.write("\n".join(remapped_lines) + "\n")

    return image_counter


def write_data_yaml() -> Path:
    data_yaml = OUTPUT_DATASET_DIR / "data.yaml"
    data = {
        "path": str(OUTPUT_DATASET_DIR),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(TARGET_NAMES),
        "names": TARGET_NAMES,
    }

    with data_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    return data_yaml


def write_merge_report() -> None:
    report_path = OUTPUT_DATASET_DIR / "merge_report.txt"
    lines = [
        "Merged tea disease YOLO dataset",
        "",
        "Final classes:",
        *[f"{index}: {name}" for index, name in enumerate(TARGET_NAMES)],
        "",
        "Source datasets:",
    ]

    for dataset_dir in SOURCE_DATASETS:
        class_names = get_class_names(dataset_dir)
        mapping = build_class_mapping(dataset_dir)
        lines.append(f"- {dataset_dir}")
        for old_id, old_name in enumerate(class_names):
            new_id = mapping.get(old_id)
            mapped = "negative/ignored" if new_id is None else f"{new_id}: {TARGET_NAMES[new_id]}"
            lines.append(f"  {old_id}: {old_name} -> {mapped}")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_merged_dataset() -> Path:
    if OUTPUT_DATASET_DIR.exists():
        shutil.rmtree(OUTPUT_DATASET_DIR)
    OUTPUT_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    for dataset_dir in SOURCE_DATASETS:
        if not dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")
        backup_source_metadata(dataset_dir, slugify(dataset_dir.name))

    image_counter = 0
    for split in ("train", "valid", "test"):
        for dataset_dir in SOURCE_DATASETS:
            image_counter = merge_dataset(dataset_dir, split, image_counter)

    data_yaml = write_data_yaml()
    write_merge_report()
    return data_yaml


def train(data_yaml: Path) -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO26 model file does not exist: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=EXIST_OK,
        optimizer="auto",
        pretrained=True,
        cache=CACHE,
        seed=SEED,
        deterministic=True,
        save=True,
        save_period=30,
        val=True,
    )


def main() -> None:
    data_yaml = prepare_merged_dataset()
    train(data_yaml)


if __name__ == "__main__":
    main()

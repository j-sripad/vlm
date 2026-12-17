
import json
import hashlib
import unicodedata

from pathlib import Path
from PIL import Image, ImageOps


OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(text):
    text = unicodedata.normalize("NFC", text)

    lines = [
        " ".join(line.split())
        for line in text.splitlines()
    ]

    return "\n".join(lines).strip()


def text_hash(text):

    normalized = " ".join(
        text.casefold().split()
    )

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def image_hash(image):

    image = image.convert("RGB")

    dimensions = (
        f"{image.width}x{image.height}:RGB"
    ).encode()

    return hashlib.sha256(
        dimensions + image.tobytes()
    ).hexdigest()


def read_jsonl(path):

    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def clean_text_dataset():

    input_path = Path(
        "data/raw/fineweb/documents.jsonl"
    )

    records = {}
    stats = {
        "total": 0,
        "too_short": 0,
        "duplicates": 0
    }

    for row in read_jsonl(input_path):

        stats["total"] += 1

        text = normalize_text(row["text"])

        if len(text.split()) < 30:
            stats["too_short"] += 1
            continue

        fingerprint = text_hash(text)

        if fingerprint in records:
            stats["duplicates"] += 1
            continue

        row["text"] = text
        row["content_hash"] = fingerprint

        records[fingerprint] = row

    stats["kept"] = len(records)

    print("Text cleaning:", stats)

    return list(records.values())


def clean_image_dataset():

    root = Path("data/raw/coco_text")
    input_path = root / "captions.jsonl"

    records = {}

    stats = {
        "total": 0,
        "invalid": 0,
        "too_small": 0,
        "missing_captions": 0,
        "duplicates": 0
    }

    for row in read_jsonl(input_path):

        stats["total"] += 1

        path = root / row["image"]

        try:
            with Image.open(path) as original:
                image = ImageOps.exif_transpose(
                    original
                ).convert("RGB")

                if min(image.size) < 128:
                    stats["too_small"] += 1
                    continue

                fingerprint = image_hash(image)

        except (OSError, ValueError):
            stats["invalid"] += 1
            continue

        captions = list(dict.fromkeys(
            normalize_text(c)
            for c in row["captions"]
            if isinstance(c, str) and c.strip()
        ))

        if not captions:
            stats["missing_captions"] += 1
            continue

        if fingerprint in records:

            # Preserve additional valid captions.
            existing = records[fingerprint]

            existing["captions"] = list(
                dict.fromkeys(
                    existing["captions"] + captions
                )
            )

            stats["duplicates"] += 1
            continue

        row["image"] = str(path)
        row["captions"] = captions
        row["content_hash"] = fingerprint

        records[fingerprint] = row

    stats["kept"] = len(records)

    print("Image cleaning:", stats)

    return list(records.values())


def save_splits(records, name):

    counts = {
        "train": 0,
        "validation": 0
    }

    train_path = OUTPUT_DIR / f"{name}_train.jsonl"
    val_path = OUTPUT_DIR / f"{name}_val.jsonl"

    with (
        train_path.open("w", encoding="utf-8") as train,
        val_path.open("w", encoding="utf-8") as val
    ):

        for row in records:

            # Stable 90/10 content-based split.
            bucket = int(
                row["content_hash"][:8], 16
            ) % 100

            line = json.dumps(
                row,
                ensure_ascii=False
            ) + "\n"

            if bucket < 10:
                val.write(line)
                counts["validation"] += 1
            else:
                train.write(line)
                counts["train"] += 1

    print(f"{name} split:", counts)


if __name__ == "__main__":

    text_records = clean_text_dataset()

    image_records = clean_image_dataset()

    save_splits(text_records, "text")

    save_splits(image_records, "images")

    print("Data cleaning complete.")

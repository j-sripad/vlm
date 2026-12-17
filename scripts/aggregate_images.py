
import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


OUTPUT_DIR = Path("data/raw/coco_text")
IMAGE_DIR = OUTPUT_DIR / "images"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

NUM_IMAGES = 200

dataset = load_dataset(
    "howard-hou/COCO-Text",
    split="train",
    streaming=True
)

saved = 0

with (OUTPUT_DIR / "captions.jsonl").open(
    "w", encoding="utf-8"
) as file:

    for row in tqdm(
        dataset.take(NUM_IMAGES),
        total=NUM_IMAGES
    ):

        image = row["image"].convert("RGB")

        filename = f"{row['image_id']}.jpg"
        image_path = IMAGE_DIR / filename

        image.save(image_path, format="JPEG", quality=95)

        record = {
            "id": f"coco-{row['image_id']}",
            "source": "howard-hou/COCO-Text",
            "type": "image_caption",
            "image": f"images/{filename}",
            "captions": row["caption"],
            "width": image.width,
            "height": image.height,
            "ocr_tokens": row.get("ocr_tokens", []),
            "ocr_info": row.get("ocr_info", [])
        }

        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

        saved += 1

print(f"Saved {saved} images.")

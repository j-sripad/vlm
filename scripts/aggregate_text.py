
import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


OUTPUT_DIR = Path("data/raw/fineweb")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


NUM_SAMPLES = 2000

dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True
)


output_path = OUTPUT_DIR / "documents.jsonl"


with output_path.open("w", encoding="utf-8") as file:

    for row in tqdm(
        dataset.take(NUM_SAMPLES),
        total=NUM_SAMPLES
    ):

        record = {
            "id": row["id"],
            "source": "fineweb-edu",
            "type": "text",
            "text": row["text"],
            "url": row.get("url"),
            "quality_score": row.get("score"),
            "image": None
        }

        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

print(f"Saved documents to {output_path}")
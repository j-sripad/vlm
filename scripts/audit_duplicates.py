
import json
from pathlib import Path

from datasketch import MinHash, MinHashLSH
from PIL import Image
import imagehash


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def shingles(text, n=5):
    words = text.casefold().split()

    return {
        " ".join(words[i:i+n])
        for i in range(len(words) - n + 1)
    }


def make_minhash(items):
    mh = MinHash(num_perm=128)

    for item in items:
        mh.update(item.encode("utf-8"))

    return mh


# Text overlap between train and validation.

index = MinHashLSH(
    threshold=0.7,
    num_perm=128
)

train_shingles = {}

for row in read_jsonl(
    "data/processed/text_train.jsonl"
):

    items = shingles(row["text"])
    key = row["content_hash"]

    index.insert(key, make_minhash(items))
    train_shingles[key] = items


text_matches = 0

for row in read_jsonl(
    "data/processed/text_val.jsonl"
):

    items = shingles(row["text"])

    for candidate in index.query(make_minhash(items)):

        other = train_shingles[candidate]

        similarity = (
            len(items & other) /
            max(1, len(items | other))
        )

        if similarity >= 0.8:

            text_matches += 1

            print(
                "TEXT MATCH:",
                row["id"],
                candidate,
                round(similarity, 3)
            )


# Image overlap between train and validation.

def perceptual_hash(path):
    with Image.open(path) as image:
        return imagehash.phash(image)


train_images = [
    (row["id"], perceptual_hash(row["image"]))
    for row in read_jsonl(
        "data/processed/images_train.jsonl"
    )
]

image_matches = 0

for row in read_jsonl(
    "data/processed/images_val.jsonl"
):

    current = perceptual_hash(row["image"])

    for train_id, other_hash in train_images:

        distance = current - other_hash

        if distance <= 6:
            image_matches += 1

            print(
                "IMAGE MATCH:",
                row["id"],
                train_id,
                "distance:", distance
            )

print("Text matches:", text_matches)
print("Image matches:", image_matches)

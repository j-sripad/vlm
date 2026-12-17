
import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


VOCAB_SIZE = 8192

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|image|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>"
]


def training_corpus():

    with open(
        "data/processed/text_train.jsonl",
        encoding="utf-8"
    ) as file:

        for line in file:
            row = json.loads(line)
            yield row["text"]

    with open(
        "data/processed/images_train.jsonl",
        encoding="utf-8"
    ) as file:

        for line in file:
            row = json.loads(line)

            for caption in row["captions"]:
                yield caption


tokenizer = Tokenizer(
    BPE(unk_token="<|unk|>")
)

tokenizer.pre_tokenizer = ByteLevel(
    add_prefix_space=False
)

tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size=VOCAB_SIZE,
    min_frequency=2,
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=ByteLevel.alphabet(),
    show_progress=True
)

tokenizer.train_from_iterator(
    training_corpus(),
    trainer=trainer
)

output_dir = Path("artifacts/tokenizer")
output_dir.mkdir(parents=True, exist_ok=True)

tokenizer.save(
    str(output_dir / "tokenizer.json")
)

tokenizer.model.save(str(output_dir))

print(
    "Actual vocabulary size:",
    tokenizer.get_vocab_size()
)

for token in SPECIAL_TOKENS:
    print(token, tokenizer.token_to_id(token))


text = "A dog is running in the park."

encoding = tokenizer.encode(text)

print("Original:", text)
print("Tokens:", encoding.tokens)
print("IDs:", encoding.ids)
print("Decoded:", tokenizer.decode(encoding.ids))

assert tokenizer.decode(encoding.ids) == text

print("Tokenizer training successful.")

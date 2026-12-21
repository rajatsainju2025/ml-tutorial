import hashlib, random
import numpy as np
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer

SOURCES = [  # name, config, text column, number of docs
    ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 100_000),
    ("codeparrot/codeparrot-clean", None, "content", 10_000),
]

docs, seen = [], set()
for name, config, column, limit in SOURCES:
    stream = load_dataset(name, config, split="train", streaming=True)
    for row in stream.take(limit):
        text = row[column].strip()
        key = hashlib.md5(text.encode()).digest()
        if len(text) > 200 and key not in seen:  # skip junk and copies
            seen.add(key)
            docs.append(text)
random.Random(0).shuffle(docs)                   # mix web and code

END = "<|endoftext|>"
tok = ByteLevelBPETokenizer()
tok.train_from_iterator(docs[:20_000], vocab_size=16_384, special_tokens=[END])
tok.save("tokenizer.json")

cut = len(docs) // 100                           # 1% for validation
for split, part in [("val", docs[:cut]), ("train", docs[cut:])]:
    with open(split + ".bin", "wb") as f:
        for text in part:
            ids = tok.encode(text).ids + [tok.token_to_id(END)]
            np.array(ids, dtype=np.uint16).tofile(f)

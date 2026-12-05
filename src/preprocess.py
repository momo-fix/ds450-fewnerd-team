"""
Preprocessing pipeline for the nlp project using Few-NERD Supervised.
Downloads raw data, deduplicates training sentences, converts IO tags to BIO format,
handles rare/unknown tokens, and saves reproducible splits to data/processed/.
"""

import json
import os
import random
from collections import Counter
import numpy as np
from datasets import load_dataset

RANDOM_SEED = 42

COARSE_LABELS = {
    0: "O",
    1: "Art",
    2: "Building",
    3: "Event",
    4: "Location",
    5: "Organization",
    6: "Other",
    7: "Person",
    8: "Product",
}


def set_seed(seed: int = RANDOM_SEED) -> None:
    "Fix the  random seeds for reproducibility across the runs."
    random.seed(seed)
    np.random.seed(seed)


def io_to_bio(tag_ids: list[int]) -> list[str]:
    "Convert Few-NERD from IO tag IDs into BIO tag strings."
    bio_tags = []
    prev_label = "O"
    for tag_id in tag_ids:
        label = COARSE_LABELS[int(tag_id)]
        if label == "O":
            bio_tags.append("O")
        elif label != prev_label:
            bio_tags.append(f"B-{label}")
        else:
            bio_tags.append(f"I-{label}")
        prev_label = label
    return bio_tags


def map_unknown_token(token: str, vocab: set[str]) -> str:
    "Map the unknown tokens to informative orthographic placeholders."
    if token in vocab:
        return token
    if token.isdigit():
        return "<UNK_NUM>"
    if token[0].isupper():
        return "<UNK_CAP>"
    return "<UNK>"


def process_split(records: list[dict], deduplicate: bool = False) -> list[dict]:
    "Cleaning the data from the common issues"
    seen = set()
    processed = []

    for row in records:
        tokens = [str(tok).strip() for tok in row["tokens"] if str(tok).strip()]
        tags = row["ner_tags"]

        if not tokens or len(tokens) != len(tags):
            continue

        if deduplicate:
            key = (tuple(tokens), tuple(tags))
            if key in seen:
                continue
            seen.add(key)

        bio_tags = io_to_bio(tags)
        processed.append({"tokens": tokens, "bio_tags": bio_tags})

    return processed


def main() -> None:
    "Execute the preprocessing and save the raw data and the processed data in separate files."
    set_seed(RANDOM_SEED)

    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    print("1. Loading DFKI-SLT/few-nerd (supervised) from Hugging Face...", flush=True)
    dataset = load_dataset("DFKI-SLT/few-nerd", "supervised")

    for split_name in ["train", "validation", "test"]:
        raw_path = os.path.join("data", "raw", f"{split_name}_raw.jsonl")
        with open(raw_path, "w", encoding="utf-8") as f:
            for item in dataset[split_name]:
                f.write(json.dumps({
                    "id": item["id"],
                    "tokens": item["tokens"],
                    "ner_tags": item["ner_tags"],
                }) + "\n")

    print("2. Cleaning and converting IO labels to BIO format...", flush=True)
    train_data = process_split(dataset["train"], deduplicate=True)
    val_data = process_split(dataset["validation"], deduplicate=False)
    test_data = process_split(dataset["test"], deduplicate=False)

    print(f"   Train sentences (after deduplication): {len(train_data)}", flush=True)
    print(f"   Validation sentences: {len(val_data)}", flush=True)
    print(f"   Test sentences: {len(test_data)}", flush=True)

    print("3. Building training vocabulary (min_freq=2)...", flush=True)
    token_counts = Counter(tok for row in train_data for tok in row["tokens"])
    vocab = {tok for tok, count in token_counts.items() if count >= 2}

    special_tokens = ["<PAD>", "<UNK>", "<UNK_CAP>", "<UNK_NUM>"]
    token2id = {tok: idx for idx, tok in enumerate(special_tokens)}
    for tok in sorted(vocab):
        token2id[tok] = len(token2id)

    all_bio_tags = sorted({tag for row in train_data for tag in row["bio_tags"]})
    tag2id = {tag: idx for idx, tag in enumerate(all_bio_tags)}

    splits = {"train": train_data, "validation": val_data, "test": test_data}
    for split_name, rows in splits.items():
        out_path = os.path.join("data", "processed", f"{split_name}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for row in rows:
                mapped_tokens = [map_unknown_token(t, vocab) for t in row["tokens"]]
                f.write(json.dumps({
                    "tokens": row["tokens"],
                    "mapped_tokens": mapped_tokens,
                    "bio_tags": row["bio_tags"],
                }) + "\n")

    meta = {
        "seed": RANDOM_SEED,
        "min_freq": 2,
        "vocab_size": len(token2id),
        "num_tags": len(tag2id),
        "token2id": token2id,
        "tag2id": tag2id,
        "id2tag": {str(v): k for k, v in tag2id.items()},
    }
    with open(os.path.join("data", "processed", "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Done! Vocabulary size: {len(token2id)} | BIO tag count: {len(tag2id)}", flush=True)


if __name__ == "__main__":
    main()

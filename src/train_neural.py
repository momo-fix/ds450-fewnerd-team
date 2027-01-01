"""
Neural Model: Bidirectional LSTM (BiLSTM) tagger for coarse-grained NER on Few-NERD.

Loads the processed BIO-tagged splits produced by src/preprocess.py, caps the vocabulary
at the most frequent training tokens (keeps the saved model small), trains a 2-layer
BiLSTM with early stopping on validation entity-token F1, tunes a small hyperparameter
grid on the validation set, and saves the best model to models/bilstm_ner.pt.
"""

import json
import os
import random
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

RANDOM_SEED = 42
DATA_DIR = os.path.join("data", "processed")
MODEL_PATH = os.path.join("models", "bilstm_ner.pt")
RESULTS_PATH = os.path.join("models", "neural_results.json")
SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<UNK_CAP>", "<UNK_NUM>"]
MAX_VOCAB = 30000
PAD_LABEL = -100
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 15
PATIENCE = 3

# Small grid tuned on the validation set: (embedding_dim, hidden_dim, dropout)
HYPERPARAM_GRID = [
    {"embedding_dim": 64, "hidden_dim": 128, "dropout": 0.3, "num_layers": 2},
    {"embedding_dim": 64, "hidden_dim": 128, "dropout": 0.5, "num_layers": 2},
    {"embedding_dim": 100, "hidden_dim": 128, "dropout": 0.3, "num_layers": 2},
]


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds (Python, NumPy, PyTorch) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str) -> list[dict]:
    """Load a processed JSONL dataset split."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def map_token(token: str, token2id: dict) -> int:
    """Map a token to its id, using orthographic UNK buckets (same scheme as preprocess.py)."""
    if token in token2id:
        return token2id[token]
    if token.isdigit():
        return token2id["<UNK_NUM>"]
    if token[:1].isupper():
        return token2id["<UNK_CAP>"]
    return token2id["<UNK>"]


def build_capped_vocab(train_rows: list[dict], max_vocab: int = MAX_VOCAB) -> dict:
    """Build a token2id dict limited to the `max_vocab` most frequent training tokens."""
    counts = Counter(tok for row in train_rows for tok in row["mapped_tokens"] if tok not in SPECIAL_TOKENS)
    token2id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    # Sort by (-frequency, token) so the vocabulary is deterministic.
    for tok, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_vocab]:
        token2id[tok] = len(token2id)
    return token2id


def encode_rows(rows: list[dict], token2id: dict, tag2id: dict) -> list[tuple[list[int], list[int]]]:
    """Convert rows into (token_ids, tag_ids) pairs, skipping empty sentences."""
    data = []
    for row in rows:
        if not row["mapped_tokens"]:
            continue
        x = [map_token(t, token2id) for t in row["mapped_tokens"]]
        y = [tag2id[t] for t in row["bio_tags"]]
        data.append((x, y))
    return data


def make_batches(data: list, batch_size: int, shuffle: bool, rng: random.Random):
    """Yield padded (tokens, labels, lengths) tensors; labels are padded with -100."""
    idx = list(range(len(data)))
    if shuffle:
        rng.shuffle(idx)
    for start in range(0, len(idx), batch_size):
        batch = [data[i] for i in idx[start:start + batch_size]]
        max_len = max(len(x) for x, _ in batch)
        xs = torch.zeros((len(batch), max_len), dtype=torch.long)
        ys = torch.full((len(batch), max_len), PAD_LABEL, dtype=torch.long)
        for b, (x, y) in enumerate(batch):
            xs[b, :len(x)] = torch.tensor(x)
            ys[b, :len(y)] = torch.tensor(y)
        yield xs, ys, torch.tensor([len(x) for x, _ in batch])


class BiLSTMTagger(nn.Module):
    """Embedding -> multi-layer BiLSTM -> dropout -> linear tag classifier."""

    def __init__(self, vocab_size: int, num_tags: int, embedding_dim: int = 64,
                 hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.3):
        """Create layers; padding index 0 is kept at a zero embedding."""
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_dim, num_tags)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Return per-token tag logits of shape (batch, seq_len, num_tags)."""
        emb = self.embedding(tokens)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=tokens.size(1))
        return self.classifier(self.dropout(out))


def compute_token_f1_non_o(y_true_list: list[list[int]], y_pred_list: list[list[int]], o_id: int) -> float:
    """Micro-F1 over non-'O' entity tokens (identical logic to train_baseline.py)."""
    tp = fp = fn = 0
    for y_true, y_pred in zip(y_true_list, y_pred_list):
        for yt, yp in zip(y_true, y_pred):
            if yt == o_id and yp == o_id:
                continue
            elif yt == yp:
                tp += 1
            else:
                if yp != o_id:
                    fp += 1
                if yt != o_id:
                    fn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


@torch.no_grad()
def predict(model: BiLSTMTagger, seqs: list[list[int]], device: str = "cpu", batch_size: int = 256):
    """Predict tag ids and softmax confidences for a list of token-id sequences."""
    model.eval()
    preds, confs = [], []
    for start in range(0, len(seqs), batch_size):
        chunk = seqs[start:start + batch_size]
        lengths = torch.tensor([max(len(s), 1) for s in chunk])
        xs = torch.zeros((len(chunk), int(lengths.max())), dtype=torch.long)
        for b, s in enumerate(chunk):
            if s:
                xs[b, :len(s)] = torch.tensor(s)
        probs = torch.softmax(model(xs.to(device), lengths), dim=-1)
        p_max, p_idx = probs.max(dim=-1)
        for b, s in enumerate(chunk):
            preds.append(p_idx[b, :len(s)].tolist())
            confs.append(p_max[b, :len(s)].tolist())
    return preds, confs


def train_one_config(hp: dict, train_data: list, val_data: list, vocab_size: int,
                     num_tags: int, o_id: int, device: str) -> tuple[dict, float, list]:
    """Train one configuration with early stopping; return best state_dict, val F1, history."""
    set_seed(RANDOM_SEED)
    rng = random.Random(RANDOM_SEED)
    model = BiLSTMTagger(vocab_size, num_tags, **hp).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_LABEL)
    val_x = [x for x, _ in val_data]
    val_y = [y for _, y in val_data]

    best_f1, best_state, history, bad_epochs = -1.0, None, [], 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        for xs, ys, lengths in make_batches(train_data, BATCH_SIZE, True, rng):
            xs, ys = xs.to(device), ys.to(device)
            optimizer.zero_grad()
            logits = model(xs, lengths)
            loss = loss_fn(logits.reshape(-1, num_tags), ys.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        val_preds, _ = predict(model, val_x, device)
        val_f1 = compute_token_f1_non_o(val_y, val_preds, o_id)
        history.append({"epoch": epoch, "train_loss": round(total_loss / max(n_batches, 1), 4), "val_f1": round(val_f1, 4)})
        print(f"   epoch {epoch:>2} | loss={total_loss / max(n_batches, 1):.4f} | val entity-token F1={val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"   early stopping (no improvement for {PATIENCE} epochs)", flush=True)
                break
    return best_state, best_f1, history


def main() -> None:
    """Tune BiLSTM hyperparameters on validation set and save the best model."""
    set_seed(RANDOM_SEED)
    needed = [os.path.join(DATA_DIR, f) for f in ("metadata.json", "train.jsonl", "validation.jsonl")]
    missing = [p for p in needed if not os.path.exists(p)]
    if missing:
        print(f"ERROR: missing processed data files: {missing}\nRun `python src/preprocess.py` first.", file=sys.stderr)
        sys.exit(1)

    os.makedirs("models", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(os.path.join(DATA_DIR, "metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    tag2id = meta["tag2id"]
    id2tag = {int(k): v for k, v in meta["id2tag"].items()}
    o_id = tag2id["O"]

    print("1. Loading processed train and validation splits...", flush=True)
    train_rows = load_jsonl(os.path.join(DATA_DIR, "train.jsonl"))
    val_rows = load_jsonl(os.path.join(DATA_DIR, "validation.jsonl"))
    token2id = build_capped_vocab(train_rows)
    print(f"   capped vocabulary: {len(token2id)} tokens (device={device})", flush=True)
    train_data = encode_rows(train_rows, token2id, tag2id)
    val_data = encode_rows(val_rows, token2id, tag2id)

    print("2. Hyperparameter tuning on validation set...", flush=True)
    best = {"f1": -1.0}
    all_results = []
    for hp in HYPERPARAM_GRID:
        print(f" Config: {hp}", flush=True)
        state, f1, history = train_one_config(hp, train_data, val_data, len(token2id), len(tag2id), o_id, device)
        all_results.append({"hyperparams": hp, "best_val_f1": round(f1, 4), "history": history})
        if f1 > best["f1"]:
            best = {"f1": f1, "hp": hp, "state": state}

    hyperparams = {**best["hp"], "vocab_size": len(token2id), "num_tags": len(tag2id)}
    torch.save({"state_dict": best["state"], "hyperparams": hyperparams, "tag2id": tag2id,
                "id2tag": id2tag, "token2id": token2id}, MODEL_PATH)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"best_hyperparams": best["hp"], "best_val_f1": round(best["f1"], 4),
                   "random_seed": RANDOM_SEED, "configs": all_results}, f, indent=2)

    print(f"\nBest config: {best['hp']} (Val F1: {best['f1']:.4f})", flush=True)
    print(f"Saved model to {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / (1024 * 1024):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()

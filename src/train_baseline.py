"""
Classical Baseline Model: First-Order Hidden Markov Model (HMM) with Viterbi Decoding.
Trains transition, emission, and initial state probabilities on the BIO-tagged Few-NERD
training set, tunes Laplace smoothing alpha on the validation set, and saves the model.
"""

import json
import os
import random
import numpy as np

RANDOM_SEED = 42


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def load_jsonl(path: str) -> list[dict]:
    """Load processed JSONL dataset split."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class HiddenMarkovModelNER:
    """First-order Hidden Markov Model for Named Entity Recognition."""

    def __init__(self, num_tags: int, vocab_size: int, alpha: float = 0.1):
        self.num_tags = num_tags
        self.vocab_size = vocab_size
        self.alpha = alpha
        self.log_init = None
        self.log_trans = None
        self.log_emit = None

    def fit(self, sequences_x: list[list[int]], sequences_y: list[list[int]]) -> None:
        """Estimate initial, transition, and emission log-probabilities with Laplace smoothing."""
        init_counts = np.full(self.num_tags, self.alpha, dtype=np.float64)
        trans_counts = np.full((self.num_tags, self.num_tags), self.alpha, dtype=np.float64)
        emit_counts = np.full((self.num_tags, self.vocab_size), self.alpha, dtype=np.float64)

        for x_seq, y_seq in zip(sequences_x, sequences_y):
            if not x_seq:
                continue
            init_counts[y_seq[0]] += 1.0
            emit_counts[y_seq[0], x_seq[0]] += 1.0

            for t in range(1, len(x_seq)):
                prev_tag = y_seq[t - 1]
                curr_tag = y_seq[t]
                curr_tok = x_seq[t]
                trans_counts[prev_tag, curr_tag] += 1.0
                emit_counts[curr_tag, curr_tok] += 1.0

        self.log_init = np.log(init_counts / init_counts.sum())
        self.log_trans = np.log(trans_counts / trans_counts.sum(axis=1, keepdims=True))
        self.log_emit = np.log(emit_counts / emit_counts.sum(axis=1, keepdims=True))

    def viterbi_decode(self, x_seq: list[int]) -> list[int]:
        """Decode the highest-probability tag sequence for a single tokenized sentence."""
        T = len(x_seq)
        if T == 0:
            return []

        dp = np.zeros((T, self.num_tags), dtype=np.float64)
        backpointers = np.zeros((T, self.num_tags), dtype=np.int32)

        dp[0] = self.log_init + self.log_emit[:, x_seq[0]]

        for t in range(1, T):
            scores = dp[t - 1][:, None] + self.log_trans
            backpointers[t] = np.argmax(scores, axis=0)
            dp[t] = scores[backpointers[t], np.arange(self.num_tags)] + self.log_emit[:, x_seq[t]]

        best_path = [0] * T
        best_path[-1] = int(np.argmax(dp[-1]))
        for t in range(T - 1, 0, -1):
            best_path[t - 1] = int(backpointers[t, best_path[t]])

        return best_path

    def predict(self, sequences_x: list[list[int]]) -> list[list[int]]:
        """Run Viterbi decoding across a list of sentences."""
        return [self.viterbi_decode(seq) for seq in sequences_x]

    def save(self, filepath: str) -> None:
        """Save trained HMM log-probability matrices to disk."""
        np.savez_compressed(
            filepath,
            log_init=self.log_init,
            log_trans=self.log_trans,
            log_emit=self.log_emit,
            alpha=np.array([self.alpha]),
        )


def encode_split(rows: list[dict], token2id: dict, tag2id: dict) -> tuple[list[list[int]], list[list[int]]]:
    """Convert mapped tokens and BIO tags into integer ID sequences."""
    unk_id = token2id["<UNK>"]
    x_list = [[token2id.get(tok, unk_id) for tok in row["mapped_tokens"]] for row in rows]
    y_list = [[tag2id[tag] for tag in row["bio_tags"]] for row in rows]
    return x_list, y_list


def compute_token_f1_non_o(y_true_list: list[list[int]], y_pred_list: list[list[int]], o_id: int) -> float:
    """Compute micro-F1 over non-'O' entity tokens for fast validation tuning."""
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


def main() -> None:
    """Train HMM baseline, tune smoothing alpha on validation set, and save best model."""
    set_seed(RANDOM_SEED)
    os.makedirs("models", exist_ok=True)

    with open("data/processed/metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    token2id = meta["token2id"]
    tag2id = meta["tag2id"]
    o_id = tag2id["O"]

    print("1. Loading processed train and validation splits...", flush=True)
    train_rows = load_jsonl("data/processed/train.jsonl")
    val_rows = load_jsonl("data/processed/validation.jsonl")

    X_train, y_train = encode_split(train_rows, token2id, tag2id)
    X_val, y_val = encode_split(val_rows, token2id, tag2id)

    print("2. Tuning Laplace smoothing hyperparameter (alpha) on validation set...", flush=True)
    alphas = [0.01, 0.05, 0.1, 0.5, 1.0]
    best_alpha = None
    best_val_f1 = -1.0
    best_model = None

    for alpha in alphas:
        hmm = HiddenMarkovModelNER(num_tags=len(tag2id), vocab_size=len(token2id), alpha=alpha)
        hmm.fit(X_train, y_train)
        val_preds = hmm.predict(X_val)
        val_f1 = compute_token_f1_non_o(y_val, val_preds, o_id)
        print(f"   alpha={alpha:<5} -> Validation Entity-Token F1: {val_f1:.4f}", flush=True)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_alpha = alpha
            best_model = hmm

    model_path = os.path.join("models", "hmm_baseline.npz")
    best_model.save(model_path)
    print(f"\nBest alpha: {best_alpha} (Val F1: {best_val_f1:.4f})", flush=True)
    print(f"Saved trained HMM parameters to {model_path} ({os.path.getsize(model_path) / (1024*1024):.2f} MB).", flush=True)


if __name__ == "__main__":
    main()

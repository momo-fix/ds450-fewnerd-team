"""
Evaluation and Error Analysis for DS 450 Milestones 2-3 (HMM Baseline vs. BiLSTM).
Loads the trained HMM parameters, evaluates once on the held-out test set,
computes strict entity-span and token-level metrics, generates a 9x9 confusion
matrix and per-class F1 chart in reports/, and extracts categorized error examples.
"""

import json
import os
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

ENTITY_CATEGORIES = [
    "O",
    "Art",
    "Building",
    "Event",
    "Location",
    "Organization",
    "Other",
    "Person",
    "Product",
]


def load_jsonl(path: str) -> list[dict]:
    """Load processed JSONL dataset split."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def viterbi_decode(x_seq: list[int], log_init: np.ndarray, log_trans: np.ndarray, log_emit: np.ndarray) -> list[int]:
    """Decode highest-probability BIO tag sequence using Viterbi dynamic programming."""
    T = len(x_seq)
    if T == 0:
        return []
    num_tags = log_init.shape[0]
    dp = np.zeros((T, num_tags), dtype=np.float64)
    backpointers = np.zeros((T, num_tags), dtype=np.int32)

    dp[0] = log_init + log_emit[:, x_seq[0]]
    for t in range(1, T):
        scores = dp[t - 1][:, None] + log_trans
        backpointers[t] = np.argmax(scores, axis=0)
        dp[t] = scores[backpointers[t], np.arange(num_tags)] + log_emit[:, x_seq[t]]

    best_path = [0] * T
    best_path[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 1, 0, -1):
        best_path[t - 1] = int(backpointers[t, best_path[t]])
    return best_path


def extract_spans(bio_tags: list[str]) -> set[tuple[str, int, int]]:
    """Extract strict entity spans (category, start_idx, end_idx_exclusive) from BIO tags."""
    spans = set()
    curr_cat = None
    start = None

    for idx, tag in enumerate(bio_tags):
        if tag == "O":
            if curr_cat is not None:
                spans.add((curr_cat, start, idx))
                curr_cat = None
        elif tag.startswith("B-"):
            if curr_cat is not None:
                spans.add((curr_cat, start, idx))
            curr_cat = tag[2:]
            start = idx
        elif tag.startswith("I-"):
            cat = tag[2:]
            if curr_cat == cat:
                continue
            else:
                if curr_cat is not None:
                    spans.add((curr_cat, start, idx))
                curr_cat = cat
                start = idx

    if curr_cat is not None:
        spans.add((curr_cat, start, len(bio_tags)))
    return spans


def compute_span_metrics(true_seqs: list[list[str]], pred_seqs: list[list[str]]) -> dict:
    """Compute strict entity-level Precision, Recall, and F1 overall and per category."""
    tp_per_cat = Counter()
    fp_per_cat = Counter()
    fn_per_cat = Counter()

    for y_true, y_pred in zip(true_seqs, pred_seqs):
        true_spans = extract_spans(y_true)
        pred_spans = extract_spans(y_pred)

        for span in true_spans & pred_spans:
            tp_per_cat[span[0]] += 1
        for span in pred_spans - true_spans:
            fp_per_cat[span[0]] += 1
        for span in true_spans - pred_spans:
            fn_per_cat[span[0]] += 1

    per_class = {}
    f1_scores = []
    for cat in ENTITY_CATEGORIES[1:]:
        tp = tp_per_cat[cat]
        fp = fp_per_cat[cat]
        fn = fn_per_cat[cat]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        support = tp + fn
        per_class[cat] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        f1_scores.append(f1)

    total_tp = sum(tp_per_cat.values())
    total_fp = sum(fp_per_cat.values())
    total_fn = sum(fn_per_cat.values())
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    macro_f1 = float(np.mean(f1_scores))

    return {
        "strict_span_micro": {
            "precision": round(micro_p, 4),
            "recall": round(micro_r, 4),
            "f1": round(micro_f1, 4),
        },
        "strict_span_macro_f1": round(macro_f1, 4),
        "per_class_span": per_class,
    }


def strip_bio(tag: str) -> str:
    """Convert B-Category or I-Category to base Category for 9x9 confusion matrix."""
    return "O" if tag == "O" else tag.split("-", 1)[1]


def plot_confusion_matrix(y_true_flat: list[str], y_pred_flat: list[str], out_path: str,
                          title: str = "HMM Baseline: Normalized 9x9 Entity Confusion Matrix (Test Set)") -> None:
    """Generate and save a row-normalized 9x9 coarse category confusion matrix."""
    cm = confusion_matrix(y_true_flat, y_pred_flat, labels=ENTITY_CATEGORIES)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Proportion")

    ax.set_xticks(np.arange(len(ENTITY_CATEGORIES)))
    ax.set_yticks(np.arange(len(ENTITY_CATEGORIES)))
    ax.set_xticklabels(ENTITY_CATEGORIES, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(ENTITY_CATEGORIES, fontsize=10)
    ax.set_xlabel("Predicted Entity Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Entity Category", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold")

    for i in range(len(ENTITY_CATEGORIES)):
        for j in range(len(ENTITY_CATEGORIES)):
            val = cm_norm[i, j]
            color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_per_class_f1(per_class_span: dict, out_path: str) -> None:
    """Generate and save a horizontal bar chart of strict span F1 across the 8 entity classes."""
    cats = list(per_class_span.keys())
    scores = [per_class_span[c]["f1"] for c in cats]
    sorted_pairs = sorted(zip(cats, scores), key=lambda x: x[1])
    cats_sorted = [p[0] for p in sorted_pairs]
    scores_sorted = [p[1] for p in sorted_pairs]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(cats_sorted, scores_sorted, color="#2b6cb0", edgecolor="#1a365d")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Strict Entity-Span F1 Score", fontsize=11, fontweight="bold")
    ax.set_title("HMM Baseline: Strict Entity-Span F1 by Category (Test Set)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    for bar, score in zip(bars, scores_sorted):
        ax.text(score + 0.015, bar.get_y() + bar.get_height() / 2, f"{score:.3f}", va="center", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def collect_error_examples(test_rows: list[dict], pred_seqs: list[list[str]], out_path: str,
                           title: str = "Milestone 2 Error Analysis: HMM Baseline on Few-NERD Test Set") -> None:
    """Extract 15 concrete categorized error examples for the Milestone 2 error analysis."""
    categories = defaultdict(list)

    for idx, (row, pred_tags) in enumerate(zip(test_rows, pred_seqs)):
        tokens = row["tokens"]
        mapped = row["mapped_tokens"]
        true_tags = row["bio_tags"]
        if true_tags == pred_tags or len(tokens) > 28:
            continue

        true_spans = extract_spans(true_tags)
        pred_spans = extract_spans(pred_tags)

        # 1. Boundary Error (same category, overlapping span, wrong start/end)
        for tc, ts, te in true_spans:
            for pc, ps, pe in pred_spans:
                if tc == pc and (ts, te) != (ps, pe) and max(ts, ps) < min(te, pe):
                    if len(categories["1. Span Boundary Error (Partial Match)"]) < 3:
                        categories["1. Span Boundary Error (Partial Match)"].append(
                            (idx, tokens, true_tags, pred_tags, f"True '{' '.join(tokens[ts:te])}' ({tc}) vs Pred '{' '.join(tokens[ps:pe])}' ({pc})")
                        )

        # 2. Category Confusion (exact same span, wrong entity type)
        for tc, ts, te in true_spans:
            for pc, ps, pe in pred_spans:
                if tc != pc and (ts, te) == (ps, pe):
                    if len(categories["2. Entity Type Confusion (Exact Span, Wrong Class)"]) < 3:
                        categories["2. Entity Type Confusion (Exact Span, Wrong Class)"].append(
                            (idx, tokens, true_tags, pred_tags, f"Span '{' '.join(tokens[ts:te])}' labeled {pc} instead of {tc}")
                        )

        # 3. OOV / Unknown Capitalized Token Error
        for tc, ts, te in true_spans - pred_spans:
            if any(m in {"<UNK_CAP>", "<UNK>", "<UNK_NUM>"} for m in mapped[ts:te]):
                if len(categories["3. Out-of-Vocabulary (OOV) Entity Miss"]) < 3:
                    categories["3. Out-of-Vocabulary (OOV) Entity Miss"].append(
                        (idx, tokens, true_tags, pred_tags, f"Unseen token(s) in '{' '.join(tokens[ts:te])}' ({tc}) caused missed/wrong tag")
                    )

        # 4. False Negative (Missed Entity predicted as O)
        for tc, ts, te in true_spans:
            if all(pred_tags[k] == "O" for k in range(ts, te)):
                if len(categories["4. False Negative (Entity Missed as O)"]) < 3:
                    categories["4. False Negative (Entity Missed as O)"].append(
                        (idx, tokens, true_tags, pred_tags, f"Missed {tc} entity '{' '.join(tokens[ts:te])}'")
                    )

        # 5. False Positive (Non-Entity O predicted as Entity)
        for pc, ps, pe in pred_spans:
            if all(true_tags[k] == "O" for k in range(ps, pe)):
                if len(categories["5. False Positive (Spurious Entity Predicted)"]) < 3:
                    categories["5. False Positive (Spurious Entity Predicted)"].append(
                        (idx, tokens, true_tags, pred_tags, f"Falsely tagged '{' '.join(tokens[ps:pe])}' as {pc}")
                    )

        if all(len(v) >= 3 for v in categories.values()) and len(categories) == 5:
            break

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        for cat_name in sorted(categories.keys()):
            f.write(f"## {cat_name}\n\n")
            for sent_id, toks, t_tags, p_tags, note in categories[cat_name]:
                f.write(f"- **Test Sentence #{sent_id}** — *{note}*\n")
                f.write(f"  - **Tokens:** `{' '.join(toks)}`\n")
                f.write(f"  - **True BIO:** `{' '.join(t_tags)}`\n")
                f.write(f"  - **Pred BIO:** `{' '.join(p_tags)}`\n\n")



def compute_all_metrics(true_bio_seqs: list[list[str]], pred_bio_seqs: list[list[str]]) -> dict:
    """Compute token-level (coarse, non-O) and strict span metrics for one model."""
    span_metrics = compute_span_metrics(true_bio_seqs, pred_bio_seqs)
    y_true_coarse = [strip_bio(t) for seq in true_bio_seqs for t in seq]
    y_pred_coarse = [strip_bio(t) for seq in pred_bio_seqs for t in seq]
    ent_labels = ENTITY_CATEGORIES[1:]
    tok_p, tok_r, tok_f1, _ = precision_recall_fscore_support(
        y_true_coarse, y_pred_coarse, labels=ent_labels, average="micro", zero_division=0
    )
    _, _, tok_macro_f1, _ = precision_recall_fscore_support(
        y_true_coarse, y_pred_coarse, labels=ent_labels, average="macro", zero_division=0
    )
    return {
        "token_level_entity_micro": {
            "precision": round(float(tok_p), 4),
            "recall": round(float(tok_r), 4),
            "f1": round(float(tok_f1), 4),
        },
        "token_level_entity_macro_f1": round(float(tok_macro_f1), 4),
        **span_metrics,
        "_flat": (y_true_coarse, y_pred_coarse),
    }


def run_bilstm(test_rows: list[dict], model_path: str = "models/bilstm_ner.pt") -> list[list[str]] | None:
    """Load the saved BiLSTM checkpoint and predict BIO tags for the test set (None if unavailable)."""
    if not os.path.exists(model_path):
        print(f"   WARNING: {model_path} not found - run `python src/train_neural.py` first. Skipping BiLSTM.", flush=True)
        return None
    import torch
    from train_neural import BiLSTMTagger, map_token, predict

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    hp = ckpt["hyperparams"]
    model = BiLSTMTagger(hp["vocab_size"], hp["num_tags"], hp["embedding_dim"], hp["hidden_dim"],
                         hp["num_layers"], hp["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    id2tag = {int(k): v for k, v in ckpt["id2tag"].items()}
    seqs = [[map_token(t, ckpt["token2id"]) for t in row["mapped_tokens"]] for row in test_rows]
    preds, _ = predict(model, seqs)
    return [[id2tag[i] for i in seq] for seq in preds]


def plot_model_comparison(hmm_pc: dict, bilstm_pc: dict, out_path: str) -> None:
    """Save a grouped bar chart of per-class strict span F1 for HMM vs. BiLSTM."""
    cats = ENTITY_CATEGORIES[1:]
    x = np.arange(len(cats))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w / 2, [hmm_pc[c]["f1"] for c in cats], w, label="HMM Baseline", color="#a0aec0")
    ax.bar(x + w / 2, [bilstm_pc[c]["f1"] for c in cats], w, label="BiLSTM", color="#2b6cb0")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Strict Entity-Span F1", fontweight="bold")
    ax.set_title("HMM vs. BiLSTM: Per-Class Strict Span F1 (Test Set)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def summary_row(m: dict) -> dict:
    """Extract the headline comparison numbers from a metrics dict."""
    return {
        "token_micro_f1": m["token_level_entity_micro"]["f1"],
        "span_micro_f1": m["strict_span_micro"]["f1"],
        "span_macro_f1": m["strict_span_macro_f1"],
    }


def main() -> None:
    """Evaluate HMM and BiLSTM once on the held-out test split and save all report outputs."""
    os.makedirs("reports", exist_ok=True)
    for path in ("data/processed/metadata.json", "data/processed/test.jsonl", "models/hmm_baseline.npz"):
        if not os.path.exists(path):
            raise SystemExit(f"ERROR: {path} not found. Run preprocess.py and train_baseline.py first.")

    with open("data/processed/metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    token2id = meta["token2id"]
    id2tag = {int(k): v for k, v in meta["id2tag"].items()}
    unk_id = token2id["<UNK>"]

    model_data = np.load("models/hmm_baseline.npz")
    log_init, log_trans, log_emit = model_data["log_init"], model_data["log_trans"], model_data["log_emit"]
    alpha = float(model_data["alpha"][0])

    print("1. Loading held-out test set and running HMM Viterbi decoding...", flush=True)
    test_rows = load_jsonl("data/processed/test.jsonl")
    X_test = [[token2id.get(tok, unk_id) for tok in row["mapped_tokens"]] for row in test_rows]
    true_bio_seqs = [row["bio_tags"] for row in test_rows]
    hmm_pred = [[id2tag[t] for t in viterbi_decode(seq, log_init, log_trans, log_emit)] for seq in X_test]

    print("2. Computing HMM metrics and Milestone 2 reports...", flush=True)
    hmm_m = compute_all_metrics(true_bio_seqs, hmm_pred)
    yt, yp = hmm_m.pop("_flat")
    hmm_summary = {"model": "First-Order HMM + Viterbi", "best_alpha": alpha, "test_sentences": len(test_rows), **hmm_m}
    with open("reports/m2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(hmm_summary, f, indent=2)
    plot_confusion_matrix(yt, yp, "reports/m2_confusion_matrix.png")
    plot_per_class_f1(hmm_m["per_class_span"], "reports/m2_per_class_f1.png")
    collect_error_examples(test_rows, hmm_pred, "reports/m2_error_analysis.md")

    print("3. Running BiLSTM inference on the same test set...", flush=True)
    bilstm_pred = run_bilstm(test_rows)
    comparison = {"HMM": summary_row(hmm_m)}
    full = {"hmm": hmm_summary}
    if bilstm_pred is not None:
        bi_m = compute_all_metrics(true_bio_seqs, bilstm_pred)
        byt, byp = bi_m.pop("_flat")
        comparison["BiLSTM"] = summary_row(bi_m)
        full["bilstm"] = {"model": "2-layer BiLSTM", "test_sentences": len(test_rows), **bi_m}
        plot_confusion_matrix(byt, byp, "reports/m3_bilstm_confusion_matrix.png",
                              title="BiLSTM: Normalized 9x9 Entity Confusion Matrix (Test Set)")
        plot_model_comparison(hmm_m["per_class_span"], bi_m["per_class_span"], "reports/m3_model_comparison.png")
        collect_error_examples(test_rows, bilstm_pred, "reports/m3_bilstm_errors.md",
                               title="Milestone 3 Error Analysis: BiLSTM on Few-NERD Test Set")

    with open("reports/m3_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    with open("reports/m3_metrics.json", "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)

    print("\n=== HELD-OUT TEST SET COMPARISON ===", flush=True)
    print(f"{'Model':<8} {'Token micro-F1':>15} {'Span micro-F1':>14} {'Span macro-F1':>14}", flush=True)
    for name, row in comparison.items():
        print(f"{name:<8} {row['token_micro_f1']:>15.4f} {row['span_micro_f1']:>14.4f} {row['span_macro_f1']:>14.4f}", flush=True)
    print("\nPer-Class Strict Span F1:", flush=True)
    for cat in ENTITY_CATEGORIES[1:]:
        line = f"  {cat:<13} HMM={hmm_m['per_class_span'][cat]['f1']:.4f}"
        if "bilstm" in full:
            line += f"  BiLSTM={full['bilstm']['per_class_span'][cat]['f1']:.4f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()

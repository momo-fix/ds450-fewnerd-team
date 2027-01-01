"""
Streamlit demo app for DS 450: Fine-Grained (coarse-category) NER on Few-NERD.

Lets the user type text, choose the HMM baseline, the BiLSTM model or both, and view
color-coded entity spans, a per-token table with confidence scores, and an entity summary.
Run with:  streamlit run app.py
"""

import html
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

META_PATH = "data/processed/metadata.json"
HMM_PATH = "models/hmm_baseline.npz"
BILSTM_PATH = "models/bilstm_ner.pt"
COMPARISON_PATH = "reports/m3_comparison.json"
MAX_TOKENS = 512
ENTITY_COLORS = {
    "Art": "#f6ad55", "Building": "#9f7aea", "Event": "#f56565", "Location": "#48bb78",
    "Organization": "#4299e1", "Other": "#a0aec0", "Person": "#ed64a6", "Product": "#38b2ac",
}


def tokenize_text(text: str) -> list[str]:
    """Split text into words and separate punctuation tokens (matches Few-NERD style)."""
    return re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[^\w\s]", text)


def repair_bio(tags: list[str]) -> list[str]:
    """Convert illegal I-X transitions (after O or a different entity type) into B-X."""
    fixed, prev_label = [], None
    for tag in tags:
        if tag == "O":
            fixed.append("O")
            prev_label = None
        else:
            prefix, label = tag.split("-", 1)
            if prefix == "I" and prev_label != label:
                fixed.append(f"B-{label}")
            else:
                fixed.append(tag)
            prev_label = label
    return fixed


def map_token(token: str, token2id: dict) -> int:
    """Map a raw token to an id with the same orthographic UNK buckets used in preprocessing."""
    if token in token2id:
        return token2id[token]
    if token.isdigit():
        return token2id.get("<UNK_NUM>", token2id["<UNK>"])
    if token[:1].isupper():
        return token2id.get("<UNK_CAP>", token2id["<UNK>"])
    return token2id["<UNK>"]


def logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    """Numerically stable log-sum-exp along an axis."""
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


@st.cache_resource(show_spinner="Loading HMM baseline...")
def load_hmm():
    """Load HMM log-probabilities and vocabulary; return None if files are missing."""
    if not (os.path.exists(HMM_PATH) and os.path.exists(META_PATH)):
        return None
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    data = np.load(HMM_PATH)
    return {"log_init": data["log_init"], "log_trans": data["log_trans"], "log_emit": data["log_emit"],
            "token2id": meta["token2id"], "id2tag": {int(k): v for k, v in meta["id2tag"].items()}}


@st.cache_resource(show_spinner="Loading BiLSTM model...")
def load_bilstm():
    """Load the BiLSTM checkpoint and rebuild the model; return None if unavailable."""
    if not os.path.exists(BILSTM_PATH):
        return None
    import torch
    from train_neural import BiLSTMTagger

    ckpt = torch.load(BILSTM_PATH, map_location="cpu", weights_only=False)
    hp = ckpt["hyperparams"]
    model = BiLSTMTagger(hp["vocab_size"], hp["num_tags"], hp["embedding_dim"], hp["hidden_dim"],
                         hp["num_layers"], hp["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return {"model": model, "token2id": ckpt["token2id"], "id2tag": {int(k): v for k, v in ckpt["id2tag"].items()}}


def predict_hmm(tokens: list[str], hmm: dict) -> tuple[list[str], list[float]]:
    """Viterbi-decode tags; confidence = forward-backward posterior of the predicted tag."""
    x = [map_token(t, hmm["token2id"]) for t in tokens]
    li, lt, le = hmm["log_init"], hmm["log_trans"], hmm["log_emit"]
    T, K = len(x), li.shape[0]
    dp = np.zeros((T, K))
    bp = np.zeros((T, K), dtype=int)
    dp[0] = li + le[:, x[0]]
    for t in range(1, T):
        scores = dp[t - 1][:, None] + lt
        bp[t] = scores.argmax(axis=0)
        dp[t] = scores.max(axis=0) + le[:, x[t]]
    path = [0] * T
    path[-1] = int(dp[-1].argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = int(bp[t, path[t]])
    # Forward-backward marginals (normalized emission x transition probabilities).
    fwd = np.zeros((T, K))
    bwd = np.zeros((T, K))
    fwd[0] = li + le[:, x[0]]
    for t in range(1, T):
        fwd[t] = logsumexp(fwd[t - 1][:, None] + lt, axis=0) + le[:, x[t]]
    for t in range(T - 2, -1, -1):
        bwd[t] = logsumexp(lt + (le[:, x[t + 1]] + bwd[t + 1])[None, :], axis=1)
    post = fwd + bwd
    post = np.exp(post - logsumexp(post, axis=1)[:, None])
    return [hmm["id2tag"][p] for p in path], [float(post[t, p]) for t, p in enumerate(path)]


def predict_bilstm(tokens: list[str], bundle: dict) -> tuple[list[str], list[float]]:
    """Predict tags with the BiLSTM; confidence = softmax probability of the predicted tag."""
    from train_neural import predict

    ids = [map_token(t, bundle["token2id"]) for t in tokens]
    preds, confs = predict(bundle["model"], [ids])
    tags = [bundle["id2tag"][i] for i in preds[0]]
    return repair_bio(tags), confs[0]


def to_spans(tags: list[str]) -> list[tuple[str, int, int]]:
    """Convert BIO tags into (label, start, end_exclusive) spans."""
    spans, cur, start = [], None, 0
    for i, tag in enumerate(tags + ["O"]):
        label = None if tag == "O" else tag[2:]
        if cur is not None and (label != cur or tag.startswith("B-")):
            spans.append((cur, start, i))
            cur = None
        if label is not None and cur is None:
            cur, start = label, i
    return spans


def render_html(tokens: list[str], tags: list[str]) -> str:
    """Build HTML with color-coded entity spans and small label badges."""
    starts = {s: (lab, e) for lab, s, e in to_spans(tags)}
    parts, i = [], 0
    while i < len(tokens):
        if i in starts:
            lab, e = starts[i]
            text = html.escape(" ".join(tokens[i:e]))
            parts.append(
                f'<span style="background:{ENTITY_COLORS.get(lab, "#ccc")};padding:2px 6px;border-radius:6px;'
                f'margin:0 2px;line-height:2.2">{text} <sup style="font-size:0.65em;font-weight:700;'
                f'background:rgba(255,255,255,0.7);padding:0 4px;border-radius:4px">{lab}</sup></span>')
            i = e
        else:
            parts.append(html.escape(tokens[i]))
            i += 1
    return '<div style="font-size:1.05em">' + " ".join(parts) + "</div>"


def show_results(name: str, tokens: list[str], tags: list[str], confs: list[float]) -> None:
    """Display highlighted text, entity summary and the per-token table for one model."""
    st.subheader(name)
    st.markdown(render_html(tokens, tags), unsafe_allow_html=True)
    counts = Counter(lab for lab, _, _ in to_spans(tags))
    if counts:
        st.success(f"Found {sum(counts.values())} entities: " + ", ".join(f"{n} {lab}" for lab, n in counts.most_common()))
    else:
        st.info("No entities found.")
    st.dataframe([{"Token": t, "True": "n/a", "Predicted Tag": g, "Confidence": round(c, 4)}
                  for t, g, c in zip(tokens, tags, confs)], use_container_width=True)


def main() -> None:
    """Render the Streamlit UI."""
    st.set_page_config(page_title="Few-NERD NER", layout="wide")
    st.title("Fine-Grained NER on Few-NERD")

    choice = st.sidebar.radio("Model", ["HMM Baseline", "BiLSTM Neural", "Both (Side-by-Side)"])
    st.sidebar.markdown("### About")
    st.sidebar.markdown("**DS 450 NLP Project** - JUST  \n**Team:** Muntasir Ababneh, Mahmoud Allobani, "
                        "Rashed Hlalat, Firas Mohidat  \n**Dataset:** DFKI-SLT/few-nerd (supervised, 8 coarse types, BIO)")
    st.sidebar.markdown("### Test-set performance")
    if os.path.exists(COMPARISON_PATH):
        try:
            with open(COMPARISON_PATH, "r", encoding="utf-8") as f:
                comp = json.load(f)
            st.sidebar.dataframe([{"Model": k, **v} for k, v in comp.items()], use_container_width=True)
        except (json.JSONDecodeError, OSError):
            st.sidebar.caption("Could not read metrics file.")
    else:
        st.sidebar.caption("Run `python src/evaluate.py` to generate metrics.")
    st.sidebar.markdown("### Legend")
    st.sidebar.markdown(" ".join(f'<span style="background:{c};padding:1px 6px;border-radius:4px">{l}</span>'
                                 for l, c in ENTITY_COLORS.items()), unsafe_allow_html=True)

    text = st.text_area("Input text", placeholder="Enter text here...", height=150)
    if not st.button("Analyze", type="primary"):
        return
    if not text or not text.strip():
        st.warning("Please enter some text to analyze.")
        return
    if not re.search(r"[A-Za-z]", text):
        st.warning("The input contains no alphabetic words (only numbers/special characters). Please enter a sentence.")
        return

    tokens = tokenize_text(text)
    if len(tokens) > MAX_TOKENS:
        st.info(f"Input has {len(tokens)} tokens; only the first {MAX_TOKENS} are analyzed.")
        tokens = tokens[:MAX_TOKENS]

    runs = []
    if choice in ("HMM Baseline", "Both (Side-by-Side)"):
        runs.append(("HMM Baseline", load_hmm, predict_hmm))
    if choice in ("BiLSTM Neural", "Both (Side-by-Side)"):
        runs.append(("BiLSTM Neural", load_bilstm, predict_bilstm))

    cols = st.columns(len(runs))
    for col, (name, loader, predictor) in zip(cols, runs):
        with col:
            try:
                bundle = loader()
                if bundle is None:
                    st.error(f"{name}: Model not found. Please run training first.")
                    continue
                with st.spinner(f"Running {name}..."):
                    tags, confs = predictor(tokens, bundle)
                show_results(name, tokens, tags, confs)
            except Exception as exc:  # keep the app alive on unexpected errors
                st.error(f"{name} failed: {exc}")


if __name__ == "__main__":
    main()

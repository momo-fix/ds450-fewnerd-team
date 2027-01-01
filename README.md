# Named Entity Recognition on Few-NERD

DS 450 – Natural Language Processing (JUST)

## Team Members
- Muntasir Ababneh
- Mahmoud Allobani
- Rashed Hlalat
- Firas Mohidat
## Project Overview

In this project, we worked on Named Entity Recognition (NER)
using the Few-NERD dataset.

We used the 8 coarse entity types and converted the original
labels into BIO format, resulting in 17 tags including O.

We implemented two models:
- Hidden Markov Model (HMM) with Viterbi decoding as our baseline.
- Bidirectional LSTM (BiLSTM) trained from scratch.

Our goal was to compare the performance of a traditional
statistical model with a neural network on the same dataset.
No large language models are used anywhere in the pipeline.
## Dataset

- Source: `DFKI-SLT/few-nerd`, `supervised` config, via Hugging Face datasets
- License: CC BY-SA 4.0 (dataset); this repository's code is for academic use
- Official train / validation / test splits; raw data is downloaded by `src/preprocess.py` (not committed).
## Folder Structure
```
ds450-fewnerd-team/
├── README.md
├── requirements.txt
├── AI_USE.md
├── CONTRIBUTIONS.md
├── app.py                    # Streamlit demo
├── data/
│   ├── README.md
│   ├── raw/                  # raw downloads (git-ignored)
│   └── processed/            # BIO jsonl splits (git-ignored) + metadata.json
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── preprocess.py         # download, dedupe, IO->BIO, vocabulary
│   ├── train_baseline.py     # HMM + Viterbi
│   ├── train_neural.py       # BiLSTM tagger
│   └── evaluate.py           # test-set evaluation of both models
├── models/                   # hmm_baseline.npz, bilstm_ner.pt, neural_results.json
└── reports/                  # metrics, plots, error analyses, reports
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```
Python 3.10+ is recommended. All scripts use `RANDOM_SEED = 42` and must be run from the repository root.

## How to Run
```bash
python src/preprocess.py       # 1. download and preprocess Few-NERD
python src/train_baseline.py   # 2. train HMM baseline  -> models/hmm_baseline.npz
python src/train_neural.py     # 3. train BiLSTM        -> models/bilstm_ner.pt
python src/evaluate.py         # 4. evaluate both models on the test set -> reports/
streamlit run app.py           # 5. launch the demo app
```

### Outputs of `evaluate.py`
- `reports/m3_comparison.json`, `reports/m3_metrics.json` — HMM vs. BiLSTM metrics
- `reports/m3_model_comparison.png` — per-class span F1, both models
- `reports/m3_bilstm_confusion_matrix.png`, `reports/m3_bilstm_errors.md` — BiLSTM error analysis
- `reports/m2_*` — HMM baseline metrics, confusion matrix, error analysis

## BiLSTM Model
Word embeddings (random init, vocabulary capped at the 30K most frequent training tokens plus
orthographic UNK buckets) → 2-layer BiLSTM → dropout → linear layer over 17 BIO tags, trained with
cross-entropy (padding ignored), Adam (lr=1e-3), batch size 64, up to 15 epochs with early stopping
(patience 3) on validation entity-token F1. Grid searched on validation:
(embedding_dim, hidden_dim, dropout) ∈ {(64,128,0.3), (64,128,0.5), (100,128,0.3)}.

## Final Test Scores
> ⚠️ **Placeholder values** — replace with the numbers printed by `python src/evaluate.py`
> (also saved in `reports/m3_comparison.json`).

| Model | Token micro-F1 | Strict span micro-F1 | Strict span macro-F1 |
|-------|---------------:|---------------------:|---------------------:|
| HMM baseline | ~0.50 | ~0.45 | ~0.40 |
| BiLSTM | ~0.70 | ~0.65 | ~0.58 |

## Streamlit App
`streamlit run app.py` opens a page where you can enter text, choose **HMM Baseline**,
**BiLSTM Neural** or **Both (Side-by-Side)**, and see color-coded entity spans, an entity count
summary, and a per-token table with confidence (BiLSTM: softmax probability; HMM: forward-backward
posterior). Empty, non-alphabetic and over-long (>512 tokens) inputs are handled with messages,
and missing model files show "Model not found. Please run training first."
### App Screenshot

The example below shows how both models identify and
classify named entities in the same sentence.
<img width="2012" height="1070" alt="image" src="https://github.com/user-attachments/assets/9864ee4c-8ab8-40aa-8a7f-9cc76285d0ef" />

## Challenges

- Converting the original entity labels into BIO format.
- Handling words that were not seen during training.
- Dealing with class imbalance in the dataset.
- Selecting the best hyperparameters for the BiLSTM.
## Demo Video
[TO BE ADDED]

## Releases
- `m2` — Milestone 2 (baseline + evaluation)
- `m3` — Milestone 3 (neural model, comparison, app, final report)

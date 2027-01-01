# Team Contributions

**Team Members:** Muntasir Ababneh, Mahmoud Allobani, Rashed Hlalat, Firas Mohidat

All four team members collaborated equally across planning, code reviews, debugging, and Milestone 2 progress report writing, with shared ownership across all pipeline stages:

## Shared & Collaborative Responsibilities (Milestone 1 & Milestone 2)
- **Dataset Exploration & Preprocessing (`notebooks/01_eda.ipynb`, `src/preprocess.py`):** Jointly designed and verified the data cleaning pipeline, duplicate removal, IO-to-BIO tag conversion, and out-of-vocabulary bucketing strategy across all splits.
- **Classical Baseline Modeling (`src/train_baseline.py`):** Collaboratively implemented, tested, and tuned the First-Order Hidden Markov Model (HMM) with Viterbi decoding and validation-set Laplace smoothing (`alpha`).
- **Evaluation & Error Analysis (`src/evaluate.py`, `reports/`):** Collectively verified held-out test metrics, generated the 9×9 confusion matrix and per-class F1 visualizations, and analyzed categorized prediction errors.
- **Documentation & Repository Management (`README.md`, `AI_USE.md`, `CONTRIBUTIONS.md`):** Shared responsibility for maintaining repository structure, reproducibility instructions, version control (`m2` release), and drafting/reviewing the Milestone 2 progress report.
## Milestone 3 Responsibilities
- **Muntasir Ababneh:** Neural model implementation (`src/train_neural.py`: BiLSTM tagger, validation-set hyperparameter tuning, early stopping) and the HMM vs. BiLSTM evaluation comparison.
- **Mahmoud Allobani:** Streamlit app (`app.py`: model selector, entity highlighting, confidence scores, input validation) and updates to `src/evaluate.py`.
- **Rashed Hlalat:** Final report writing and results/error analysis of both models.
- **Firas Mohidat:** README updates, `requirements.txt`, repository management, and the `m3` release tag.

All members reviewed each other's code and the final report.

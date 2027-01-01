# AI Use Disclosure

- **Tools Used:** Gemini (conversational AI assistant).
- **Scope of Assistance:** Used in a limited, supportive capacity for conceptual understanding (such as clarifying IO-to-BIO tag conversion, Viterbi decoding in log-space, and strict span vs. token-level F1 metrics) and outlining the high-level modular file structure (`preprocess.py`, `train_baseline.py`, `evaluate.py`).
- **Team Ownership & Verification:** All core implementation logic, training, hyperparameter tuning, test evaluation, error analysis, and report writing were completed, executed, and verified directly by the team members on the `DFKI-SLT/few-nerd` dataset.
## Milestone 3
- **Scope of Assistance:** AI assistants were used for conceptual guidance on the BiLSTM tagger architecture (packed sequences, padding with `ignore_index=-100`, early stopping), on Streamlit app design (caching, HTML entity highlighting, input validation), and for help structuring and proofreading the final report and README.
- **No LLMs in the pipeline:** The NER system itself uses only a classical HMM and a BiLSTM trained from scratch; no large language model is used for training, inference, or evaluation.
- **Team Ownership & Verification:** The team reviewed, ran, and verified all code, training runs, test-set metrics, and report content.

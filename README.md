# Multi-Label Toxicity Classification (NLP Final Project)

End-to-end, reproducible multi-label NLP pipeline for detecting and categorizing toxic online comments across 6 non-mutually exclusive labels on the **Jigsaw Toxic Comment Classification Challenge** dataset (~159,571 Wikipedia talk-page comments).

The project compares a fast, interpretable classical ML baseline (**TF-IDF + One-vs-Rest Logistic Regression**) against a fine-tuned pretrained Transformer (**`distilroberta-base`**), evaluated on the exact same locked test split (`SEED = 42`), alongside error analysis, leakage robustness checks, an identity-term bias audit, and an interactive Streamlit demo (**Comment Insight**).

---

## 1. Problem Statement & Dataset

Given a written English comment, predict independent probabilities for 6 binary toxicity categories:

1. `toxic`
2. `severe_toxic`
3. `obscene`
4. `threat`
5. `insult`
6. `identity_hate`

Because a single comment can carry zero, one, or multiple labels simultaneously (~89.85% clean, ~10.15% toxic; 61% of toxic comments carry ≥ 2 labels; rarest classes: `threat` at 0.30%, `identity_hate` at 0.88%), this is formulated as a **multi-label binary classification** task rather than multi-class classification.

### Locked Stratified Splits (`SEED = 42`)

Splits are generated once via two-stage multi-label stratification (`iterative-stratification`) and locked across every experiment:

| Split | Rows | Share | Purpose |
| :--- | :---: | :---: | :--- |
| **Train** | 111,699 | 70% | Model fitting and EDA |
| **Validation** | 23,936 | 15% | Ablations, model selection, and per-class threshold tuning |
| **Test (locked)** | 23,936 | 15% | Final out-of-sample evaluation (never used for tuning) |

---

## 2. Repository Structure

```text
NLP_toxic_comments_classification/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── download_data.py                # Reproducible dataset download & 70/15/15 stratified split
├── notebooks/
│   ├── 01_eda.ipynb                    # Phase 1: EDA, imbalance, token length, noise, style cues
│   ├── 02_baseline.ipynb               # Phase 2 & 3A: Preprocessing checks, ablations, TF-IDF baseline
│   └── 03_transformer.ipynb            # Phase 3B: DistilRoBERTa GPU fine-tuning, evaluation & comparison
├── src/
│   ├── __init__.py
│   ├── config.py                       # Global constants (SEED=42, LABELS, MAX_LEN=256, paths, hyperparams)
│   ├── preprocessing.py                # Dual text-cleaning pipelines (Baseline vs. Transformer)
│   ├── baseline.py                     # TF-IDF + One-vs-Rest Logistic Regression & serialization
│   ├── transformer.py                  # PyTorch/HuggingFace Dataset, BCEWithLogitsLoss, AMP training loop
│   └── evaluate.py                     # Unified metrics, threshold tuning, plots, error & bias audits
├── app/
│   └── app.py                          # Interactive Streamlit demo ("Comment Insight")
└── reports/
    ├── results_table.csv               # Unified locked Test comparison table across models
    ├── training_history.csv            # Per-epoch Transformer training & validation log
    └── figures/
        ├── eda_label_prevalence.png
        ├── eda_token_length_coverage.png
        ├── baseline_threshold_tuning.png
        ├── baseline_roc_curves.png
        ├── baseline_confusion_matrices.png
        ├── baseline_identity_bias.png
        ├── transformer_roc_curves.png
        ├── transformer_confusion_matrices.png
        └── model_comparison_f1.png
```

> **Storage policy:** Raw/processed CSV files (`data/raw/`, `data/processed/`), trained model weights (`models/`), and local environment files (`.env`) are excluded from Git via `.gitignore`.

---

## 3. Setup & Reproducibility

Run all commands from the repository root (Python 3.10+ recommended; for GPU training, install a PyTorch build matching your CUDA runtime):

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell

# 2. Install pinned dependencies
python -m pip install -r requirements.txt

# 3. Generate the exact locked Train / Validation / Test splits (SEED = 42)
python data/download_data.py --source huggingface
# Alternative sources: --source kaggle | --source local --local-csv data/raw/train.csv
```

---

## 4. Pipeline Overview (Grounded in EDA)

### Exploratory Data Analysis (`notebooks/01_eda.ipynb`)
Key empirical findings that directly shaped our preprocessing and modeling choices:
- **Severe class imbalance & co-occurrence:** `toxic` is 32× more frequent than `threat`; `severe_toxic` is always also `toxic`, whereas 5.4–7.5% of other sub-types show umbrella-label annotation noise.
- **Subword token length (`MAX_LEN = 256`):** Measured with the actual `distilroberta-base` tokenizer (1.43 subwords/word on average), `MAX_LEN = 256` keeps **94.8% of toxic comments** completely untruncated (vs. 87% at 128).
- **Vocabulary long tail & spam:** 53% of normalized words appear only once (justifying `min_df = 2`), while repetitive spam inflates raw counts (justifying `sublinear_tf = True`).
- **Wikipedia artifacts & stylistic cues:** URLs are more frequent in clean comments (3.40% vs. 1.38%) while IPv4 addresses appear more often in toxic comments (8.46% vs. 5.91%); mostly ALL-CAPS comments carry a **×6.28** toxicity lift and repeated `!`/`?` carry a **×3.13** lift.

### Dual Preprocessing (`src/preprocessing.py`)
- **Baseline (`clean_text_baseline`):** Unescapes HTML and strips tags; replaces URLs, IPv4/IPv6 addresses (without matching clock times/ratios), and Wikipedia UTC timestamps with explicit placeholder tokens (`URL`, `IPADDR`, `WIKITIMESTAMP`); normalizes typographic apostrophes (`’`, `‘` → `'`); strips accents (`café` → `cafe`); lowercases and expands English contractions while preserving negation words (`not`, `no`, `never`, `cannot`).
- **Transformer (`clean_text_transformer`):** Minimal cleaning (HTML, URL/IP placeholders, whitespace normalization) to preserve capitalization (`ALL-CAPS`), punctuation (`!!!`), apostrophes, and subword context.

### Modeling Approaches

1. **Model A — Classical ML Baseline (`src/baseline.py`, `notebooks/02_baseline.ipynb`)**
   - `TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, min_df=2, sublinear_tf=True)`
   - `OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42), n_jobs=-1)`
   - Validation ablations confirmed keeping stopwords (`remove_stopwords=False`, +0.59 pts Macro-F1) and pruning hapax (`min_df=2`).
   - Run via CLI: `python -m src.baseline`

2. **Model B — Pretrained Transformer (`src/transformer.py`, `notebooks/03_transformer.ipynb`)**
   - Backbone: **`distilroberta-base`** (`MAX_LEN = 256`, dynamic padding, 6 independent sigmoid outputs).
   - Trained on the full **111,699-row** training split for **2 epochs** on a **Tesla T4 GPU** using weighted `BCEWithLogitsLoss`, AdamW (`lr = 2e-5`, `weight_decay = 0.01`, `warmup_ratio = 0.10`), mixed precision (FP16 AMP), and gradient clipping (`1.0`).
   - Run via CLI: `python -m src.transformer` (pass `--max-train-samples` only if GPU runtime is constrained).

3. **Validation-Only Threshold Optimization (`src/evaluate.py`)**
   - Per-class decision thresholds are tuned strictly on the **Validation set** to maximize per-label F1-score before evaluating once on the locked Test split (zero test-set leakage).

---

## 5. Evaluation Results (Locked Test Set — 23,936 Comments)

All models are evaluated through the same unified module (`src/evaluate.py`) and logged to `reports/results_table.csv`:

| Model | Thresholds | Macro-F1 | Micro-F1 | Macro ROC-AUC | `toxic` F1 | `severe_toxic` F1 | `obscene` F1 | `threat` F1 | `insult` F1 | `identity_hate` F1 | Latency (ms/sample) | Disk Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`TF-IDF + LogReg`) | Default `0.50` | 0.5702 | 0.6807 | 0.9802 | 0.7393 | 0.4444 | 0.7719 | 0.4435 | 0.6705 | 0.3515 | **0.35** *(CPU)* | **4.17 MB** |
| **Baseline** (`TF-IDF + LogReg`) | **Val-Tuned** | 0.6294 | 0.7329 | 0.9802 | 0.7702 | 0.5015 | 0.8078 | 0.5106 | 0.7138 | 0.4726 | **0.35** *(CPU)* | **4.17 MB** |
| **Transformer** (`distilroberta-base`) | Default `0.50` | 0.6485 | 0.7510 | **0.9884** | 0.8186 | 0.4757 | 0.8000 | **0.5455** | 0.7254 | 0.5258 | 1.29 *(T4 GPU, b=32)* | 316.68 MB |
| **Transformer** (`distilroberta-base`) | **Val-Tuned** | **0.6729** | **0.7830** | **0.9884** | **0.8325** | **0.5167** | **0.8346** | 0.5363 | **0.7484** | **0.5688** | 1.29 *(T4 GPU, b=32)* | 316.68 MB |

### Key Takeaways
- **Clear Transformer advantage:** On the full locked Test split, fine-tuned `distilroberta-base` outperforms the tuned TF-IDF baseline on every label: **+4.35 pts Macro-F1** (`0.6729` vs. `0.6294`), **+5.01 pts Micro-F1** (`0.7830` vs. `0.7329`), and **+0.82 pts Macro ROC-AUC** (`0.9884` vs. `0.9802`), with the largest per-class gains on **`identity_hate` (+9.62 pts)** and **`toxic` (+6.23 pts)**.
- **Validation threshold tuning pays off for both models:** +5.92 pts Macro-F1 on Baseline (`0.5702 → 0.6294`) and +2.44 pts Macro-F1 on Transformer (`0.6485 → 0.6729`).
- **Operational trade-off:** Baseline is ~76× smaller on disk (`4.17 MB` vs. `316.68 MB`) and runs sub-millisecond on CPU (`0.35 ms/sample`), making it attractive for lightweight filtering, while the Transformer delivers substantially higher accuracy on nuanced and rare toxicity classes. *(Note: Baseline latency was measured on CPU and Transformer latency on a batched T4 GPU; a matched single-comment CPU benchmark is included in `03_transformer.ipynb` when both checkpoints are loaded locally.)*

### Robustness, Error Analysis & Identity-Term Bias
- **Deduplicated-Test leakage check:** Excluding the 177 Test comments (0.74%) whose normalized text overlaps Train changes Macro-F1 by only `-0.0027` on Baseline (`0.6294 → 0.6267`) and `-0.0004` on Transformer (`0.6729 → 0.6725`), confirming genuine out-of-sample generalization.
- **Error modes:** High-confidence False Positives stem from umbrella-label annotation noise (e.g., `insult`/`obscene` labeled without `toxic`), quoted/non-toxic profanity on Wikipedia talk pages, and benign identity mentions; False Negatives stem from sarcasm and implicit hostility without overt slurs.
- **Identity-term bias audit:** Overall benign `toxic` FPR is ~2.0–2.3% for both models. The Transformer dramatically lowers benign scores on most curated demographic probes (`muslim`, `jewish`, `black`, `lesbian`, `immigrant` all drop to `≤ 0.007`), yet benign comments mentioning **`gay`** still show elevated FPR on both Baseline (`18.52%`) and Transformer (`20.37%`), illustrating a dataset-level skew that requires human-in-the-loop moderation rather than automated blocking alone.

---

## 6. Interactive Web Demo (`app/app.py`)

**Comment Insight** is a Streamlit interface with three views (**Analyze**, **Model performance**, and **Responsible use**), 5 curated test examples (including a neutral identity mention and non-toxic profanity), side-by-side Baseline vs. Transformer probability bars with threshold indicators, and live latency reporting.

Place the trained model artifacts locally (outside Git) in:
- `models/baseline/` (`pipeline.joblib`, `metadata.json`)
- `models/transformer/` (`model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `metadata.json`)

Then launch from the repository root:

```bash
streamlit run app/app.py
```

*(Missing checkpoints are reported explicitly in the UI without training any fallback model on test data.)*

---

## 7. Team Contributions & Git Workflow

| Member | Primary Ownership | Key Deliverables |
| :--- | :--- | :--- |
| **Hélène Capon** (`@DarkShadow-hash`) | Data ingestion, EDA & Dual Preprocessing | `data/download_data.py`, base `src/config.py`, `src/preprocessing.py`, `notebooks/01_eda.ipynb`, EDA figures *(PR #1, PR #2)* |
| **Karel Elong** (`@karel-ai`) | Classical ML Baseline, Unified Evaluation & Bias Audit | `src/baseline.py`, `src/evaluate.py`, `notebooks/02_baseline.ipynb`, baseline figures & Colab workflow *(PR #3, PR #4)* |
| **Malika Fofana** (`@malikafofana`) | Pretrained Transformer & Interactive Demo | `src/transformer.py`, `notebooks/03_transformer.ipynb`, `app/app.py`, `reports/training_history.csv`, comparison figures *(PR #5)* |

---

## 8. Limitations & Responsible Use

- **Single-seed experiment (`SEED = 42`):** Reported test scores come from a single deterministic run.
- **Residual bias & ambiguity:** Both models can misclassify sarcasm, reclaimed language, short context, and benign demographic mentions (especially `gay`).
- **Decision support only:** This system is designed to assist human moderators in prioritizing review, not to replace human judgment. 1

## 9. Reproducibility and Demo Validation

Verify the dataset split IDs across experiments, not only the number of rows.

The Transformer was successfully tested locally on an Apple Silicon Mac with Python 3.13.

The final live comparison requires confirmation that the Baseline checkpoint matches the final evaluation results. A controlled CPU latency comparison remains pending until both checkpoints are validated.

The application displays classification scores and decision thresholds, not calibrated probabilities.

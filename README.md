# VenturePulse: Global Startup Valuation & Market Intelligence

> **CMSE 830 Final Project — Empirical valuation benchmarking and unsupervised startup archetype discovery across 1,445 global unicorns.**

---

## Executive Summary & Research Questions
Unlike public equities where continuous market trading creates transparent price discovery, private tech valuations are opaque and negotiated off-market. Using verified public metadata from the **CB Insights Global Unicorn Club** (**1,445 deduplicated unicorns** totaling **$7.36 Trillion**), VenturePulse evaluates three core questions:

1. **Log-Scale Modeling vs. Raw OLS:** *Why does modeling raw startup valuations fail under extreme Pareto skew, and how much log-scale variance can public cap-table, sector, geographic hub, and tenure metadata explain?*
2. **Honest Uncertainty Quantification:** *What is the true out-of-fold residual spread (`std_log_error`) when private revenue and growth financials are unobserved?*
3. **Unsupervised Startup Archetypes:** *Can TF-IDF + PCA + K-Means clustering over sector and investor networks uncover distinct startup archetypes, and do cluster features improve out-of-fold valuation prediction?*

---

## Dataset Provenance & Data Hygiene
- **Primary Source:** `data/raw/cbinsights_unicorns.csv` (`1,447` raw rows, `7` columns: `Company`, `Valuation ($B)`, `Date Joined`, `Country`, `City`, `Industry`, `Select Investors`; no company description column is present in this export).
- **Deduplication & Date Parsing:** Removed `2` exact duplicate rows (`1,447 -> 1,445` unique unicorns across `55` disclosed countries) and parsed mixed `M/D/YY` and `M/D/YYYY` join dates without median-year imputation.
- **Explicit Missingness (`"Undisclosed"`):** Removed silent country/city/investor imputations. Missing values are labeled `"Undisclosed"` (`Country: 2 [0.14%]`, `City: 23 [1.59%]`, `Select Investors: 50 [3.46%]`, with `investors_count = 0` when undisclosed).
- **Unbiased Feature Policy:** Removed hardcoded AI company lists and name-substring heuristics (`is_ai_frontier`). Strict `Industry == "Artificial Intelligence"` yields `0 / 1,445` because CB Insights groups AI firms (e.g., Anthropic, OpenAI) under `Enterprise Tech`.
- **Geographic Concentration:** **376 SF Bay Area unicorns** (**26.02%** of global unicorns; **48.37%** of total ecosystem value), anchored by **229** in San Francisco and **36** in Palo Alto. Median global valuation: **$1.70B**.

---

## Modeling Results & Analytical Extension

### 1. 5-Fold Out-of-Fold Cross-Validation Benchmark (`target = log(1 + Valuation_$M)`)
| Model | Target Scale | 5-Fold CV R² (Log) | Log RMSE | OOF `std_log_error` | Dollar RMSE ($M) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **OLS (Raw Valuation)** | Raw `$M` | N/A *(Dollar R² = -0.0338)* | N/A | N/A *(342 negative preds)* | $37,325.61M |
| **Baseline OLS (Log Target)** | `log(1 + $M)` | 0.0238 | 0.8263 | 0.8266 | $36,723.00M |
| **Ridge Regression (Tuned, α = 100.0)** | `log(1 + $M)` | 0.0297 | 0.8237 | 0.8240 | $36,782.23M |
| **Random Forest Regressor** | `log(1 + $M)` | 0.0802 | 0.8020 | 0.8023 | $36,732.56M |
| **HistGradientBoosting Regressor (Selected)** | `log(1 + $M)` | **0.0843** | **0.8002** | **0.8005** | $36,735.96M |

- **Key Takeaway:** Public metadata explains **8.43%** of log-valuation variance (`HistGradientBoostingRegressor`), yielding a true out-of-fold residual standard deviation of **`std_log_error = 0.8005`**. Prediction intervals in the Streamlit app use this calibrated out-of-fold SD rather than an understated hardcoded constant.
- **Top Ridge Elasticities (α = 100.0):** Sequoia Capital (`+15.96%`), Tier-1 Investor (`+14.18%`), SF Bay Area (`+13.71%`), Google/GV (`+7.66%`), a16z (`+7.52%`), Tenure (`+6.53%`), Enterprise Tech (`+6.42%`).

### 2. TF-IDF + PCA + K-Means Startup Archetypes
- **Pipeline:** `TfidfVectorizer(min_df=2, max_features=300)` on combined `clean_industry` + `select_investors` tokens → `PCA(n_components=2)` (`10.90%` variance explained) → `KMeans` (`K = 3..8`).
- **Optimal Clustering:** **`K = 5`** selected by peak Silhouette Score (**`0.7341`**).
- **Leakage-Free CV Impact:** Fitting TF-IDF → PCA → K-Means inside each CV fold slightly improved `Ridge Regression` (`0.0297 -> 0.0316`, `+0.0019`), while slightly reducing `Random Forest` (`0.0802 -> 0.0732`, `-0.0071`) and `HistGradientBoosting` (`0.0843 -> 0.0597`, `-0.0246`).

---

## Repository Structure
```text
venturepulse-app/
├── app/
│   ├── app.py                              # 3-tab Streamlit dashboard (Map, Simulator, Diagnostics & Archetypes)
│   └── utils/
│       └── model_loader.py                 # Self-healing data/model loader & calibrated interval inference
├── data/
│   ├── download_and_clean.py               # Deduplication, mixed-date parsing, explicit 'Undisclosed' labeling
│   ├── raw/
│   │   └── cbinsights_unicorns.csv         # Raw CB Insights dataset (1,447 rows)
│   └── processed/
│       ├── cleaned_unicorns.csv            # Cleaned dataset (1,445 rows)
│       ├── unicorns_with_predictions.csv   # Dataset + OOF predictions, residuals & PCA/cluster columns
│       └── unicorn_clusters.csv            # 2D PCA coordinates and K=5 cluster archetype labels
├── figures/
│   ├── 01_eda_valuation_distribution.png
│   ├── 02_eda_valuation_by_ai_and_industry.png
│   ├── 03_eda_valuation_by_investors_and_tenure.png
│   ├── 04_ols_vs_log_ols.png
│   ├── 05_model_cv_comparison_and_residuals.png
│   └── 06_pca_kmeans_clusters.png
├── models/
│   ├── train_model.py                      # 5-fold OOF CV benchmark, Ridge elasticity & TF-IDF/PCA/K-Means
│   ├── valuation_pipeline.pkl              # Trained HistGradientBoosting pipeline & metadata bundle
│   └── model_metrics.json                  # Exact reproducible CV, OLS, and clustering metrics
├── notebooks/
│   ├── 01_eda_and_modeling.ipynb           # Executed final project analysis notebook (all outputs & plots saved)
│   └── generate_nb.py                      # Script to regenerate the analysis notebook
├── requirements.txt
└── README.md
```

---

## Local Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Pratt2321/venturepulse-app.git
cd venturepulse-app
pip install -r requirements.txt
```

### 2. Re-run Data Cleaning & Modeling Pipeline
```bash
python3 data/download_and_clean.py
python3 models/train_model.py
```

### 3. Re-execute the Analysis Notebook (Optional)
```bash
python3 -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_modeling.ipynb
```

### 4. Launch the Streamlit App
```bash
streamlit run app/app.py
```

---

## Generative AI Disclosure
- **Tools Used:** Claude Haiku 4.5 and Gemini Hydrogen 4 Medium.
- **Where AI Was Used:** Data-cleaning script refactoring, 5-fold CV modeling pipeline updates, Streamlit UI layout/debugging, and notebook execution automation. Generative AI was **not** used to draft, rewrite, or paraphrase the written final report or the recorded demo narration.
- **Representative Prompts / Purposes:**
  1. Refactoring `data/download_and_clean.py` to remove silent `.fillna("United States")` imputation and replace it with explicit `"Undisclosed"` labels.
  2. Updating `models/train_model.py` and `app/utils/model_loader.py` to replace the hardcoded `0.42` error with the true 5-fold out-of-fold residual standard deviation (`0.8005`) and compare OLS, Ridge, Random Forest, and HistGradientBoosting.
  3. Implementing the TF-IDF + 2D PCA + K-Means (`K=5`) clustering pipeline and syncing the results into `app/app.py`.
  4. Designing initial slide layout/structuring (all final charts, numbers, and edits were manually synced from the executed notebook).
- **Verification & Testing:** Verified all metrics (`1,445` unicorns, `376` Bay Area count, `CV R² = 0.0843`, `std_log_error = 0.8005`, `Silhouette = 0.7341`) directly against the executed `notebooks/01_eda_and_modeling.ipynb` and ran `streamlit.testing.v1.AppTest` to confirm zero runtime errors.
- **What I Changed, Corrected, or Rejected:** Dropped the midterm's leaky `is_ai_frontier` feature after auditing misclassified firms (Bitmain, Aiven, ActiveCampaign), rejected overconfident fixed intervals in favor of empirical OOF intervals, and rejected adding a noisy non-unicorn dataset to keep the valuation target clean.
- **My Own Contribution:** Defined the analytical question and audience, audited all data hygiene and modeling tradeoffs, designed the final slides, wrote the entire 2,000-word final report independently, and recorded the 9-minute walkthrough in my own words.

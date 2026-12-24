# Regional Economic Sentiment Index — Huila, Colombia

A **regional economic sentiment index** built from **715 unique economic news items** across six continuous months (**July–December 2026**) from two Huila outlets (*Diario La Nación* and *Diario del Huila*).

In **v4**, the project moves from an exploratory proof of concept to a statistically validated study: exact Multinomial uncertainty bounds, 10,000-resample Bootstrap confidence intervals, permutation hypothesis tests, and a **zero-leakage benchmark of three NLP paradigms against a blind 96-item manual gold standard**.

**Stack:** Python · pandas · numpy · scipy · scikit-learn · Google Gemini (`gemini-3.5-flash-lite`) · matplotlib

---

## 1. Monthly Sentiment Index with 95% Confidence Bands

![Regional Economic Sentiment Index - Huila Jul-Dec 2026](sentiment_index_v4.png)

Each news item $i$ in month $t$ is mapped to $Y_i \in \{-1, 0, +1\} \sim \text{Multinomial}(p_+, p_0, p_-)$. The monthly estimator and its exact variance are:

$$\hat{I}_t = \bar{Y}_t = \hat{p}_+ - \hat{p}_- \quad (\times 100), \qquad \text{Var}(\hat{I}_t) = \frac{p_+ + p_- - (p_+ - p_-)^2}{n_t}$$

| Month | $n_t$ | $\hat{I}_t$ (Gemini) | $\widehat{\text{SE}}$ | 95% Bootstrap CI ($B=10{,}000$) | $p$-value ($H_0: I_t=0$) | BanRep BE 1340 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Jul 2026** | 95 | −12.6 | 8.84 | `[−29.5, +5.3]` | `0.1529` | −4.7 |
| **Aug 2026** | 92 | −3.3 | 8.76 | `[−19.6, +14.1]` | `0.7096` | −14.7 |
| **Sep 2026** | 113 | **−18.6\*** | 8.26 | `[−34.5, −2.7]` | `0.0244` | −28.8 |
| **Oct 2026** | 118 | −14.4 | 7.79 | `[−29.7, +0.9]` | `0.0645` | −33.6 |
| **Nov 2026** | 129 | **−27.9\*\*** | 6.84 | `[−41.1, −14.0]` | `<0.0001` | −35.9 |
| **Dec 2026** | 168 | **−25.0\*\*** | 6.34 | `[−36.9, −12.5]` | `0.0001` | −31.2 |

- **Regime shift test (Aug peak vs. Nov trough):** a **−24.7 pp** deterioration ($Z = -2.218$, $p_{\text{Wald}} = 0.0266$, two-sided permutation test $p_{\text{perm}} = 0.0304$) — statistically significant at 5%, not sampling noise.
- **Macro convergence:** the dictionary benchmark from Banco de la República (*Borradores de Economía No. 1340*, 2026; Moreno & González, 2020 word lists) tracks the same downward trajectory (−4.7 → −35.9), despite higher noise at the individual-article level.

---

## 2. Three-Paradigm Benchmark on Blind Manual Gold Standard ($n = 96$)

Previous versions evaluated classic NLP models against LLM labels (distillation, not independent ground truth). In **v4**, I drew a stratified sample of **96 articles** (16 per month, proportional by outlet, fixed seed) and labeled them blind (`neutral`: 48 [50.0%], `negativo`: 37 [38.5%], `positivo`: 11 [11.5%]) — saved in `gold_standard.csv` for full reproducibility.

Supervised baselines were trained strictly on the **619 disjoint articles** (zero data leakage) and evaluated head-to-head against the dictionary and zero-shot LLM:

![Three-Paradigm Benchmark vs Manual Gold Standard](model_benchmark_v4.png)

| Model (evaluated on $n=96$ manual gold standard) | Accuracy | Macro-F1 | Neutral F1 | Cohen's $\kappa$ | Quadratic $\kappa_w$ | McNemar vs. LLM ($p_{\text{exact}}$) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **1. BanRep BE 1340 Dictionary ($\tau=0$)** | 40.6% | 0.368 | 0.242 | 0.094 | 0.275 | $\chi^2_{\text{cc}}=12.41$ · **`p = 0.0003***`** |
| **2a. TF-IDF + Multinomial Naive Bayes** (Train 619) | 44.8% | 0.352 | 0.218 | 0.156 | 0.226 | $\chi^2_{\text{cc}}=11.17$ · **`p = 0.0005***`** |
| **2b. TF-IDF + Balanced L2 LogReg** (Train 619) | 49.0% | 0.432 | 0.349 | 0.248 | 0.374 | $\chi^2_{\text{cc}}=7.84$ · **`p = 0.0041**`** |
| **3. Gemini 3.5 Flash-Lite** (Zero-Shot, $T=0$) | **64.6%** | **0.642** | **0.560** | **0.446** | **0.635** | *Reference* |

### Key Findings

1. **Statistically significant LLM advantage ($p < 0.01$):** paired McNemar tests confirm Gemini outperforms the BE 1340 dictionary ($p=0.0003$), Naive Bayes ($p=0.0005$), and Balanced L2 Logistic Regression ($p=0.0041$).
2. **Near-zero polarity inversions (1.0%):** on the confusion matrix below, Gemini commits **0** `Positive → Negative` errors and only **1** `Negative → Positive` error across 96 articles (vs. 7 for the dictionary and 10 for Naive Bayes). On the 48 directional articles (`human != neutral`), Gemini reaches **85.4% accuracy** (`41/48`) and **$\kappa_w = 0.635$**.
3. **Automated over-polarization vs. manual neutrality:** half of the regional economic press is purely descriptive/informative (`neutral` = 50%). Almost all LLM disagreements (`27/34`) occur when Gemini assigns polarity to an informative note that manual labeling classifies as neutral.
4. **Fixing the v1–v3 `neutral` collapse in classic NLP:** scaling the corpus from 93 to 715 items and switching to Balanced L2 Logistic Regression raised 5-fold CV `neutral` F1 from **0.00** (v1–v3) to **0.486** (overall Accuracy **61.4%**, Macro-F1 **0.594**, $\kappa=0.403$).

![Confusion Matrices on Manual Gold Standard](confusion_matrices_v4.png)

![Class Distribution Comparison](class_distribution_v4.png)

---

## 3. Project Evolution (v1 → v4)

| Version | Sample | Period | Key Upgrade |
|---|:---:|---|---|
| **v1** | 43 items | Jul 2026 | Initial LLM prototype (−2.3) + TF-IDF/NB baseline (44% acc, `neutral` F1 = 0.00) |
| **v2** | 93 items | Aug–Sep 2026 | Expanded sample (−3.2 blended); TF-IDF/NB 56% acc (`neutral` F1 = 0.00) |
| **v3** | 93 items | Aug / Sep 2026 | Separated monthly index (−6.6 Aug, +11.8 Sep) from full-history NLP training |
| **v4** | **715 items** | **Jul–Dec 2026** | Uniform `gemini-3.5-flash-lite`, Multinomial + Bootstrap 95% CIs, **96-item blind manual gold standard**, exact BanRep BE 1340 dictionary, Balanced L2 LogReg, Cohen's $\kappa$, and McNemar tests |

---

## 4. Limitations (Stated Explicitly)

- **Single annotator:** the 96-item gold standard was labeled by one annotator; production research would add a second independent annotator to measure inter-annotator $\kappa$.
- **Regional scope & time span:** two Huila outlets over 6 months ($N=715$) capture short-term shifts but are not yet long enough for formal nowcasting regressions against quarterly/annual regional GDP.
- **Neutral calibration:** the over-polarization finding points directly to the next step — few-shot or temperature-calibrated prompting to align LLM neutrality thresholds with domain criteria.

---

## 5. Run It

```bash
pip install -r requirements.txt
python benchmark_v4.py
```

- `benchmark_v4.py` reproduces all v4 statistical metrics and regenerates the four 300-DPI figures offline (no API key needed; uses `data_labeled.csv`, `gold_standard.csv`, and `diccionario_be1340.json`).
- `sentiment_index.ipynb` runs monthly index calculations and calls `gemini-3.5-flash-lite` (API key requested at runtime, never stored in the repo).
- The scraping pipeline that builds `data.xlsx` from regional outlets is kept private.

---

Gabriel Andrés Salazar Espinosa · [maximumtech17.github.io](https://maximumtech17.github.io)

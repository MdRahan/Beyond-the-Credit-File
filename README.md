# Beyond the Credit File: The Economic Cost of Miscalibration, Thin-File Exclusion, and Proxy Bias in Alternative Credit Scoring

**Author:** Md Rakibul Islam Rahan (Kabi Nazrul Government College, Dhaka, Bangladesh)  
**Working Paper:** [`Rahan_Beyond_the_Credit_File_2026.pdf`](Rahan_Beyond_the_Credit_File_2026.pdf) *(25 pages, December 2026)*  
**Prior Prototype Archive:** [Credit-Invisibility-Analysis (Paper II & v4 Addendum)](https://github.com/MdRahan/Credit-Invisibility-Analysis)

---

## Overview
Machine learning models trained on alternative data are widely proposed to close *credit invisibility* across developing economies, yet standard evaluations emphasize ranking metrics (ROC-AUC) while ignoring how **probability miscalibration**, **statutory interest-rate caps**, and **correlated demographic proxies** distort real borrower access.

This repository provides the full reproducible econometric and machine-learning pipeline behind *Beyond the Credit File*, bridging:
1. **Part 1 — Bangladesh Micro-Econometrics:** Survey-weighted decomposition and Huber–White robust logistic Average Marginal Effects (AMEs) on nationally representative **World Bank Global Findex 2025 Bangladesh Microdata** ($N = 1{,}000$; `BGD_2024_FINDEX_v02_M`).
2. **Part 2 — Two-Country Break-Even APR Pricing, Thin-File Ablation & Fairness Audit:** Strictly leak-free $60/20/20$ pipelines across **Home Credit Default Risk** ($N = 307{,}511$) and **Taiwan Credit** ($N = 30{,}000$), anchored to Bangladesh's late-2026 lending floor ($r_0 = 11.5\%$, unsecured $\text{LGD} = 70\%$) and statutory Microcredit Regulatory Authority cap ($\bar{r} = 24\%$, implying $p_{\max} = 13.30\%$).

---

## Key Empirical Findings

### 1. Bangladesh Global Findex 2025 Microdata ($N = 1{,}000$, Survey-Weighted)
- **Massive KYC-Ready Invisible Pool:** `82.39%` own a mobile phone, `89.29%` hold a foundational ID, and `70.26%` borrowed in the past 12 months—yet only `12.20%` borrowed formally, leaving **`48.37%`** as mobile-connected credit-invisible borrowers (**`37.86%`** fully KYC-ready with an own-name SIM and national ID).
- **Urban Credit-Invisibility Paradox:** Rural adults hold formal loans at more than double the urban rate (`15.81%` vs. `7.58%`). Controlling for demographics, income, ID, and connectivity, urban borrowers face a **`-12.29` percentage-point** formal-credit penalty ($p = 0.0001$).
- **MFS-to-Credit Disconnect & Digital Security Exposure:** Mobile money ownership yields a statistically zero marginal effect (**`-0.16 pp`**, $p = 0.9684$) on formal borrowing among borrowers. Meanwhile, **`35.17%`** of MFS users were solicited for their PIN/password, **`23.14%`** sent money to a wrong number, only **`47.86%`** lock their handset with a PIN, and **`57.83%`** purchased food on credit.

![Bangladesh Visibility Gap](fig_bgd1_visibility_gap.png)
![Bangladesh AMEs and Digital Security Risks](fig_bgd2_ame_and_risks.png)

---

### 2. Calibration-Driven APR Rationing Shock (Cost-Sensitive XGBoost, No Gender)

| Dataset | Calibration | ROC-AUC | PR-AUC | Brier | ECE | Mean Good APR (%) | Good Rationed >24% (%) | Thin-File Good Rationed (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Home Credit** ($n_{\text{test}}=61{,}503$) | Raw | 0.7565 | 0.2457 | 0.1902 | 0.3225 | 77.10 | 92.27 | 98.73 |
| **Home Credit** | **Platt** | **0.7565** | **0.2457** | **0.0678** | 0.0024 | **18.53** | 14.55 | 18.96 |
| **Home Credit** | **Isotonic** | 0.7562 | 0.2351 | **0.0678** | **0.0022** | 18.55 | **13.31** | **17.18** |
| **Taiwan Credit** ($n_{\text{test}}=6{,}000$) | Raw | 0.7730 | 0.5489 | 0.1743 | 0.1774 | 65.62 | 86.03 | — |
| **Taiwan Credit** | **Platt** | **0.7730** | **0.5489** | **0.1366** | **0.0109** | **34.28** | 52.24 | — |
| **Taiwan Credit** | **Isotonic** | 0.7710 | 0.5286 | 0.1375 | 0.0123 | 34.73 | **50.61** | — |

- **Post-hoc calibration eliminates artificial rationing at zero ROC-AUC cost:** Platt scaling cuts Home Credit Brier error by **`64.4%`** and ECE by **`99.3%`**, slashing mean good-borrower APR by **`58.57 pp`** (`77.10% → 18.53%`) and cutting wrongful rationing from **`92.27% → 14.55%`** (`98.73% → 18.96%` for thin-file good borrowers).
- **Binding statutory ceilings in higher-risk portfolios:** On Taiwan Credit (`22.12%` base default rate > $p_{\max} = 13.30\%$), Platt scaling cuts mean good APR by **`31.34 pp`** (`65.62% → 34.28%`), while proving that even calibrated models leave `~51%` priced above a rigid `24%` ceiling.

![Calibration and APR Miscalibration Cost](fig_p2_1_apr_miscalibration_cost.png)

---

### 3. Thin-File Ablation, Proxy Discrimination & SHAP Stability
- **Non-Bureau Proxies Beat Bureau Scores for Thin-File Applicants:** Among thin-file applicants missing $\ge 2$ external bureau scores ($n_{\text{test}} = 7{,}494$), non-bureau proxies alone (`0.7091` ROC-AUC) outperform conventional bureau variables (`0.6677`) by **`+0.0414`**, cutting good-borrower rationing by **`6.09 pp`** (`21.43% → 15.34%`). Combining both adds **`+0.0627`** ROC-AUC ($p < 0.0001$, paired bootstrap)—**`2.80×`** the thick-file gain (`+0.0224`).
- **"Fairness Through Unawareness" Fails & Age Bias Surges:** Dropping gender retains **`64.4%`** (Home Credit) and **`83.3%`** (Taiwan) of approval gaps and **`67.4%`–`68.8%`** of good-borrower APR gaps through correlated proxies. Under bureau-free scoring (`NonBureau_NoGender`), wrongful rejection of creditworthy young borrowers (`<30`) jumps to **`37.32%`** vs. **`0.78%`** for `60+` (`36.55 pp` gap).
- **Robust Global Explanations:** TreeSHAP rankings achieve Spearman **$\rho = 0.9649$** across 5 independent `80%` XGBoost sub-draws and **$\rho = 0.9868$** across XGBoost vs. LightGBM (**`1.0000`** Top-10 Jaccard overlap in both).

![Thin-File Ablation and Global SHAP Predictors](fig_p2_2_ablation_and_shap.png)

---

## Repository Contents
- `Rahan_Beyond_the_Credit_File_2026.pdf`: Full 25-page working paper (LaTeX source in `main.tex`).
- `part1_bangladesh_findex.py`: Survey-weighted decomposition, Huber–White sandwich Logit AMEs, and barrier/safety analysis.
- `part2_pricing_fairness_benchmark.py`: Leak-free 60/20/20 benchmark across Home Credit and Taiwan Credit (thin-file ablation, Platt/Isotonic calibration, break-even APR rationing, fairness audits, and SHAP stability).
- `bgd_table1_visibility_gap.csv`, `bgd_table2_econometrics_ame.csv`, `bgd_table3_barriers_safety.csv`: Exact Part 1 econometric outputs.
- `p2_hc_ablation_thin_thick.csv`, `p2_calibration_apr_pricing.csv`, `p2_fairness_apr_gaps.csv`, `p2_fairness_detailed.csv`, `p2_hc_shap_stability.csv`, `p2_hc_shap_top12.csv`: Exact Part 2 benchmark outputs.
- `fig_bgd1_visibility_gap.png`, `fig_bgd2_ame_and_risks.png`, `fig_p2_1_apr_miscalibration_cost.png`, `fig_p2_2_ablation_and_shap.png`: Publication figures.
- `requirements.txt`: Python package dependencies.

---

## Reproducing All Experiments

Raw third-party datasets are excluded in compliance with World Bank, Kaggle, and UCI redistribution terms. Download each dataset from its official source into the repository root before running:

1. **World Bank Global Findex 2025 Bangladesh Microdata** (`BGD_2024_FINDEX_v02_M`, DOI: `10.48529/n6gt-g858`): [https://microdata.worldbank.org/catalog/7869](https://microdata.worldbank.org/catalog/7869) → place `Findex_Microdata_2025_updateBangladesh.csv` in root.
2. **Home Credit Default Risk** (`application_train.csv`, 307,511 rows): [https://www.kaggle.com/competitions/home-credit-default-risk](https://www.kaggle.com/competitions/home-credit-default-risk)
3. **Taiwan Default of Credit Card Clients** (`UCI_Credit_Card.csv`, 30,000 rows, DOI: `10.24432/C55S3H`): [https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) (official archive: [https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients))

```bash
pip install -r requirements.txt
python part1_bangladesh_findex.py
python part2_pricing_fairness_benchmark.py
```

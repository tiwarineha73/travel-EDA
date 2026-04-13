# Travel & Tourism Product Conversion — EDA

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.1.0-blue)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12-orange)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## Project Overview

End-to-end EDA on a travel company's customer dataset (4,888 records, 20 features)
to identify what demographic, financial, and engagement factors drive product purchase.
The target variable is `ProdTaken` — whether the customer bought the travel package.

---

## Problem Statement

A travel company wants to improve its conversion rate (currently 29.2%).
Sales teams are pitching products to thousands of customers without a clear
understanding of which customer segments are most likely to convert.
This analysis identifies key purchase drivers to help the sales team
prioritize the right customers and refine their pitch strategy.

---

## Dataset

| Field | Detail |
|-------|--------|
| Source | Internal company dataset / Kaggle |
| File | `Travel.csv` |
| Rows | 4,888 customers |
| Columns | 20 (Demographics, Engagement, Financial, Product) |
| Target | `ProdTaken` (0 = Not Purchased, 1 = Purchased) |
| Missing Values | 8 columns with missing values (handled in cleaning) |

---

## Data Quality Issues Found & Fixed

- `Gender` column had a typo: `"Fe Male"` → corrected to `"Female"`
- 8 numerical columns had missing values → filled with **median** (robust to skew)
- `TypeofContact` missing values → filled with **mode**
- No duplicate rows found

---

## Tools & Technologies

| Tool | Purpose |
|------|---------|
| Python (Pandas, NumPy) | Data loading, cleaning, imputation |
| Matplotlib, Seaborn | 9 production-quality visualizations |
| Scikit-learn | Feature encoding (LabelEncoder, OHE) |
| Jupyter Notebook | Analysis and documentation |

---

## Project Structure

```
project3-travel-eda/
│
├── data/
│   └── Travel.csv
│
├── notebooks/
│   └── Travel_EDA.ipynb
│
├── src/
│   └── eda.py
│
├── outputs/
│   ├── 01_target_distribution.png
│   ├── 02_demographics.png
│   ├── 03_conversion_by_demographics.png
│   ├── 04_income_pitch_vs_conversion.png
│   └── 05_correlation_heatmap.png
│
├── README.md
└── requirements.txt
```

---

## Key Insights

- **Conversion rate: 29.2%** — imbalanced dataset; needs SMOTE if used for ML
- **Free Lancers & Salaried professionals** convert at the highest rates
- **Single customers** outperform Married/Divorced in purchase likelihood
- **Higher income → higher conversion** — income is a strong purchase predictor
- **Shorter pitch duration → better conversion** — concise pitches outperform long ones
- **City Tier 1 (metros)** show higher conversion than Tier 2/3
- **Basic and Standard packages** have better conversion than premium products

---

## How to Run

```bash
git clone https://github.com/yourusername/project3-travel-eda
cd project3-travel-eda
pip install -r requirements.txt
python src/eda.py
# OR
jupyter notebook notebooks/Travel_EDA.ipynb
```

---

## Resume Bullet Points

- Analyzed 4,888 customer records from a travel company using Python (Pandas, Seaborn) to identify key conversion drivers across 20 demographic, engagement, and financial features
- Detected and corrected a data quality issue (gender field typo) and handled 8-column missing value patterns using median/mode imputation strategy
- Built 9 visualizations revealing that higher income, shorter pitch duration, and single marital status are the strongest predictors of product purchase (29.2% baseline conversion)
- Delivered actionable segmentation insights enabling sales teams to prioritize high-conversion customer profiles

---

## Author

**Neha Tiwari** | Data Analyst  
[LinkedIn](https://linkedin.com/in/neha-tiwari) | [GitHub](https://github.com/tiwarineha73)

# World Happiness Report 2019 — Data Analysis

What makes some countries happier than others? This project analyses
the 2019 World Happiness Report (156 countries) to find which factors
go with higher happiness — and fits a regression that predicts the
happiness score, checked honestly with cross-validation.

This is a rebuilt version of a project first posted in June 2025.
The original was a Kaggle notebook that could not run anywhere else;
what changed is listed below.

## Findings

- **Happiest:** Finland (7.77), Denmark (7.60), Norway (7.55).
  **Least happy:** South Sudan (2.85), Central African Republic (3.08),
  Afghanistan (3.20). Mean score 5.41, median 5.38.
- **Strongest correlates with happiness:** GDP per capita (r = 0.79),
  healthy life expectancy (r = 0.78), social support (r = 0.78),
  freedom to make life choices (r = 0.57). **Generosity is
  essentially unrelated (r = 0.08).**
- **Regression (Score ~ six factors): R-squared 0.78** (adjusted 0.77).
  GDP, social support, life expectancy and freedom are significant
  (p < 0.05); generosity and corruption are not.
- **Honest check:** 5-fold cross-validation gives MAE **0.43 points**
  and R-squared **0.75** — close to the in-sample fit, so the model
  is not just memorising the data. GDP alone explains 63% of the
  variation; the other five factors add about 15 points on top.

## What was wrong with the original, and what changed

| Problem in the original | Fix in this version |
|---|---|
| Loaded data from `/kaggle/input/...` — nobody downloading it from GitHub could run it | The dataset ships in the repo (`data/2019.csv`); no Kaggle paths anywhere |
| Saved its summary and plot to `/kaggle/working/...` | Outputs go to `outputs/` as an Excel workbook, a summary, and 6 charts — created when you run the code |
| Computed the bottom 10 but never plotted it | Both top 10 and bottom 10 are shown, with charts |
| Never reported a single correlation number, only a heatmap | Every correlation is reported as a number, strongest first |
| README claimed higher corruption perceptions go with lower happiness | Corrected: in this file as coded, corruption correlates at r = +0.39 and is not significant in the regression (p = 0.08) — the old claim is not supported by the data, and neither is the opposite reading |
| No model at all | A six-factor regression, with a 5-fold cross-validated check |
| README named a notebook file that was not in the repo | The README names the files that are actually here |

## Languages

- **Python 53%** (14,530 bytes) — `happiness_analysis.py`
- **Jupyter Notebook 47%** (12,937 bytes) — `world-happiness-data-analysis-2019.ipynb`

This is the ratio GitHub shows for a repository, counted the way
GitHub counts it: code files only. Documentation (`.md`) and data
(`.csv`) files do not count towards it.

## How to run it

No outputs are shipped in this folder. Run the code and they appear.

```bash
pip install -r requirements.txt
python happiness_analysis.py
```

That creates:

- `outputs/happiness_analysis_results.xlsx` — Data_Profile, Countries,
  Top10, Bottom10, Correlations, Regression, Predictions
- `outputs/analysis_summary.md` — the headline numbers
- `outputs/charts/` — 6 PNG charts

Or open `world-happiness-data-analysis-2019.ipynb` and click
**Run > Run All Cells**. The notebook shows every table and chart
below the code that made it. No `.venv` is required — it is optional.

## Project structure

```text
world-happiness-data-analysis/
├── README.md
├── requirements.txt
├── happiness_analysis.py                     # all reusable code
├── world-happiness-data-analysis-2019.ipynb  # 31 cells, 0 outputs shipped
├── data/
│   └── 2019.csv                              # 156 countries, 9 columns
└── outputs/
    ├── README.md                             # how to generate the outputs
    ├── happiness_analysis_results.xlsx       # generated on run
    ├── analysis_summary.md                   # generated on run
    └── charts/                               # 6 PNG charts, generated on run
```

## Data source

World Happiness Report 2019, via Kaggle: [World Happiness](https://www.kaggle.com/datasets/unsdsn/world-happiness) (dataset `unsdsn/world-happiness`, file `2019.csv`). The scores come from the Gallup World Poll; the six factors are the report's own explanatory variables. The file in `data/` is that same 2019.csv (156 rows, 9 columns, 0 missing values).

## A note on opening the files

- `.xlsx` files are binary — open them in **Excel**, not in VS Code.
  In a text editor they look like garbled symbols; that is normal.
- `.py`, `.md` and `.csv` files are plain text and open fine in VS Code.

## Limits — read before quoting the findings

- One year, 156 countries: a snapshot, not a trend.
- The six factors move together (GDP and life expectancy correlate
  at r = 0.84), so single-factor rankings overstate how much each
  factor matters on its own.
- Correlation is not causation: richer, healthier countries are
  happier in this data, but this cannot prove that raising GDP
  would raise happiness.
- The Corruption column's exact coding is unclear in the Kaggle
  file; it rises with happiness here and is not significant in the
  regression, so do not over-interpret it in either direction.
- This is a practice project on a public dataset, not professional
  work for a business.

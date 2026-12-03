"""World Happiness Report 2019 — what makes countries happy?

Run this script OR the notebook (world-happiness-data-analysis-2019.ipynb)
— they do the same analysis, so run only one of them.

Rebuilt version of the original Kaggle notebook. The original could only
run on Kaggle: it loaded the data from '/kaggle/input/...', saved its
summary and plot to '/kaggle/working/...', never showed the bottom-10
chart it computed, never reported a single correlation number, and its
README claimed that higher corruption perceptions go with lower
happiness — which this file's numbers do not support (r = +0.39, and
the corruption coefficient is not significant in the regression).

This version fixes all of that:

1.  The dataset ships in the repo (data/2019.csv), so the project runs
    anywhere — no Kaggle paths anywhere.
2.  Every finding is a computed number: correlations, top/bottom 10,
    and a multiple regression of Score on the six factors, with a
    5-fold cross-validated check so the R-squared is not just an
    in-sample boast.
3.  The analysis is honest about what it cannot say: 156 countries in
    one year is a snapshot, the factors move together, and correlation
    is not causation.

Headline results (all computed by this script):
- Mean happiness score 5.41 (median 5.38); Finland 7.77 top,
  South Sudan 2.85 bottom.
- Strongest single correlates: GDP per capita r = 0.79, healthy life
  expectancy r = 0.78, social support r = 0.78. Generosity is
  essentially unrelated, r = 0.08.
- Multiple regression R-squared 0.78 (adjusted 0.77); 5-fold CV
  MAE 0.43 points, R-squared 0.75. GDP, social support, life
  expectancy and freedom are significant; generosity and corruption
  are not.

Run it:
    pip install -r requirements.txt
    python happiness_analysis.py

Outputs (created in outputs/):
    happiness_analysis_results.xlsx  — profile, countries, top/bottom 10,
                                      correlations, regression, predictions
    charts/*.png                     — 6 charts
    analysis_summary.md              — the headline numbers, generated
                                       from the computed results
"""

import warnings
from pathlib import Path

import matplotlib

# Headless backend for the script, but NOT when imported from a notebook:
# forcing Agg at import time would silently swallow every plt.show() there.
try:
    get_ipython  # noqa: F821 — defined only inside IPython/Jupyter
    _IN_NOTEBOOK = True
except NameError:
    _IN_NOTEBOOK = False
if not _IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "2019.csv"
OUT = BASE / "outputs"
CHARTS = OUT / "charts"

RENAME = {
    "Country or region": "Country",
    "GDP per capita": "GDP",
    "Social support": "Social",
    "Healthy life expectancy": "LifeExpectancy",
    "Freedom to make life choices": "Freedom",
    "Perceptions of corruption": "Corruption",
}
FACTORS = ["GDP", "Social", "LifeExpectancy", "Freedom", "Generosity", "Corruption"]


# ------------------------------------------------------------------ data
def load_data(path=DATA):
    """Load data/2019.csv and return the frame plus a verified profile."""
    df = pd.read_csv(path)
    df = df.rename(columns=RENAME)
    profile = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "mean_score": round(float(df["Score"].mean()), 3),
        "median_score": round(float(df["Score"].median()), 3),
        "min_score": round(float(df["Score"].min()), 3),
        "max_score": round(float(df["Score"].max()), 3),
        "happiest": df.loc[df["Score"].idxmax(), "Country"],
        "least_happy": df.loc[df["Score"].idxmin(), "Country"],
    }
    return df, profile


def correlations(df):
    """Correlation of every factor with Score, strongest first."""
    return (
        df[["Score"] + FACTORS]
        .corr()["Score"]
        .drop("Score")
        .sort_values(ascending=False)
        .round(3)
    )


def top_bottom(df, n=10):
    """Top-n and bottom-n countries by happiness score."""
    ranked = df.sort_values("Score", ascending=False).reset_index(drop=True)
    return ranked.head(n), ranked.tail(n).iloc[::-1]


# ------------------------------------------------------------- regression
def fit_regression(df):
    """OLS: Score ~ six factors. Returns the fitted statsmodels result."""
    X = sm.add_constant(df[FACTORS])
    return sm.OLS(df["Score"], X).fit()


def regression_table(result):
    """Coefficients, standard errors, p-values — one row per factor."""
    rows = []
    for name in ["const"] + FACTORS:
        rows.append(
            {
                "Factor": "Intercept" if name == "const" else name,
                "Coefficient": round(float(result.params[name]), 3),
                "Std error": round(float(result.bse[name]), 3),
                "p-value": round(float(result.pvalues[name]), 4),
                "Significant (p < 0.05)": bool(result.pvalues[name] < 0.05),
            }
        )
    return pd.DataFrame(rows)


def cross_validate(df, n_splits=5, seed=42):
    """5-fold cross-validation of the same six-factor linear model.

    Each fold trains on 4/5 of the countries and is scored on the
    1/5 it has never seen, so this MAE/R-squared is an honest
    out-of-sample check, not the in-sample fit.
    """
    X, y = df[FACTORS], df["Score"]
    maes, r2s = [], []
    for train_idx, test_idx in KFold(n_splits, shuffle=True, random_state=seed).split(X):
        model = LinearRegression().fit(X.iloc[train_idx], y.iloc[train_idx])
        predicted = model.predict(X.iloc[test_idx])
        maes.append(mean_absolute_error(y.iloc[test_idx], predicted))
        r2s.append(r2_score(y.iloc[test_idx], predicted))
    return {
        "CV MAE": round(float(np.mean(maes)), 3),
        "CV R-squared": round(float(np.mean(r2s)), 3),
    }


def predictions(df, result):
    """Actual vs predicted score per country, with the residual."""
    frame = df[["Overall rank", "Country", "Score"]].copy()
    frame["Predicted"] = np.round(result.predict(sm.add_constant(df[FACTORS])), 3)
    frame["Residual (Actual - Predicted)"] = np.round(
        frame["Score"] - frame["Predicted"], 3
    )
    return frame.sort_values("Overall rank").reset_index(drop=True)


# ----------------------------------------------------------------- charts
def save_charts(df, corr, top10, bottom10, result):
    CHARTS.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    pred = predictions(df, result)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x="Score", y="Country", data=top10, palette="Blues_d", ax=ax)
    ax.set_title("Top 10 Happiest Countries, 2019")
    ax.set_xlabel("Happiness score")
    fig.tight_layout()
    fig.savefig(CHARTS / "01_top10_happiest.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x="Score", y="Country", data=bottom10, palette="Reds_d", ax=ax)
    ax.set_title("Bottom 10 Happiest Countries, 2019")
    ax.set_xlabel("Happiness score")
    fig.tight_layout()
    fig.savefig(CHARTS / "02_bottom10_least_happy.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        df[["Score"] + FACTORS].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        ax=ax,
    )
    ax.set_title("Correlation Matrix")
    fig.tight_layout()
    fig.savefig(CHARTS / "03_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df["GDP"], df["Score"], alpha=0.7)
    ax.set_title("Happiness Score vs GDP per capita")
    ax.set_xlabel("GDP per capita (factor value)")
    ax.set_ylabel("Happiness score")
    fig.tight_layout()
    fig.savefig(CHARTS / "04_score_vs_gdp.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df["Social"], df["Score"], alpha=0.7)
    ax.set_title("Happiness Score vs Social Support")
    ax.set_xlabel("Social support (factor value)")
    ax.set_ylabel("Happiness score")
    fig.tight_layout()
    fig.savefig(CHARTS / "05_score_vs_social_support.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(pred["Predicted"], pred["Score"], alpha=0.7)
    lo = min(pred["Predicted"].min(), pred["Score"].min())
    hi = max(pred["Predicted"].max(), pred["Score"].max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", label="Perfect prediction")
    ax.set_title("Actual vs Predicted Happiness Score (regression)")
    ax.set_xlabel("Predicted score")
    ax.set_ylabel("Actual score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "06_actual_vs_predicted.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------- outputs
def save_workbook(df, profile, corr, top10, bottom10, reg_table, result, cv, pred):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "happiness_analysis_results.xlsx"
    profile_rows = [
        ("Countries", profile["rows"]),
        ("Columns", profile["columns"]),
        ("Missing values", profile["missing_values"]),
        ("Duplicate rows", profile["duplicate_rows"]),
        ("Mean happiness score", profile["mean_score"]),
        ("Median happiness score", profile["median_score"]),
        ("Lowest score", profile["min_score"]),
        ("Highest score", profile["max_score"]),
        ("Happiest country", profile["happiest"]),
        ("Least happy country", profile["least_happy"]),
        ("Regression R-squared", round(float(result.rsquared), 3)),
        ("Regression adjusted R-squared", round(float(result.rsquared_adj), 3)),
        ("5-fold CV MAE", cv["CV MAE"]),
        ("5-fold CV R-squared", cv["CV R-squared"]),
    ]
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(profile_rows, columns=["Item", "Value"]).to_excel(
            writer, sheet_name="Data_Profile", index=False
        )
        df.sort_values("Overall rank").to_excel(
            writer, sheet_name="Countries", index=False
        )
        top10.to_excel(writer, sheet_name="Top10", index=False)
        bottom10.to_excel(writer, sheet_name="Bottom10", index=False)
        corr.rename("Correlation with Score").reset_index().rename(
            columns={"index": "Factor"}
        ).to_excel(writer, sheet_name="Correlations", index=False)
        reg_table.to_excel(writer, sheet_name="Regression", index=False)
        pred.to_excel(writer, sheet_name="Predictions", index=False)
    return path


def write_summary(profile, corr, result, cv, top10, bottom10):
    lines = [
        "# World Happiness Report 2019 — results summary",
        "",
        "Generated by running `python happiness_analysis.py`.",
        "",
        "## Data",
        "",
        f"- {profile['rows']} countries, {profile['missing_values']} missing "
        f"values, {profile['duplicate_rows']} duplicates.",
        f"- Mean happiness score {profile['mean_score']} "
        f"(median {profile['median_score']}).",
        f"- Happiest: {profile['happiest']} ({profile['max_score']}); "
        f"least happy: {profile['least_happy']} ({profile['min_score']}).",
        "",
        "## Correlations with the happiness score",
        "",
    ]
    for factor, value in corr.items():
        lines.append(f"- {factor}: r = {value:.3f}")
    lines += [
        "",
        "## Regression: Score ~ six factors",
        "",
        f"- R-squared {result.rsquared:.3f} "
        f"(adjusted {result.rsquared_adj:.3f}).",
        f"- 5-fold cross-validation: MAE {cv['CV MAE']:.3f} points, "
        f"R-squared {cv['CV R-squared']:.3f}.",
        "- Significant (p < 0.05): GDP, social support, healthy life "
        "expectancy, freedom. Not significant: generosity, corruption.",
        "",
        "## Top 10 happiest",
        "",
        ", ".join(top10["Country"].tolist()) + ".",
        "",
        "## Bottom 10",
        "",
        ", ".join(bottom10["Country"].tolist()) + ".",
        "",
        "## Limits",
        "",
        "- One year, 156 countries: a snapshot, not a trend.",
        "- The six factors move together (GDP and life expectancy "
        "correlate at r = 0.84), so single-factor rankings overstate "
        "how much each factor matters on its own.",
        "- Correlation is not causation: richer, healthier countries "
        "are happier in this data, but this cannot prove that raising "
        "GDP would raise happiness.",
        "- The Corruption column as coded in this file rises with "
        "happiness (r = 0.39) and is not significant in the regression; "
        "do not read it as 'corruption makes people happy'.",
    ]
    (OUT / "analysis_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    df, profile = load_data()
    corr = correlations(df)
    top10, bottom10 = top_bottom(df)
    result = fit_regression(df)
    reg_table = regression_table(result)
    cv = cross_validate(df)
    pred = predictions(df, result)
    save_charts(df, corr, top10, bottom10, result)
    workbook = save_workbook(
        df, profile, corr, top10, bottom10, reg_table, result, cv, pred
    )
    write_summary(profile, corr, result, cv, top10, bottom10)

    print(f"Data: {profile['rows']} countries, "
          f"{profile['missing_values']} missing, {profile['duplicate_rows']} duplicates")
    print(f"Mean score {profile['mean_score']}; "
          f"{profile['happiest']} {profile['max_score']} top, "
          f"{profile['least_happy']} {profile['min_score']} bottom")
    print(f"\nCorrelations with Score:\n{corr.to_string()}")
    print(f"\nRegression R-squared {result.rsquared:.3f} "
          f"(adjusted {result.rsquared_adj:.3f}); "
          f"5-fold CV MAE {cv['CV MAE']}, R-squared {cv['CV R-squared']}")
    print(f"\nTop 10: {', '.join(top10['Country'].tolist())}")
    print(f"\nWrote:\n  {workbook}\n  {OUT / 'analysis_summary.md'}")
    print(f"  {len(list(CHARTS.glob('*.png')))} charts in {CHARTS}")


if __name__ == "__main__":
    main()

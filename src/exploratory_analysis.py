"""Exploratory Data Analysis (Phase 4).

Purpose
-------
Answer, with numbers, the questions the project README promises to
explore: which factors relate to final grades, and how strongly?

Everything here is descriptive statistics only — no modelling, no
fitting, so nothing in this module can leak information into the
preprocessing or training stages. The EDA runs on the *cleaned*
dataset produced by src.data_cleaning.
"""

import pandas as pd

from src.data_cleaning import clean_student_data
from src.data_loader import TARGET_COLUMN, load_student_data


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for every numeric column.

    Returns the standard count/mean/std/min/quartiles/max table, with
    the target column first for easy reading.
    """
    cols = [TARGET_COLUMN] + [
        c for c in df.select_dtypes(include="number").columns
        if c != TARGET_COLUMN
    ]
    return df[cols].describe().T


def correlations_with_target(df: pd.DataFrame) -> pd.Series:
    """Pearson correlation of every numeric feature with the target G3.

    Sorted by absolute strength (strongest first). Note that G1/G2 are
    expected to dominate — they are prior grades, not causal surprises.
    """
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()[TARGET_COLUMN].drop(TARGET_COLUMN)
    return corr.reindex(corr.abs().sort_values(ascending=False).index)


def categorical_group_means(
    df: pd.DataFrame,
    min_group_size: int = 10,
) -> pd.DataFrame:
    """Mean final grade (G3) per category, for every categorical column.

    Categories with fewer than `min_group_size` students are labelled
    "(small n)" so that differences based on 3-4 students are not
    over-interpreted.
    """
    rows = []
    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        grouped = df.groupby(col)[TARGET_COLUMN].agg(["mean", "count"])
        for category, stats in grouped.iterrows():
            rows.append({
                "feature": col,
                "category": category,
                "mean_G3": round(stats["mean"], 2),
                "n_students": int(stats["count"]),
                "small_n": int(stats["count"]) < min_group_size,
            })
    out = pd.DataFrame(rows)
    # Show features with the largest spread between their category
    # means first (interesting for the report), then by category name.
    spread = (
        out.groupby("feature")["mean_G3"].agg(lambda s: s.max() - s.min())
        .sort_values(ascending=False)
        .index
    )
    out["feature"] = pd.Categorical(out["feature"], categories=spread, ordered=True)
    return out.sort_values(["feature", "mean_G3"], ascending=[True, False])


def grade_distribution_summary(df: pd.DataFrame) -> dict:
    """Key facts about the target distribution, for the README/report."""
    g3 = df[TARGET_COLUMN]
    return {
        "n_students": int(len(df)),
        "mean": round(float(g3.mean()), 2),
        "median": float(g3.median()),
        "std": round(float(g3.std()), 2),
        "min": int(g3.min()),
        "max": int(g3.max()),
        "below_10": int((g3 < 10).sum()),
        "pass_rate_10": round(float((g3 >= 10).mean()) * 100, 1),
    }


def run_eda_report(course: str = "math") -> dict:
    """Run the full EDA on one course and return everything as a dict.

    Also prints a readable summary when used as a script.
    """
    raw = load_student_data(course)
    cleaned, _ = clean_student_data(raw)

    corr = correlations_with_target(cleaned)
    group_means = categorical_group_means(cleaned)

    # Top 3 categorical features by spread between category means.
    spread = group_means.groupby("feature", observed=True)["mean_G3"].agg(
        lambda s: s.max() - s.min()
    )
    top_categorical = list(spread.sort_values(ascending=False).head(3).index)

    result = {
        "course": course,
        "target_summary": grade_distribution_summary(cleaned),
        "correlations": corr,
        "top_numeric_factors": corr.head(5),
        "top_categorical_features": top_categorical,
        "group_means": group_means,
    }

    if __name__ == "__main__":
        ts = result["target_summary"]
        print(f"=== EDA report: {course} ({ts['n_students']} students) ===\n")
        print("Target G3:", ts, "\n")
        print("Top numeric correlations with G3:")
        print(result["top_numeric_factors"].to_string(), "\n")
        print("Most interesting categorical features:", top_categorical, "\n")
        for feature in top_categorical:
            subset = group_means[group_means["feature"] == feature]
            print(f"--- Mean G3 by {feature} ---")
            print(subset.drop(columns="feature").to_string(index=False), "\n")

    return result


if __name__ == "__main__":
    run_eda_report("math")

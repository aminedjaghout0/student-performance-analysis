"""Tests for the exploratory analysis module (Phase 4)."""

import pandas as pd

from src.data_cleaning import clean_student_data
from src.data_loader import TARGET_COLUMN, load_student_data
from src.exploratory_analysis import (
    correlations_with_target,
    categorical_group_means,
    grade_distribution_summary,
    numeric_summary,
)


def _cleaned_math() -> pd.DataFrame:
    raw = load_student_data("math")
    cleaned, _ = clean_student_data(raw)
    return cleaned


def test_numeric_summary_covers_all_numeric_columns():
    df = _cleaned_math()
    summary = numeric_summary(df)
    n_numeric = df.select_dtypes(include="number").shape[1]
    assert len(summary) == n_numeric
    assert summary.index[0] == TARGET_COLUMN # target first for readability
    assert {"mean", "std", "50%"}.issubset(summary.columns)


def test_correlations_sorted_by_strength_and_no_target():
    df = _cleaned_math()
    corr = correlations_with_target(df)
    assert TARGET_COLUMN not in corr.index
    # Sorted by absolute value, strongest first.
    abs_values = corr.abs()
    assert abs_values.is_monotonic_decreasing
    # G1/G2 are prior grades of the same student: they must dominate.
    assert corr["G1"] > 0.8
    assert corr["G2"] > 0.9


def test_group_means_structured_and_flagged():
    df = _cleaned_math()
    means = categorical_group_means(df, min_group_size=10)
    assert {"feature", "category", "mean_G3", "n_students", "small_n"} <= set(means.columns)
    # A school with only 3 students must be flagged as small-n.
    small = means[means["n_students"] < 10]
    assert small["small_n"].all()
    # Mean grades must stay within the documented 0-20 scale.
    assert means["mean_G3"].between(0, 20).all()


def test_grade_distribution_summary_values_consistent():
    df = _cleaned_math()
    ts = grade_distribution_summary(df)
    assert ts["n_students"] == len(df)
    assert ts["min"] == int(df[TARGET_COLUMN].min())
    assert ts["max"] == int(df[TARGET_COLUMN].max())
    assert 0 <= ts["pass_rate_10"] <= 100

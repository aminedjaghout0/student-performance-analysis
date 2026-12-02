"""Data visualisation (Phase 5).

Generates the publication-style charts referenced in the README and
saves them to results/visualizations/ (gitignored; regenerate with
`python -m src.visualization`).

Design choices
--------------
- One figure per insight, not a grid of everything — each chart answers
  one question from the EDA.
- Fixed random-free plotting (no randomness), so every regeneration
  produces identical images.
- All charts are saved at 150 dpi, wide enough for README embedding.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg") # headless: works without a display, e.g. in CI
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_cleaning import clean_student_data
from src.data_loader import TARGET_COLUMN, load_student_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = PROJECT_ROOT / "results" / "visualizations"

# Consistent, colour-blind-friendly look across all charts.
sns.set_theme(style="whitegrid", palette="colorblind")
FIG_SIZE = (8, 4.5)


def _save(fig: plt.Figure, name: str) -> Path:
    """Save a figure into results/visualizations and close it."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_target_distribution(df: pd.DataFrame) -> Path:
    """Histogram of final grades G3 with the mean marked.

    Question answered: what do final grades look like — centre, spread,
    and how many students are below the 10/20 pass mark?
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    sns.histplot(df[TARGET_COLUMN], bins=range(0, 21), discrete=True, ax=ax)
    mean = df[TARGET_COLUMN].mean()
    ax.axvline(mean, color="crimson", linestyle="--", linewidth=1.5,
               label=f"Mean = {mean:.1f}")
    ax.set(title="Distribution of final grades (G3) — Mathematics",
           xlabel="Final grade G3 (0–20)", ylabel="Number of students")
    ax.legend()
    return _save(fig, "01_target_distribution.png")


def plot_top_correlations(df: pd.DataFrame, top_n: int = 10) -> Path:
    """Horizontal bar chart of the strongest numeric correlations with G3.

    Question answered: which numeric factors move together with the
    final grade? (G1/G2 are prior grades, so their dominance is
    expected — noted in the README.)
    """
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()[TARGET_COLUMN].drop(TARGET_COLUMN)
    corr = corr.reindex(corr.abs().sort_values().index).tail(top_n)

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in corr]
    ax.barh(corr.index, corr.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title=f"Top {top_n} correlations with final grade (G3)",
           xlabel="Pearson correlation")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
    return _save(fig, "02_top_correlations.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> Path:
    """Heatmap of all numeric columns, ordered so G3 is first.

    Question answered: how do the numeric factors relate to each other?
    (e.g. Medu/Fedu travel together, Dalc/Walc travel together.)
    """
    numeric = df.select_dtypes(include="number")
    cols = [TARGET_COLUMN] + [c for c in numeric.columns if c != TARGET_COLUMN]
    corr = numeric[cols].corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="RdBu_r", center=0, square=True,
                linewidths=0.4, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation matrix of numeric features (G3 first)")
    return _save(fig, "03_correlation_heatmap.png")


def plot_studytime_effect(df: pd.DataFrame) -> Path:
    """Boxplot of G3 by weekly study time (1 = <2 h ... 4 = >10 h).

    Question answered: does studying more translate into higher grades?
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    sns.boxplot(data=df, x="studytime", y=TARGET_COLUMN, ax=ax)
    ax.set(title="Final grade by weekly study time",
           xlabel="Study time (1 = <2 h, 2 = 2–5 h, 3 = 5–10 h, 4 = >10 h)",
           ylabel="Final grade G3")
    return _save(fig, "04_studytime_effect.png")


def plot_previous_grades(df: pd.DataFrame) -> Path:
    """Scatter of G1 and G2 against G3 with a trend line each.

    Question answered: how predictive are the two period grades? This
    visualises why they dominate feature importance later.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, col in zip(axes, ["G1", "G2"]):
        sns.regplot(data=df, x=col, y=TARGET_COLUMN, ax=ax,
                    scatter_kws={"alpha": 0.4, "s": 18},
                    line_kws={"color": "crimson"})
        ax.set(title=f"{col} vs final grade G3", xlabel=f"{col} (0–20)")
    axes[0].set_ylabel("Final grade G3")
    return _save(fig, "05_previous_grades_vs_g3.png")


def plot_absences(df: pd.DataFrame) -> Path:
    """Histogram of absences.

    Question answered: is attendance broadly healthy, with a few
    extreme cases (the 75-absence outlier known from cleaning)?
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    sns.histplot(df["absences"], bins=30, ax=ax)
    ax.set(title="Distribution of school absences",
           xlabel="Absences (days)", ylabel="Number of students")
    return _save(fig, "06_absences_distribution.png")


def generate_all_visualizations(course: str = "math") -> list[Path]:
    """Generate every standard chart for one course. Returns file paths."""
    raw = load_student_data(course)
    cleaned, _ = clean_student_data(raw)

    paths = [
        plot_target_distribution(cleaned),
        plot_top_correlations(cleaned),
        plot_correlation_heatmap(cleaned),
        plot_studytime_effect(cleaned),
        plot_previous_grades(cleaned),
        plot_absences(cleaned),
    ]
    return paths


if __name__ == "__main__":
    for path in generate_all_visualizations("math"):
        print(f"Saved: {path}")

#!/usr/bin/env python3
"""
visualize.py — Smartphone Design Analysis Visualizations
=========================================================
Reads processed_data/ outputs and generates:
  1. Word cloud — positive design terms
  2. Word cloud — negative design terms
  3. Bar chart — sentiment distribution by brand
  4. Heatmap — aspect mention frequency by brand
  5. Stacked bar — ABSA positive% per brand × aspect

Saves all figures to processed_data/figures/

Usage:
    python visualize.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False
    print("wordcloud not installed — skipping word clouds. Run: pip install wordcloud")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
OUT_DIR = ROOT / "processed_data"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BRAND_COLORS = {
    "samsung": "#1428A0",   # Samsung blue
    "pixel":   "#4285F4",   # Google blue
    "oneplus": "#F50514",   # OnePlus red
    "other":   "#9E9E9E",
}

ASPECT_LABELS = {
    "ergonomics": "Ergonomics",
    "camera_design": "Camera Design",
    "display": "Display",
    "materials": "Materials",
    "size_weight": "Size & Weight",
    "premium_feel": "Premium Feel",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_csv(name: str) -> pd.DataFrame | None:
    path = OUT_DIR / name
    if not path.exists():
        print(f"  [skip] {name} not found — run process_comments.py first")
        return None
    df = pd.read_csv(path)
    print(f"  Loaded {name}: {len(df):,} rows")
    return df


def save_fig(name: str):
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")

# ---------------------------------------------------------------------------
# 1 & 2 — Word Clouds
# ---------------------------------------------------------------------------

def plot_wordclouds(absa_df: pd.DataFrame):
    if not HAS_WORDCLOUD:
        return

    print("\n  [1/5] Word Clouds...")

    for sentiment, color_map, fname in [
        ("positive", "Greens",  "wordcloud_positive.png"),
        ("negative", "Reds",    "wordcloud_negative.png"),
    ]:
        subset = absa_df[absa_df["sentiment_label"] == sentiment]
        if subset.empty:
            print(f"    No {sentiment} rows — skipping")
            continue

        combined = " ".join(subset["clean_text"].fillna("").tolist())
        # Remove very short words and common noise
        combined = re.sub(r"\b\w{1,2}\b", "", combined)

        wc = WordCloud(
            width=1200,
            height=600,
            background_color="white",
            colormap=color_map,
            max_words=80,
            collocations=True,
            min_font_size=10,
        ).generate(combined)

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        label = "Positive" if sentiment == "positive" else "Negative"
        ax.set_title(
            f"{label} Design Comments — Word Cloud",
            fontsize=16, fontweight="bold", pad=12
        )
        save_fig(fname)


# ---------------------------------------------------------------------------
# 3 — Sentiment Distribution by Brand (grouped bar)
# ---------------------------------------------------------------------------

def plot_sentiment_by_brand(sent_df: pd.DataFrame):
    print("\n  [2/5] Sentiment by Brand...")

    brands = ["samsung", "pixel", "oneplus"]
    labels = ["positive", "neutral", "negative"]
    colors = ["#4CAF50", "#9E9E9E", "#F44336"]

    data = {}
    for brand in brands:
        sub = sent_df[sent_df["brand"] == brand]
        total = max(len(sub), 1)
        data[brand] = {
            lbl: round(len(sub[sub["sentiment_label"] == lbl]) / total * 100, 1)
            for lbl in labels
        }

    x = np.arange(len(brands))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (lbl, color) in enumerate(zip(labels, colors)):
        vals = [data[b].get(lbl, 0) for b in brands]
        bars = ax.bar(x + i * width, vals, width, label=lbl.title(), color=color, alpha=0.85)
        for bar, val in zip(bars, vals):
            if val > 3:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{val:.0f}%", ha="center", va="bottom", fontsize=9
                )

    ax.set_xticks(x + width)
    ax.set_xticklabels([b.title() for b in brands], fontsize=12)
    ax.set_ylabel("% of Comments", fontsize=12)
    ax.set_title("Sentiment Distribution by Brand", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    save_fig("sentiment_by_brand.png")


# ---------------------------------------------------------------------------
# 4 — Heatmap: Aspect Mention Frequency by Brand
# ---------------------------------------------------------------------------

def plot_aspect_heatmap(absa_df: pd.DataFrame):
    print("\n  [3/5] Aspect Mention Heatmap...")

    brands = ["samsung", "pixel", "oneplus"]
    aspects = list(ASPECT_LABELS.keys())

    matrix = pd.DataFrame(index=aspects, columns=brands, dtype=float).fillna(0)
    for brand in brands:
        sub = absa_df[absa_df["brand"] == brand]
        total = max(len(sub), 1)
        for aspect in aspects:
            count = len(sub[sub["aspect"] == aspect])
            matrix.loc[aspect, brand] = round(count / total * 100, 1)

    matrix.index = [ASPECT_LABELS[a] for a in matrix.index]
    matrix.columns = [c.title() for c in matrix.columns]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix.astype(float),
        annot=True,
        fmt=".1f",
        cmap="Blues",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "% of brand mentions"},
        ax=ax,
    )
    ax.set_title("Aspect Mention Frequency by Brand (%)", fontsize=14, fontweight="bold")
    ax.set_ylabel("")
    ax.set_xlabel("")
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11, rotation=0)
    save_fig("aspect_heatmap.png")


# ---------------------------------------------------------------------------
# 5 — Stacked Bar: ABSA Positive% per Brand × Aspect
# ---------------------------------------------------------------------------

def plot_absa_stacked(absa_df: pd.DataFrame):
    print("\n  [4/5] ABSA Positive % Stacked Bar...")

    brands = ["samsung", "pixel", "oneplus"]
    aspects = list(ASPECT_LABELS.keys())
    aspect_display = [ASPECT_LABELS[a] for a in aspects]

    pos_data = {}
    neg_data = {}
    for brand in brands:
        sub = absa_df[absa_df["brand"] == brand]
        pos_list, neg_list = [], []
        for aspect in aspects:
            asp_sub = sub[sub["aspect"] == aspect]
            total = max(len(asp_sub), 1)
            pos_pct = len(asp_sub[asp_sub["sentiment_label"] == "positive"]) / total * 100
            neg_pct = len(asp_sub[asp_sub["sentiment_label"] == "negative"]) / total * 100
            pos_list.append(round(pos_pct, 1))
            neg_list.append(round(neg_pct, 1))
        pos_data[brand] = pos_list
        neg_data[brand] = neg_list

    x = np.arange(len(aspects))
    n_brands = len(brands)
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

    for ax, (sentiment, data_dict, title, cmap_colors) in zip(
        axes,
        [
            ("positive", pos_data, "Positive Sentiment %", ["#1428A0", "#4285F4", "#F50514"]),
            ("negative", neg_data, "Negative Sentiment %", ["#3F52CC", "#74A9FE", "#FF6666"]),
        ],
    ):
        for i, (brand, color) in enumerate(zip(brands, cmap_colors)):
            bars = ax.bar(
                x + i * width,
                data_dict[brand],
                width,
                label=brand.title(),
                color=color,
                alpha=0.85,
            )
            for bar, val in zip(bars, data_dict[brand]):
                if val > 5:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.5,
                        f"{val:.0f}%",
                        ha="center", va="bottom", fontsize=7,
                    )

        ax.set_xticks(x + width)
        ax.set_xticklabels(aspect_display, rotation=30, ha="right", fontsize=10)
        ax.set_ylabel("% of aspect mentions", fontsize=11)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.set_ylim(0, 110)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Aspect-Based Sentiment by Brand", fontsize=15, fontweight="bold", y=1.01)
    save_fig("absa_by_brand.png")


# ---------------------------------------------------------------------------
# 6 — Benchmarking Matrix heatmap
# ---------------------------------------------------------------------------

def plot_benchmarking_heatmap(matrix_df: pd.DataFrame):
    print("\n  [5/5] Benchmarking Matrix Heatmap...")

    brands = ["samsung", "pixel", "oneplus"]
    aspects = list(ASPECT_LABELS.keys())

    pivot = matrix_df.pivot_table(
        index="aspect", columns="brand", values="positive_pct", aggfunc="first"
    ).reindex(index=aspects, columns=brands)
    pivot.index = [ASPECT_LABELS[a] for a in pivot.index]
    pivot.columns = [c.title() for c in pivot.columns]

    fig, ax = plt.subplots(figsize=(8, 6))
    mask = pivot.isna()
    annot = pivot.copy().astype(object)
    annot[mask] = "N/A"
    # Format floats only where not masked
    for r in pivot.index:
        for c in pivot.columns:
            if not pd.isna(pivot.loc[r, c]):
                annot.loc[r, c] = f"{pivot.loc[r, c]:.0f}%"

    sns.heatmap(
        pivot.astype(float),
        annot=annot,
        fmt="",
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Positive Sentiment %"},
        ax=ax,
        mask=mask,
    )
    ax.set_title("Competitor Benchmarking — Positive Sentiment % by Feature", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11, rotation=0)
    save_fig("benchmarking_heatmap.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Visualization Pipeline")
    print("=" * 60)

    absa_df = load_csv("comments_absa.csv")
    sent_df = load_csv("comments_sentiment.csv")
    matrix_df = load_csv("benchmarking_matrix.csv")

    if absa_df is not None:
        plot_wordclouds(absa_df)
        plot_aspect_heatmap(absa_df)
        plot_absa_stacked(absa_df)

    if sent_df is not None:
        plot_sentiment_by_brand(sent_df)

    if matrix_df is not None:
        plot_benchmarking_heatmap(matrix_df)

    print("\n" + "=" * 60)
    print(f"Figures saved to: {FIG_DIR}/")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  {p.name}")
    print("=" * 60)


if __name__ == "__main__":
    main()

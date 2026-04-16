"""
generate_charts.py
==================
Generates comparison charts for Samsung Galaxy A55, Google Pixel 8, and Google Pixel 8a.
Outputs are organised into subfolders under  ./data/

Run:  python generate_charts.py
"""

import os
import warnings
import textwrap

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
DATA   = os.path.join(BASE, "data")

DIRS = {
    "specs":       os.path.join(DATA, "01_specs"),
    "sentiment":   os.path.join(DATA, "02_sentiment"),
    "aspects":     os.path.join(DATA, "03_aspects"),
    "performance": os.path.join(DATA, "04_performance"),
    "value":       os.path.join(DATA, "05_value"),
    "summary":     os.path.join(DATA, "06_summary"),
}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

# ── Brand palette ──────────────────────────────────────────────────────────────
PHONES  = ["Samsung A55", "Pixel 8", "Pixel 8a"]
COLORS  = {"Samsung A55": "#1428A0", "Pixel 8": "#4285F4", "Pixel 8a": "#34A853"}
CLIST   = [COLORS[p] for p in PHONES]

def savefig(folder_key, filename):
    path = os.path.join(DIRS[folder_key], filename)
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  saved → data/{os.path.basename(DIRS[folder_key])}/{filename}")

# ══════════════════════════════════════════════════════════════════════════════
# ── Load data ─────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

print("Loading data …")

# ── 1. Specs from datasheets ──────────────────────────────────────────────────
def load_spec(fname):
    df = pd.read_csv(os.path.join(BASE, "phone_datasheets", fname))
    return dict(zip(df["Specification"].str.strip(), df["Value"].astype(str).str.strip()))

specs = {
    "Samsung A55": load_spec("Samsung_Galaxy_A55_datasheet.csv"),
    "Pixel 8":     load_spec("Google_Pixel_8_datasheet.csv"),
    "Pixel 8a":    load_spec("Google_Pixel_8a_datasheet.csv"),
}

# ── 2. Sentiment summary ───────────────────────────────────────────────────────
summary_df = pd.read_csv(os.path.join(BASE, "processed_data", "phone_model_sentiment_summary.csv"))
summary_df.columns = summary_df.columns.str.strip()

# Filter to our 3 phones only
target_models = {
    "Samsung A55": ["A55", "Galaxy A55"],
    "Pixel 8":     ["Pixel 8"],
    "Pixel 8a":    ["Pixel 8a"],
}

def get_sentiment_row(label):
    model_names = target_models[label]
    for name in model_names:
        rows = summary_df[summary_df["Model name"].str.contains(name, case=False, na=False)]
        if not rows.empty:
            return rows.iloc[0]
    return None

sentiment = {}
for label in PHONES:
    row = get_sentiment_row(label)
    if row is not None:
        sentiment[label] = {
            "positive_pct": float(row["Positive pct"]),
            "negative_pct": float(row["Negative pct"]),
        }
    else:
        sentiment[label] = {"positive_pct": 0, "negative_pct": 0}

# ── 3. ABSA (aspect-based sentiment) ──────────────────────────────────────────
absa_raw = pd.read_csv(os.path.join(BASE, "processed_data", "comments_absa.csv"))

brand_map = {"samsung": "Samsung A55", "pixel": None}   # pixel split later

def map_brand_to_phone(row):
    brand = str(row.get("brand", "")).lower()
    # For pixel we'll keep as-is; we'll split by absa file comments_sentiment
    if brand == "samsung":
        return "Samsung A55"
    return None

absa_raw["phone"] = absa_raw.apply(map_brand_to_phone, axis=1)

# ── 4. Full sentiment with model column ───────────────────────────────────────
sent_full = pd.read_csv(os.path.join(BASE, "processed_data", "comments_sentiment.csv"))
sent_full["brand_lower"] = sent_full["brand"].astype(str).str.lower()

def assign_phone(row):
    b = row["brand_lower"]
    t = str(row.get("title", "")).lower() + " " + str(row.get("query", "")).lower()
    if b == "samsung":
        return "Samsung A55"
    if b == "pixel":
        if "pixel 8a" in t:
            return "Pixel 8a"
        if "pixel 8" in t:
            return "Pixel 8"
        return "Pixel 8"  # fallback
    return None

sent_full["phone"] = sent_full.apply(assign_phone, axis=1)
sent_filtered = sent_full[sent_full["phone"].isin(PHONES)].copy()

# Enrich absa with phone label via video_id join
absa_with_phone = absa_raw.merge(
    sent_full[["video_id", "phone"]].drop_duplicates("video_id"),
    on="video_id", how="left"
)
absa_with_phone["phone_final"] = absa_with_phone.apply(
    lambda r: r["phone_y"] if pd.notna(r["phone_y"]) and r["phone_y"] in PHONES
               else r["phone_x"],
    axis=1
)
absa = absa_with_phone[absa_with_phone["phone_final"].isin(PHONES)].copy()

# ── 5. Benchmarking matrix ────────────────────────────────────────────────────
bench = pd.read_csv(os.path.join(BASE, "processed_data", "benchmarking_matrix.csv"))

ASPECTS = ["ergonomics", "display", "materials", "size_weight", "premium_feel"]

# ══════════════════════════════════════════════════════════════════════════════
# ── Derived spec values ────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def extract_num(val, fallback=0):
    import re
    nums = re.findall(r"[\d,]+\.?\d*", str(val).replace(",", ""))
    return float(nums[0]) if nums else fallback

spec_data = {
    "Price (EUR)":        {"Samsung A55": 380, "Pixel 8": 700, "Pixel 8a": 400},
    "Battery (mAh)":      {"Samsung A55": 5000, "Pixel 8": 4575, "Pixel 8a": 4492},
    "Weight (g)":         {"Samsung A55": 213,  "Pixel 8": 187,  "Pixel 8a": 188},
    "Screen Size (in)":   {"Samsung A55": 6.6,  "Pixel 8": 6.2,  "Pixel 8a": 6.1},
    "Main Camera (MP)":   {"Samsung A55": 50,   "Pixel 8": 50,   "Pixel 8a": 64},
    "Selfie Camera (MP)": {"Samsung A55": 32,   "Pixel 8": 10.5, "Pixel 8a": 13},
    "PPI":                {"Samsung A55": 390,  "Pixel 8": 424,  "Pixel 8a": 430},
    "RAM (GB)":           {"Samsung A55": 8,    "Pixel 8": 8,    "Pixel 8a": 8},
    "AnTuTu (v10)":       {"Samsung A55": 843276, "Pixel 8": 1103632, "Pixel 8a": 915374},
    "Charging (W)":       {"Samsung A55": 25,   "Pixel 8": 27,   "Pixel 8a": 23},
    "Battery Life (h)":   {"Samsung A55": 123,  "Pixel 8": 107,  "Pixel 8a": 108},
}

# Software support years
sw_years = {"Samsung A55": 5, "Pixel 8": 7, "Pixel 8a": 7}

# IP rating score (67=1, 68=2)
ip_score = {"Samsung A55": 1, "Pixel 8": 2, "Pixel 8a": 1}

print("Data loaded.\n")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 1 — Horizontal Bar: Sentiment Overview ──────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 1: Bar — Sentiment Overview")
fig, ax = plt.subplots(figsize=(9, 4))
y = np.arange(len(PHONES))
bar_h = 0.35

pos_vals = [sentiment[p]["positive_pct"] for p in PHONES]
neg_vals = [sentiment[p]["negative_pct"] for p in PHONES]

bars_p = ax.barh(y + bar_h/2, pos_vals, bar_h, color=[COLORS[p] for p in PHONES],
                 label="Positive %", alpha=0.85)
bars_n = ax.barh(y - bar_h/2, neg_vals, bar_h, color=[COLORS[p] for p in PHONES],
                 label="Negative %", alpha=0.4, hatch="//")

ax.set_yticks(y)
ax.set_yticklabels(PHONES, fontsize=11)
ax.set_xlabel("Percentage (%)")
ax.set_title("Sentiment Overview — Positive vs Negative", fontweight="bold", pad=12)
ax.set_xlim(0, 105)

for bar, v in zip(bars_p, pos_vals):
    ax.text(v + 1, bar.get_y() + bar.get_height()/2, f"{v:.0f}%", va="center", fontsize=9)
for bar, v in zip(bars_n, neg_vals):
    ax.text(v + 1, bar.get_y() + bar.get_height()/2, f"{v:.0f}%", va="center", fontsize=9)

pos_patch = mpatches.Patch(color="grey", alpha=0.85, label="Positive %")
neg_patch = mpatches.Patch(color="grey", alpha=0.4, hatch="//", label="Negative %")
ax.legend(handles=[pos_patch, neg_patch], loc="lower right")
plt.tight_layout()
savefig("sentiment", "01_bar_sentiment_overview.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 2 — Column Chart: Spec Comparisons ─────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 2: Column — Spec Comparisons")
specs_to_plot = ["Battery (mAh)", "Weight (g)", "Screen Size (in)", "Charging (W)", "Battery Life (h)"]
n_specs = len(specs_to_plot)
x = np.arange(n_specs)
w = 0.25

fig, ax = plt.subplots(figsize=(12, 5))
for i, phone in enumerate(PHONES):
    vals = [spec_data[s][phone] for s in specs_to_plot]
    rects = ax.bar(x + i*w, vals, w, label=phone, color=COLORS[phone], alpha=0.88)
    for rect in rects:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h + h*0.01,
                f"{h:,.0f}", ha="center", va="bottom", fontsize=7.5)

ax.set_xticks(x + w)
ax.set_xticklabels(specs_to_plot, rotation=15, ha="right")
ax.set_title("Hardware Specification Comparison", fontweight="bold", pad=12)
ax.legend()
plt.tight_layout()
savefig("specs", "02_column_spec_comparison.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 3 — Line Chart: Sentiment Score Distribution ───────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 3: Line — Sentiment Score Distribution")
bins = np.linspace(0, 1, 21)
fig, ax = plt.subplots(figsize=(9, 5))
for phone in PHONES:
    sub = sent_filtered[sent_filtered["phone"] == phone]["sentiment_score"].dropna()
    counts, edges = np.histogram(sub, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    ax.plot(centres, counts, "-o", color=COLORS[phone], label=phone, lw=2, ms=4)

ax.set_xlabel("Sentiment Score (0 = negative, 1 = positive)")
ax.set_ylabel("Comment Count")
ax.set_title("Sentiment Score Distribution by Phone", fontweight="bold", pad=12)
ax.legend()
plt.tight_layout()
savefig("sentiment", "03_line_sentiment_score_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 4 — Histogram: Score Distribution per phone ────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 4: Histogram — Sentiment Score per Phone")
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, phone in zip(axes, PHONES):
    sub = sent_filtered[sent_filtered["phone"] == phone]["sentiment_score"].dropna()
    ax.hist(sub, bins=20, color=COLORS[phone], alpha=0.82, edgecolor="white")
    ax.set_title(phone, fontweight="bold")
    ax.set_xlabel("Sentiment Score")
    med = sub.median()
    ax.axvline(med, color="black", lw=1.5, ls="--", label=f"Median {med:.2f}")
    ax.legend(fontsize=8)
axes[0].set_ylabel("Count")
fig.suptitle("Sentiment Score Histogram (per phone)", fontweight="bold", y=1.02)
plt.tight_layout()
savefig("sentiment", "04_histogram_sentiment_scores.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 5 — KPI Scorecard ───────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 5: KPI — Scorecard")
kpi_rows = [
    ("Positive Sentiment",  [f"{sentiment[p]['positive_pct']:.0f}%"  for p in PHONES]),
    ("Price (EUR)",         [f"€{spec_data['Price (EUR)'][p]}"        for p in PHONES]),
    ("Battery (mAh)",       [f"{spec_data['Battery (mAh)'][p]:,}"    for p in PHONES]),
    ("AnTuTu Score",        [f"{spec_data['AnTuTu (v10)'][p]:,}"      for p in PHONES]),
    ("Camera (MP)",         [f"{spec_data['Main Camera (MP)'][p]} MP" for p in PHONES]),
    ("Battery Life",        [f"{spec_data['Battery Life (h)'][p]} h"  for p in PHONES]),
    ("Software Support",    [f"{sw_years[p]} yrs"                     for p in PHONES]),
    ("IP Rating",           ["IP67", "IP68", "IP67"]),
    ("Weight (g)",          [f"{spec_data['Weight (g)'][p]} g"        for p in PHONES]),
    ("Screen PPI",          [f"{spec_data['PPI'][p]} ppi"             for p in PHONES]),
]

fig, ax = plt.subplots(figsize=(11, 6))
ax.axis("off")
col_labels = ["KPI"] + PHONES
table_data = [col_labels] + [[row[0]] + row[1] for row in kpi_rows]

tbl = ax.table(
    cellText=table_data[1:],
    colLabels=table_data[0],
    loc="center",
    cellLoc="center",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.4, 2.0)

for j, phone in enumerate(PHONES, start=1):
    tbl[0, j].set_facecolor(COLORS[phone])
    tbl[0, j].set_text_props(color="white", fontweight="bold")

for i in range(len(kpi_rows)):
    tbl[i+1, 0].set_facecolor("#f0f0f0")
    tbl[i+1, 0].set_text_props(fontweight="bold")

ax.set_title("Key Performance Indicators — Side-by-Side", fontweight="bold",
             fontsize=13, pad=16, y=0.98)
plt.tight_layout()
savefig("summary", "05_kpi_scorecard.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 6 — Treemap: Aspect Mention Volume ──────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 6: Treemap — Aspect Mention Volume")
try:
    import squarify
    HAS_SQUARIFY = True
except ImportError:
    HAS_SQUARIFY = False

aspect_labels = {
    "ergonomics": "Ergonomics", "display": "Display", "materials": "Materials",
    "size_weight": "Size & Weight", "premium_feel": "Premium Feel", "camera_design": "Camera Design"
}

def aspect_counts(phone):
    sub = absa[absa["phone_final"] == phone]
    return sub.groupby("aspect")["sentiment_label"].count()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, phone in zip(axes, PHONES):
    counts = aspect_counts(phone).reindex(ASPECTS, fill_value=0)
    labels = [f"{aspect_labels.get(a, a)}\n{v}" for a, v in counts.items() if v > 0]
    sizes  = [v for v in counts if v > 0]
    if not sizes:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_title(phone, fontweight="bold")
        continue
    cmap = plt.cm.Blues if phone == "Samsung A55" else (plt.cm.Greens if phone == "Pixel 8a" else plt.cm.Purples)
    colours = [cmap(0.3 + 0.5 * s / max(sizes)) for s in sizes]
    if HAS_SQUARIFY:
        squarify.plot(sizes=sizes, label=labels, color=colours, alpha=0.85, ax=ax,
                      text_kwargs={"fontsize": 8})
    else:
        ax.bar(range(len(sizes)), sizes, color=colours)
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([aspect_labels.get(a, a) for a in counts.index[counts > 0]],
                           rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Mentions")
    ax.set_title(phone, fontweight="bold", pad=8)
    ax.axis("off") if HAS_SQUARIFY else None

fig.suptitle("Aspect Mention Volume (Treemap)", fontweight="bold", fontsize=13)
plt.tight_layout()
savefig("aspects", "06_treemap_aspect_mentions.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 7 — Pareto: Negative Feedback Drivers ───────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 7: Pareto — Negative Feedback Drivers")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, phone in zip(axes, PHONES):
    sub = absa[(absa["phone_final"] == phone) & (absa["sentiment_label"] == "negative")]
    counts = sub.groupby("aspect").size().sort_values(ascending=False)
    if counts.empty:
        ax.text(0.5, 0.5, "No negative data", ha="center", va="center")
        ax.set_title(phone, fontweight="bold")
        continue
    cumulative = counts.cumsum() / counts.sum() * 100
    xpos = range(len(counts))
    ax.bar(xpos, counts.values, color=COLORS[phone], alpha=0.8, zorder=2)
    ax2 = ax.twinx()
    ax2.plot(xpos, cumulative.values, "ko-", lw=1.5, ms=5, zorder=3)
    ax2.axhline(80, color="red", lw=1, ls="--", alpha=0.6)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Cumulative %", fontsize=8)
    ax.set_xticks(list(xpos))
    ax.set_xticklabels([aspect_labels.get(a, a) for a in counts.index],
                       rotation=30, ha="right", fontsize=8)
    ax.set_title(phone, fontweight="bold")
    ax.set_ylabel("Negative Mentions")
    ax.spines["top"].set_visible(False)

fig.suptitle("Pareto — Negative Feedback Drivers", fontweight="bold", fontsize=13)
plt.tight_layout()
savefig("aspects", "07_pareto_negative_drivers.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 8 — Radar Chart: Multi-Dimension Spec ───────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 8: Radar — Multi-Dimension Spec")

radar_metrics = ["Sentiment %", "Value Score", "Battery Score", "Performance", "Camera MP", "Battery Life"]

def normalise(vals):
    mn, mx = min(vals), max(vals)
    if mx == mn:
        return [0.5] * len(vals)
    return [(v - mn) / (mx - mn) for v in vals]

raw_radar = {
    "Sentiment %":   [sentiment[p]["positive_pct"] for p in PHONES],
    "Value Score":   [100 - spec_data["Price (EUR)"][p] / 10 for p in PHONES],
    "Battery Score": [spec_data["Battery (mAh)"][p] for p in PHONES],
    "Performance":   [spec_data["AnTuTu (v10)"][p] for p in PHONES],
    "Camera MP":     [spec_data["Main Camera (MP)"][p] for p in PHONES],
    "Battery Life":  [spec_data["Battery Life (h)"][p] for p in PHONES],
}

norm_radar = {k: normalise(v) for k, v in raw_radar.items()}
N = len(radar_metrics)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
for i, phone in enumerate(PHONES):
    vals = [norm_radar[m][i] for m in radar_metrics] + [norm_radar[radar_metrics[0]][i]]
    ax.plot(angles, vals, "-o", color=COLORS[phone], lw=2, label=phone, ms=5)
    ax.fill(angles, vals, color=COLORS[phone], alpha=0.12)

ax.set_thetagrids(np.degrees(angles[:-1]), radar_metrics, fontsize=9)
ax.set_ylim(0, 1)
ax.set_title("Multi-Dimension Comparison Radar\n(normalised to 0–1)", fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15))
plt.tight_layout()
savefig("specs", "08_radar_multidimension.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 9 — Funnel: Sentiment Funnel ────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 9: Funnel — Sentiment Funnel")
fig, axes = plt.subplots(1, 3, figsize=(14, 6))
stages = ["Total\nComments", "Positive", "Neutral", "Negative"]

for ax, phone in zip(axes, PHONES):
    sub = sent_filtered[sent_filtered["phone"] == phone]
    total = len(sub)
    pos   = (sub["sentiment_label"] == "positive").sum()
    neu   = (sub["sentiment_label"] == "neutral").sum()
    neg   = (sub["sentiment_label"] == "negative").sum()
    counts = [total, pos, neu, neg]
    max_c = max(counts) or 1
    widths = [c / max_c for c in counts]

    funnel_colors = [COLORS[phone], "#27ae60", "#f39c12", "#e74c3c"]
    for j, (w, c, lbl) in enumerate(zip(widths, counts, stages)):
        bar_w = w * 0.8
        ax.barh(j, bar_w, left=(1 - bar_w) / 2, height=0.6,
                color=funnel_colors[j], alpha=0.85)
        ax.text(0.5, j, f"{lbl}  {c:,}", ha="center", va="center",
                fontsize=9, fontweight="bold", color="white")

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(stages) - 0.5)
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(phone, fontweight="bold", pad=10)

fig.suptitle("Sentiment Funnel — Total → Positive → Neutral → Negative",
             fontweight="bold", fontsize=13)
plt.tight_layout()
savefig("sentiment", "09_funnel_sentiment.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 10 — Waterfall: Price vs Value ──────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 10: Waterfall — Price vs Perceived Value")

def waterfall_chart(ax, phone):
    price = spec_data["Price (EUR)"][phone]
    running = price
    components = [
        ("Base Price",         price,   True),
        ("Sentiment Bonus",    +sentiment[phone]["positive_pct"] / 10, False),
        ("Battery Bonus",      +(spec_data["Battery (mAh)"][phone] - 4400) / 100, False),
        ("Performance Bonus",  +(spec_data["AnTuTu (v10)"][phone] - 800000) / 30000, False),
        ("Weight Penalty",     -(spec_data["Weight (g)"][phone] - 185) / 5, False),
        ("Value Score",        None, None),
    ]
    bottom = 0
    x = 0
    positions = []
    for label, delta, is_base in components[:-1]:
        color = COLORS[phone] if is_base else ("#2ecc71" if delta >= 0 else "#e74c3c")
        ax.bar(x, abs(delta), bottom=bottom if delta >= 0 else bottom + delta,
               color=color, alpha=0.85, width=0.6)
        ax.text(x, (bottom + delta) if delta >= 0 else bottom,
                f"{delta:+.1f}", ha="center", va="bottom" if delta >= 0 else "top",
                fontsize=8)
        positions.append((x, label))
        bottom += delta
        x += 1
    # Final bar
    ax.bar(x, bottom, color=COLORS[phone], alpha=0.6, width=0.6, hatch="//")
    ax.text(x, bottom, f"{bottom:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    positions.append((x, "Value\nScore"))

    ax.set_xticks([p[0] for p in positions])
    ax.set_xticklabels([p[1] for p in positions], rotation=20, ha="right", fontsize=8)
    ax.set_title(phone, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("EUR / Score Units")

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
for ax, phone in zip(axes, PHONES):
    waterfall_chart(ax, phone)
fig.suptitle("Waterfall — Price vs Derived Value Score", fontweight="bold", fontsize=13)
plt.tight_layout()
savefig("value", "10_waterfall_price_vs_value.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 11 — Stacked Bar: Aspect Sentiment Breakdown ────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 11: Stacked Bar — Aspect Sentiment")

def aspect_sentiment_matrix(phone):
    sub = absa[absa["phone_final"] == phone]
    mat = sub.groupby(["aspect", "sentiment_label"]).size().unstack(fill_value=0)
    for col in ["positive", "neutral", "negative"]:
        if col not in mat.columns:
            mat[col] = 0
    return mat.reindex(ASPECTS, fill_value=0)

fig, ax = plt.subplots(figsize=(13, 5))
bar_w = 0.22
x = np.arange(len(ASPECTS))
sent_colors = {"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c"}

for i, phone in enumerate(PHONES):
    mat = aspect_sentiment_matrix(phone)
    bottom = np.zeros(len(ASPECTS))
    for stype in ["positive", "neutral", "negative"]:
        vals = mat[stype].values.astype(float)
        ax.bar(x + i * bar_w, vals, bar_w, bottom=bottom,
               color=sent_colors[stype], alpha=0.85,
               label=stype if i == 0 else "")
        bottom += vals

ax.set_xticks(x + bar_w)
ax.set_xticklabels([aspect_labels.get(a, a) for a in ASPECTS], rotation=15, ha="right")
ax.set_title("Stacked Aspect Sentiment — Positive / Neutral / Negative", fontweight="bold", pad=12)
ax.set_ylabel("Mention Count")

phone_patches = [mpatches.Patch(color=COLORS[p], label=p) for p in PHONES]
sent_patches  = [mpatches.Patch(color=c, label=s.capitalize()) for s, c in sent_colors.items()]
legend1 = ax.legend(handles=phone_patches, loc="upper left",  title="Phone")
ax.add_artist(legend1)
ax.legend(handles=sent_patches,  loc="upper right", title="Sentiment")
plt.tight_layout()
savefig("aspects", "11_stacked_bar_aspect_sentiment.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 12 — Scatter Plot: Price vs Sentiment ───────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 12: Scatter — Price vs Sentiment")
fig, ax = plt.subplots(figsize=(7, 5))
for phone in PHONES:
    ax.scatter(spec_data["Price (EUR)"][phone],
               sentiment[phone]["positive_pct"],
               s=200, color=COLORS[phone], label=phone, zorder=5, edgecolors="white", lw=1.5)
    ax.annotate(phone,
                (spec_data["Price (EUR)"][phone], sentiment[phone]["positive_pct"]),
                textcoords="offset points", xytext=(8, 4), fontsize=9)

ax.set_xlabel("Price (EUR)", fontsize=11)
ax.set_ylabel("Positive Sentiment %", fontsize=11)
ax.set_title("Price vs Positive Sentiment", fontweight="bold", pad=12)
ax.legend()
plt.tight_layout()
savefig("value", "12_scatter_price_vs_sentiment.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 13 — Bubble Chart: Mentions × Sentiment × Score ────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 13: Bubble — Mentions × Sentiment × Score")
fig, ax = plt.subplots(figsize=(10, 6))
for phone in PHONES:
    mat = aspect_sentiment_matrix(phone)
    for asp in ASPECTS:
        total = mat.loc[asp].sum() if asp in mat.index else 0
        if total == 0:
            continue
        pos_pct = mat.loc[asp, "positive"] / total * 100 if asp in mat.index else 0
        sub_scores = absa[(absa["phone_final"] == phone) & (absa["aspect"] == asp)]["sentiment_score"]
        avg_score = sub_scores.mean() if len(sub_scores) > 0 else 0.5
        ax.scatter(aspect_labels.get(asp, asp), pos_pct,
                   s=total * 8, color=COLORS[phone], alpha=0.65,
                   edgecolors=COLORS[phone], lw=1.5, zorder=5)

phone_patches = [mpatches.Patch(color=COLORS[p], label=p) for p in PHONES]
ax.legend(handles=phone_patches, title="Phone")
ax.set_ylabel("Positive Sentiment %")
ax.set_title("Bubble Chart — Aspect Mentions × Positive Sentiment\n(bubble size = total mentions)",
             fontweight="bold", pad=12)
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
savefig("aspects", "13_bubble_mentions_sentiment.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 14 — Sankey: Brand → Aspect → Sentiment ────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 14: Sankey — Brand → Aspect → Sentiment")

# Sankey via matplotlib patches (no external lib required)
def draw_sankey(ax, flows, nodes_left, nodes_mid, nodes_right, colors_left, colors_mid, colors_right):
    """Minimal Sankey using filled polygons."""
    import matplotlib.patches as pat

    def calc_positions(nodes, total_flows):
        pos = {}
        y = 0
        for n in nodes:
            h = total_flows.get(n, 0)
            pos[n] = y
            y += h + 0.05 * max(total_flows.values()) if total_flows else 1
        return pos

    all_left_flows  = {n: sum(v for (a, b, c, v) in flows if a == n) for n in nodes_left}
    all_mid_flows   = {n: sum(v for (a, b, c, v) in flows if b == n) for n in nodes_mid}
    all_right_flows = {n: sum(v for (a, b, c, v) in flows if c == n) for n in nodes_right}

    pos_left  = calc_positions(nodes_left,  all_left_flows)
    pos_mid   = calc_positions(nodes_mid,   all_mid_flows)
    pos_right = calc_positions(nodes_right, all_right_flows)

    used_left  = {n: 0 for n in nodes_left}
    used_mid   = {n: 0 for n in nodes_mid}
    used_right = {n: 0 for n in nodes_right}

    for (nl, nm, nr, val) in flows:
        if val == 0:
            continue
        xl, xm, xr = 0, 1, 2
        yl = pos_left[nl]  + used_left[nl]
        ym = pos_mid[nm]   + used_mid[nm]
        yr = pos_right[nr] + used_right[nr]
        used_left[nl]  += val
        used_mid[nm]   += val
        used_right[nr] += val

        # Left→Mid ribbon
        verts = [
            (xl + 0.02, yl), (xl + 0.02, yl + val),
            (xm - 0.02, ym + val), (xm - 0.02, ym),
        ]
        poly = plt.Polygon(verts, closed=True, facecolor=colors_left.get(nl, "#ccc"),
                           alpha=0.35, edgecolor="none")
        ax.add_patch(poly)
        # Mid→Right ribbon
        verts2 = [
            (xm + 0.02, ym), (xm + 0.02, ym + val),
            (xr - 0.02, yr + val), (xr - 0.02, yr),
        ]
        poly2 = plt.Polygon(verts2, closed=True, facecolor=colors_right.get(nr, "#ccc"),
                            alpha=0.35, edgecolor="none")
        ax.add_patch(poly2)

    # Draw node bars
    for n in nodes_left:
        h = all_left_flows.get(n, 0)
        ax.add_patch(plt.Rectangle((0, pos_left[n]), 0.02, h,
                                   facecolor=colors_left.get(n, "#aaa"), lw=0))
        ax.text(-0.04, pos_left[n] + h/2, n, ha="right", va="center", fontsize=8)
    for n in nodes_mid:
        h = all_mid_flows.get(n, 0)
        ax.add_patch(plt.Rectangle((1 - 0.01, pos_mid[n]), 0.02, h,
                                   facecolor=colors_mid.get(n, "#aaa"), lw=0))
        ax.text(1, pos_mid[n] + h/2, n, ha="center", va="center", fontsize=7,
                color="white", fontweight="bold")
    for n in nodes_right:
        h = all_right_flows.get(n, 0)
        ax.add_patch(plt.Rectangle((2 - 0.02, pos_right[n]), 0.02, h,
                                   facecolor=colors_right.get(n, "#aaa"), lw=0))
        ax.text(2.04, pos_right[n] + h/2, n, ha="left", va="center", fontsize=8)


flows = []
for phone in PHONES:
    for asp in ASPECTS:
        mat = aspect_sentiment_matrix(phone)
        for stype in ["positive", "neutral", "negative"]:
            val = int(mat.loc[asp, stype]) if asp in mat.index else 0
            if val > 0:
                flows.append((phone, aspect_labels.get(asp, asp), stype.capitalize(), val))

sent_node_colors = {"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"}
aspect_node_colors = {v: "#7f8c8d" for v in aspect_labels.values()}

fig, ax = plt.subplots(figsize=(13, 8))
ax.set_xlim(-0.5, 2.6)
max_total = max((sum(v for _, _, _, v in flows if p in (_, _, _)) for p in PHONES), default=1)
ax.set_ylim(-1, max_total * 1.3)
ax.axis("off")

draw_sankey(ax, flows, PHONES,
            list(aspect_labels.values()), ["Positive", "Neutral", "Negative"],
            COLORS, aspect_node_colors, sent_node_colors)

ax.set_title("Sankey — Brand → Design Aspect → Sentiment", fontweight="bold", fontsize=13, pad=12)
plt.tight_layout()
savefig("aspects", "14_sankey_brand_aspect_sentiment.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 15 — Area Chart: Cumulative Sentiment by Aspect ────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 15: Area — Positive Sentiment by Aspect")
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(ASPECTS))
x_labels = [aspect_labels[a] for a in ASPECTS]

for phone in PHONES:
    mat = aspect_sentiment_matrix(phone)
    pos_pcts = []
    for asp in ASPECTS:
        total = mat.loc[asp].sum() if asp in mat.index else 0
        pct   = mat.loc[asp, "positive"] / total * 100 if total > 0 else 0
        pos_pcts.append(pct)
    ax.plot(x, pos_pcts, "-o", color=COLORS[phone], lw=2, label=phone, ms=5)
    ax.fill_between(x, pos_pcts, alpha=0.15, color=COLORS[phone])

ax.set_xticks(x)
ax.set_xticklabels(x_labels, rotation=15, ha="right")
ax.set_ylabel("Positive Sentiment %")
ax.set_ylim(0, 110)
ax.set_title("Area Chart — Positive Sentiment % by Design Aspect", fontweight="bold", pad=12)
ax.legend()
plt.tight_layout()
savefig("aspects", "15_area_positive_sentiment_by_aspect.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 16 — Step Chart: Battery / Charging Steps ──────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 16: Step — Battery Charging Curve")
# Approximate charging curves from spec data
charging_data = {
    # (minutes, % charged) — derived from datasheet text
    "Samsung A55": [(0, 0), (15, 32), (30, 60), (75, 100)],
    "Pixel 8":     [(0, 0), (15, 29), (30, 55), (60, 83),  (85, 100)],
    "Pixel 8a":    [(0, 0), (20, 30), (40, 55), (60, 75),  (90, 100)],
}

fig, ax = plt.subplots(figsize=(9, 5))
for phone in PHONES:
    pts = charging_data[phone]
    times = [p[0] for p in pts]
    pcts  = [p[1] for p in pts]
    ax.step(times, pcts, where="post", color=COLORS[phone], lw=2.5, label=phone)
    ax.plot(times, pcts, "o", color=COLORS[phone], ms=6)

ax.set_xlabel("Time (minutes)")
ax.set_ylabel("Battery %")
ax.set_title("Step Chart — Wired Charging Curve (from specs)", fontweight="bold", pad=12)
ax.set_ylim(0, 115)
ax.legend()
ax.axhline(80, color="grey", lw=1, ls="--", alpha=0.5, label="80% mark")
plt.tight_layout()
savefig("performance", "16_step_charging_curve.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 17 — Candlestick: Sentiment Score Spread ────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 17: Candlestick — Sentiment Score Spread")
fig, ax = plt.subplots(figsize=(8, 5))

for i, phone in enumerate(PHONES):
    scores = sent_filtered[sent_filtered["phone"] == phone]["sentiment_score"].dropna()
    if scores.empty:
        continue
    q1, q3   = scores.quantile(0.25), scores.quantile(0.75)
    med      = scores.median()
    low, high = scores.min(), scores.max()
    color = COLORS[phone]

    # Wick
    ax.plot([i, i], [low, high], color=color, lw=1.5, zorder=2)
    # Box
    ax.bar(i, q3 - q1, bottom=q1, width=0.4, color=color, alpha=0.75,
           edgecolor=color, zorder=3)
    # Median line
    ax.plot([i - 0.2, i + 0.2], [med, med], color="white", lw=2.5, zorder=4)
    ax.text(i, high + 0.01, f"Md {med:.2f}", ha="center", fontsize=8)

ax.set_xticks(range(len(PHONES)))
ax.set_xticklabels(PHONES)
ax.set_ylabel("Sentiment Score")
ax.set_ylim(0, 1.1)
ax.set_title("Candlestick — Sentiment Score Spread\n(box=IQR, wick=min/max, line=median)",
             fontweight="bold", pad=12)
plt.tight_layout()
savefig("sentiment", "17_candlestick_sentiment_spread.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 18 — Sparklines: Mini KPI Trendlines ───────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 18: Sparkline — KPI Trendlines")

sparkline_metrics = {
    "Price (EUR)":       [spec_data["Price (EUR)"][p]       for p in PHONES],
    "Battery (mAh)":     [spec_data["Battery (mAh)"][p]     for p in PHONES],
    "AnTuTu (v10)":      [spec_data["AnTuTu (v10)"][p]      for p in PHONES],
    "Sentiment %":       [sentiment[p]["positive_pct"]       for p in PHONES],
    "Battery Life (h)":  [spec_data["Battery Life (h)"][p]  for p in PHONES],
    "Selfie Cam (MP)":   [spec_data["Selfie Camera (MP)"][p] for p in PHONES],
}

n_metrics = len(sparkline_metrics)
fig, axes = plt.subplots(n_metrics, 1, figsize=(8, n_metrics * 1.1))
fig.subplots_adjust(hspace=0.1)

for ax, (metric, vals) in zip(axes, sparkline_metrics.items()):
    ax.plot(PHONES, vals, "-o", color="#2c3e50", lw=1.5, ms=5)
    for j, (phone, v) in enumerate(zip(PHONES, vals)):
        ax.plot(j, v, "o", color=COLORS[phone], ms=8, zorder=5)
    ax.set_ylabel(metric, fontsize=7.5, rotation=0, labelpad=90, va="center")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{x:,.0f}"))
    ax.set_xlim(-0.3, 2.3)
    mn, mx = min(vals), max(vals)
    pad = (mx - mn) * 0.3 if mx != mn else 1
    ax.set_ylim(mn - pad, mx + pad)

axes[-1].set_xticks(range(len(PHONES)))
axes[-1].set_xticklabels(PHONES, fontsize=9)
fig.suptitle("Sparkline — Key Metric Comparison", fontweight="bold", fontsize=12, y=1.01)
plt.tight_layout()
savefig("summary", "18_sparkline_kpi.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 19 — Stacked Area: Aspect Sentiment Composition ────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 19: Stacked Area — Sentiment Composition per Aspect")
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

sent_order = ["positive", "neutral", "negative"]
sent_cols_area = {"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c"}

for ax, phone in zip(axes, PHONES):
    mat = aspect_sentiment_matrix(phone)
    totals = mat.sum(axis=1).replace(0, 1)
    pcts   = mat.div(totals, axis=0) * 100

    bottom = np.zeros(len(ASPECTS))
    for stype in sent_order:
        vals = pcts[stype].values if stype in pcts.columns else np.zeros(len(ASPECTS))
        ax.fill_between(range(len(ASPECTS)), bottom, bottom + vals,
                        color=sent_cols_area[stype], alpha=0.8, label=stype.capitalize())
        ax.plot(range(len(ASPECTS)), bottom + vals, color="white", lw=0.5)
        bottom += vals

    ax.set_xticks(range(len(ASPECTS)))
    ax.set_xticklabels([aspect_labels[a] for a in ASPECTS], rotation=25, ha="right", fontsize=8)
    ax.set_title(phone, fontweight="bold")
    ax.set_ylim(0, 100)

axes[0].set_ylabel("% of Mentions")
handles = [mpatches.Patch(color=sent_cols_area[s], label=s.capitalize()) for s in sent_order]
axes[-1].legend(handles=handles, loc="lower right", fontsize=8)
fig.suptitle("Stacked Area — Sentiment Composition by Aspect", fontweight="bold", fontsize=13)
plt.tight_layout()
savefig("aspects", "19_stacked_area_sentiment_composition.png")

# ══════════════════════════════════════════════════════════════════════════════
# ── CHART 20 — Column Chart: Price vs Performance Value ───────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("Chart 20: Column — Price vs Performance Value (AnTuTu per EUR)")
fig, ax = plt.subplots(figsize=(8, 5))

value_scores = {p: spec_data["AnTuTu (v10)"][p] / spec_data["Price (EUR)"][p] for p in PHONES}
bars = ax.bar(PHONES, [value_scores[p] for p in PHONES],
              color=CLIST, alpha=0.88, width=0.5)

for bar, phone in zip(bars, PHONES):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 50,
            f"{h:,.0f}\n(pts/€)", ha="center", fontsize=9, fontweight="bold")

ax.set_ylabel("AnTuTu Score per EUR")
ax.set_title("Performance Value — AnTuTu Points per Euro", fontweight="bold", pad=12)
ax.set_ylim(0, max(value_scores.values()) * 1.2)
plt.tight_layout()
savefig("value", "20_column_performance_per_euro.png")

# ══════════════════════════════════════════════════════════════════════════════
print("\nAll charts generated successfully.")
print(f"Output folder: {DATA}")
for folder, path in DIRS.items():
    files = [f for f in os.listdir(path) if f.endswith(".png")]
    print(f"  {os.path.basename(path)}/  — {len(files)} chart(s)")

#!/usr/bin/env python3
"""
process_comments.py — Smartphone Design NLP Pipeline
=====================================================
Steps:
  1. Load & clean comments_raw_*.csv + join video metadata
  2. HuggingFace sentiment scoring (cardiffnlp/twitter-roberta-base-sentiment-latest)
  3. Aspect-Based Sentiment Analysis (ABSA) using keyword mapping
  4. Competitor benchmarking matrix (Samsung vs Pixel vs OnePlus)
  5. BERTopic topic modelling (optional: pass --topics flag)
  6. Auto-write lessons_learned.txt

Outputs in processed_data/:
  comments_cleaned.csv
  comments_sentiment.csv
  comments_absa.csv
  design_positive.csv
  design_negative.csv
  benchmarking_matrix.csv
  topics.csv              (only with --topics)
  lessons_learned.txt

Usage:
  python process_comments.py
  python process_comments.py --topics          # also run BERTopic
  python process_comments.py --fast            # use 2-class distilbert instead
"""

import re
import sys
import glob
import html
import datetime
import argparse
import os

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
YT_DIR = ROOT / "youtube_data"
OUT_DIR = ROOT / "processed_data"
OUT_DIR.mkdir(exist_ok=True)

LESSONS_PATH = OUT_DIR / "lessons_learned.txt"

# ---------------------------------------------------------------------------
# Aspect feature dictionary
# ---------------------------------------------------------------------------
FEATURE_DICT = {
    "ergonomics": [
        "hold", "grip", "grips", "slippery", "slips", "one hand", "one-hand",
        "comfortable", "comfort", "uncomfortable", "hand feel", "in hand",
        "handling", "palm", "ergonomic",
    ],
    "camera_design": [
        "camera bump", "camera module", "camera protrusion", "camera hump",
        "camera housing", "lens bump", "sticks out", "protrudes", "protrusion",
        "raised camera", "camera ring",
    ],
    "display": [
        "bezel", "bezels", "border", "borders", "notch", "punch hole",
        "punch-hole", "screen border", "edge display", "curved screen",
        "flat screen", "display size", "screen size",
    ],
    "materials": [
        "plastic", "glass", "gorilla glass", "metal", "aluminium", "aluminum",
        "matte", "glossy", "finish", "texture", "coating", "back panel",
        "fingerprint magnet", "fingerprints",
    ],
    "size_weight": [
        "thin", "thick", "slim", "bulky", "heavy", "light", "lightweight",
        "weight", "large", "small", "compact", "big phone", "too big",
        "pocket", "pocketable",
    ],
    "premium_feel": [
        "premium", "cheap", "cheap feeling", "build quality", "build",
        "quality", "solid", "sturdy", "flimsy", "feels cheap", "feels premium",
        "well built", "well-built", "construction",
    ],
}

# Brand detection patterns (applied to video title + query)
BRAND_PATTERNS = {
    "samsung": re.compile(r"samsung|galaxy a\d+|galaxy a-series", re.I),
    "pixel": re.compile(r"pixel \d+a|pixel \da|google pixel", re.I),
    "oneplus": re.compile(r"oneplus|nord \d|nord ce", re.I),
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)                          # &amp; → &
    text = re.sub(r"http\S+|www\.\S+", " ", text)       # URLs
    text = re.sub(r"[^\x00-\x7F]+", " ", text)          # non-ASCII
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def detect_brand(row) -> str:
    combined = f"{row.get('title', '')} {row.get('query', '')}".lower()
    for brand, pat in BRAND_PATTERNS.items():
        if pat.search(combined):
            return brand
    return "other"


def extract_aspects(text: str) -> list[str]:
    """Return list of matched aspect names for this text."""
    matched = []
    for aspect, keywords in FEATURE_DICT.items():
        for kw in keywords:
            if kw in text:
                matched.append(aspect)
                break
    return matched


def log_lesson(msg: str):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LESSONS_PATH, "a") as f:
        f.write(f"[{ts}] {msg}\n")
    print(f"  [lesson] {msg}")


# ---------------------------------------------------------------------------
# Step 1 — Load & Clean
# ---------------------------------------------------------------------------

def step1_load_clean() -> pd.DataFrame:
    print("\n" + "="*60)
    print("Step 1 — Load & Clean")
    print("="*60)

    # Load all raw comment files
    raw_files = sorted(YT_DIR.glob("comments_raw_*.csv"))
    if not raw_files:
        raise FileNotFoundError(f"No comments_raw_*.csv found in {YT_DIR}")
    print(f"  Found {len(raw_files)} raw comment file(s)")

    df = pd.concat([pd.read_csv(f) for f in raw_files], ignore_index=True)
    print(f"  Total rows before dedup: {len(df):,}")
    df.drop_duplicates(subset="comment_id", inplace=True)
    print(f"  Total rows after dedup:  {len(df):,}")

    # Load video metadata
    vid_files = sorted(YT_DIR.glob("videos_*.csv"))
    if vid_files:
        vdf = pd.concat([pd.read_csv(f) for f in vid_files], ignore_index=True)
        vdf = vdf[["video_id", "title", "query", "channel"]].drop_duplicates("video_id")
        df = df.merge(vdf, on="video_id", how="left")
        print(f"  Merged video metadata for {vdf['video_id'].nunique()} videos")
    else:
        df["title"] = ""
        df["query"] = ""
        df["channel"] = ""
        log_lesson("No videos_*.csv found — brand detection will be limited.")

    # Brand tag
    df["brand"] = df.apply(detect_brand, axis=1)
    brand_counts = df["brand"].value_counts().to_dict()
    print(f"  Brand distribution: {brand_counts}")
    log_lesson(f"Brand distribution in raw comments: {brand_counts}")

    # Clean text
    df["clean_text"] = df["text"].apply(clean_text)
    empty = (df["clean_text"].str.strip() == "").sum()
    if empty:
        log_lesson(f"{empty} comments had empty text after cleaning — these rows are kept but will score neutral.")

    out_path = OUT_DIR / "comments_cleaned.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved → {out_path}  ({len(df):,} rows)")
    return df


# ---------------------------------------------------------------------------
# Step 2 — Sentiment Scoring
# ---------------------------------------------------------------------------

def step2_sentiment(df: pd.DataFrame, fast_mode: bool = False) -> pd.DataFrame:
    print("\n" + "="*60)
    print("Step 2 — HuggingFace Sentiment Scoring")
    print("="*60)

    from transformers import pipeline as hf_pipeline

    if fast_mode:
        model_name = "distilbert-base-uncased-finetuned-sst-2-english"
        label_map = {"POSITIVE": "positive", "NEGATIVE": "negative"}
        print(f"  Using fast 2-class model: {model_name}")
    else:
        model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        label_map = {
            "positive": "positive",
            "negative": "negative",
            "neutral": "neutral",
        }
        print(f"  Using 3-class model: {model_name}")

    print("  Loading model (first run downloads ~500 MB)...")
    classifier = hf_pipeline(
        "sentiment-analysis",
        model=model_name,
        tokenizer=model_name,
        truncation=True,
        max_length=128,
        device=-1,           # CPU; change to 0 for GPU
    )

    texts = df["clean_text"].fillna("").tolist()
    batch_size = 64
    labels, scores = [], []

    for i in tqdm(range(0, len(texts), batch_size), desc="  Scoring"):
        batch = texts[i : i + batch_size]
        # Replace empty strings with a neutral placeholder to avoid tokenizer errors
        batch_safe = [t if t.strip() else "okay" for t in batch]
        results = classifier(batch_safe)
        for r in results:
            raw_label = r["label"].lower()
            labels.append(label_map.get(raw_label, raw_label))
            scores.append(round(r["score"], 4))

    df["sentiment_label"] = labels
    df["sentiment_score"] = scores

    dist = df["sentiment_label"].value_counts().to_dict()
    print(f"  Sentiment distribution: {dist}")
    log_lesson(f"Sentiment distribution: {dist}")

    # Warn if heavily imbalanced
    total = len(df)
    for label, count in dist.items():
        pct = count / total * 100
        if pct > 75:
            log_lesson(f"Class imbalance warning: '{label}' accounts for {pct:.1f}% of comments.")

    out_path = OUT_DIR / "comments_sentiment.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved → {out_path}")
    return df


# ---------------------------------------------------------------------------
# Step 3 — ABSA
# ---------------------------------------------------------------------------

def step3_absa(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "="*60)
    print("Step 3 — Aspect-Based Sentiment Analysis (ABSA)")
    print("="*60)

    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="  Extracting aspects"):
        aspects = extract_aspects(row["clean_text"])
        for aspect in aspects:
            rows.append({
                "comment_id": row["comment_id"],
                "video_id": row["video_id"],
                "brand": row["brand"],
                "aspect": aspect,
                "sentiment_label": row.get("sentiment_label", "neutral"),
                "sentiment_score": row.get("sentiment_score", 0.5),
                "clean_text": row["clean_text"],
                "original_text": row["text"],
                "like_count": row.get("like_count", 0),
            })

    absa_df = pd.DataFrame(rows)
    if absa_df.empty:
        log_lesson("WARNING: ABSA produced 0 rows — check keyword matching against cleaned text.")
        print("  WARNING: No aspects matched. Check FEATURE_DICT keywords.")
        return absa_df

    aspect_counts = absa_df["aspect"].value_counts().to_dict()
    print(f"  ABSA rows: {len(absa_df):,}")
    print(f"  Aspect distribution: {aspect_counts}")
    log_lesson(f"ABSA aspect distribution: {aspect_counts}")

    absa_path = OUT_DIR / "comments_absa.csv"
    absa_df.to_csv(absa_path, index=False)
    print(f"  Saved → {absa_path}")

    # Buckets
    pos_df = absa_df[absa_df["sentiment_label"] == "positive"].copy()
    neg_df = absa_df[absa_df["sentiment_label"] == "negative"].copy()

    pos_path = OUT_DIR / "design_positive.csv"
    neg_path = OUT_DIR / "design_negative.csv"
    pos_df.to_csv(pos_path, index=False)
    neg_df.to_csv(neg_path, index=False)
    print(f"  Saved design_positive.csv ({len(pos_df):,} rows) → {pos_path}")
    print(f"  Saved design_negative.csv ({len(neg_df):,} rows) → {neg_path}")

    return absa_df


# ---------------------------------------------------------------------------
# Step 4 — Benchmarking Matrix
# ---------------------------------------------------------------------------

def step4_benchmarking(absa_df: pd.DataFrame):
    print("\n" + "="*60)
    print("Step 4 — Competitor Benchmarking Matrix")
    print("="*60)

    if absa_df.empty:
        print("  Skipping — no ABSA data.")
        return

    brands = ["samsung", "pixel", "oneplus"]
    aspects = list(FEATURE_DICT.keys())

    records = []
    for brand in brands:
        for aspect in aspects:
            subset = absa_df[(absa_df["brand"] == brand) & (absa_df["aspect"] == aspect)]
            total = len(subset)
            if total == 0:
                records.append({
                    "brand": brand, "aspect": aspect,
                    "total_mentions": 0,
                    "positive_pct": None, "negative_pct": None, "neutral_pct": None,
                    "design_opportunity": "insufficient data",
                })
                continue
            pos_pct = round(len(subset[subset["sentiment_label"] == "positive"]) / total * 100, 1)
            neg_pct = round(len(subset[subset["sentiment_label"] == "negative"]) / total * 100, 1)
            neu_pct = round(100 - pos_pct - neg_pct, 1)
            opportunity = ""
            if pos_pct < 60:
                opportunity = f"Improve {aspect.replace('_', ' ')} on {brand.title()}"
            records.append({
                "brand": brand, "aspect": aspect,
                "total_mentions": total,
                "positive_pct": pos_pct,
                "negative_pct": neg_pct,
                "neutral_pct": neu_pct,
                "design_opportunity": opportunity,
            })

    matrix_df = pd.DataFrame(records)
    matrix_path = OUT_DIR / "benchmarking_matrix.csv"
    matrix_df.to_csv(matrix_path, index=False)
    print(f"  Saved → {matrix_path}  ({len(matrix_df)} rows)")

    # Print a readable summary table
    print("\n  === Positive Sentiment % by Brand × Aspect ===")
    pivot = matrix_df.pivot_table(
        index="aspect", columns="brand", values="positive_pct", aggfunc="first"
    )
    print(pivot.to_string())

    opps = matrix_df[matrix_df["design_opportunity"] != ""]["design_opportunity"].tolist()
    if opps:
        log_lesson(f"Design opportunities flagged: {opps}")
        print(f"\n  Design opportunities: {opps}")


# ---------------------------------------------------------------------------
# Step 5 — BERTopic (optional)
# ---------------------------------------------------------------------------

def step5_bertopic(df: pd.DataFrame):
    print("\n" + "="*60)
    print("Step 5 — BERTopic Topic Modelling")
    print("="*60)

    try:
        from bertopic import BERTopic
        import nltk
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words("english"))
    except ImportError:
        print("  BERTopic not installed. Run: pip install bertopic")
        log_lesson("BERTopic skipped — not installed.")
        return

    docs = df["clean_text"].fillna("").tolist()
    # Remove stopwords for better topic quality
    docs_clean = [
        " ".join(w for w in d.split() if w not in stop_words and len(w) > 2)
        for d in docs
    ]

    print(f"  Fitting BERTopic on {len(docs_clean):,} documents...")
    topic_model = BERTopic(
        language="english",
        nr_topics=15,
        verbose=False,
        calculate_probabilities=False,
    )
    topics, _ = topic_model.fit_transform(docs_clean)
    df = df.copy()
    df["topic_id"] = topics

    topic_info = topic_model.get_topic_info()
    topic_info_path = OUT_DIR / "topic_info.csv"
    topic_info.to_csv(topic_info_path, index=False)

    topics_path = OUT_DIR / "topics.csv"
    df[["comment_id", "brand", "clean_text", "topic_id", "sentiment_label"]].to_csv(
        topics_path, index=False
    )
    print(f"  Saved topic_info.csv and topics.csv")
    print(f"\n  Top topics:")
    print(topic_info[["Topic", "Count", "Name"]].head(12).to_string(index=False))
    log_lesson(f"BERTopic found {len(topic_info)-1} topics (excluding outlier topic -1).")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Smartphone NLP Pipeline")
    parser.add_argument("--topics", action="store_true", help="Run BERTopic topic modelling")
    parser.add_argument("--fast", action="store_true", help="Use 2-class distilbert (faster)")
    args = parser.parse_args()

    log_lesson("="*50)
    log_lesson(f"Pipeline started: {datetime.datetime.now()}")

    df_clean = step1_load_clean()
    df_sent = step2_sentiment(df_clean, fast_mode=args.fast)
    absa_df = step3_absa(df_sent)
    step4_benchmarking(absa_df)

    if args.topics:
        step5_bertopic(df_sent)

    log_lesson(f"Pipeline completed: {datetime.datetime.now()}")

    print("\n" + "="*60)
    print("Pipeline complete. Files in processed_data/:")
    for p in sorted(OUT_DIR.glob("*.csv")):
        size_kb = p.stat().st_size // 1024
        print(f"  {p.name:<40} {size_kb:>6} KB")
    print("="*60)


if __name__ == "__main__":
    main()

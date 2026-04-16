"""
translate_comments.py
=====================
Detects non-English comments in comments_sentiment.csv and translates them
to English using Google Translate (free, via deep-translator).

Adds two new columns:
  detected_lang   — ISO 639-1 language code (e.g. 'ta', 'es', 'fr')
  text_english    — English translation (same as text if already English)

Output: processed_data/comments_sentiment_translated.csv

Run:  python translate_comments.py
"""

import time
import pandas as pd
from pathlib import Path
from langdetect import detect, LangDetectException
from deep_translator import GoogleTranslator

BASE = Path(__file__).parent
IN_CSV  = BASE / "processed_data" / "comments_sentiment.csv"
OUT_CSV = BASE / "processed_data" / "comments_sentiment_translated.csv"

# ── Filter to our 3 phones ──────────────────────────────────────────────────
def assign_phone(row):
    b = str(row["brand"]).lower()
    q = str(row.get("query", "")).lower()
    t = str(row.get("title", "")).lower()
    if b == "samsung":
        return "Samsung A55"
    if b == "pixel":
        if "pixel 8a" in q or "pixel 8a" in t:
            return "Pixel 8a"
        return "Pixel 8"
    return None

print("Loading comments…")
df = pd.read_csv(IN_CSV)
df["phone"] = df.apply(assign_phone, axis=1)
df = df[df["phone"].isin(["Samsung A55", "Pixel 8", "Pixel 8a"])].copy()
df = df[df["text"].str.strip().str.len() > 15].dropna(subset=["text"]).reset_index(drop=True)
print(f"  {len(df):,} comments loaded")

# ── Detect language ──────────────────────────────────────────────────────────
def detect_lang(text):
    try:
        return detect(str(text))
    except LangDetectException:
        return "en"

print("Detecting languages…")
df["detected_lang"] = df["text"].apply(detect_lang)

non_english = df[df["detected_lang"] != "en"]
print(f"  Non-English detected: {len(non_english)} comments")
print(f"  Languages: {non_english['detected_lang'].value_counts().to_dict()}")

# ── Translate non-English ────────────────────────────────────────────────────
translator = GoogleTranslator(source="auto", target="en")

def translate_text(text, lang):
    if lang == "en":
        return text
    try:
        result = translator.translate(str(text)[:4900])  # API limit
        time.sleep(0.05)  # gentle rate limit
        return result if result else text
    except Exception:
        return text

print("\nTranslating non-English comments…")
df["text_english"] = df["text"].copy()

non_eng_idx = df[df["detected_lang"] != "en"].index
total = len(non_eng_idx)
for i, idx in enumerate(non_eng_idx, 1):
    row = df.loc[idx]
    df.at[idx, "text_english"] = translate_text(row["text"], row["detected_lang"])
    if i % 10 == 0 or i == total:
        print(f"  {i}/{total} translated…")

# ── Save ─────────────────────────────────────────────────────────────────────
df.to_csv(OUT_CSV, index=False)
print(f"\nSaved → {OUT_CSV}")
print(f"Columns: {df.columns.tolist()}")

# ── Preview translations ─────────────────────────────────────────────────────
print("\nSample translations:")
samples = df[df["detected_lang"] != "en"][["detected_lang", "text", "text_english"]].head(8)
for _, row in samples.iterrows():
    print(f"  [{row['detected_lang']}] {row['text'][:70]}")
    print(f"       → {row['text_english'][:70]}")
    print()

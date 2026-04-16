"""
annotation_app/app.py
=====================
Flask app for manual sentiment annotation of phone comments.
Run:  python annotation_app/app.py
Then open http://127.0.0.1:5000
"""

import os
import csv
import json
import random
from pathlib import Path
from datetime import datetime

import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE        = Path(__file__).parent.parent
# Prefer translated CSV if available
_translated = BASE / "processed_data" / "comments_sentiment_translated.csv"
_original   = BASE / "processed_data" / "comments_sentiment.csv"
COMMENTS_CSV = _translated if _translated.exists() else _original
RESULTS_CSV  = BASE / "data" / "human_vs_ai_labels.csv"
os.makedirs(BASE / "data", exist_ok=True)

# ── Load & prepare comments ────────────────────────────────────────────────────
def load_comments():
    df = pd.read_csv(COMMENTS_CSV)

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

    df["phone"] = df.apply(assign_phone, axis=1)
    phones = ["Samsung A55", "Pixel 8", "Pixel 8a"]
    df = df[df["phone"].isin(phones)].copy()
    df = df[df["text"].str.strip().str.len() > 15].dropna(subset=["text"])

    # Map AI label → numeric
    label_map = {"positive": 1, "neutral": 0, "negative": -1}
    df["ai_score"] = df["sentiment_label"].map(label_map).fillna(0).astype(int)

    # Add translation columns if present
    if "text_english" not in df.columns:
        df["text_english"] = df["text"]
        df["detected_lang"] = "en"
    else:
        df["text_english"] = df["text_english"].fillna(df["text"])
        df["detected_lang"] = df["detected_lang"].fillna("en")

    # Keep only necessary columns, drop duplicates
    df = df[["comment_id", "phone", "text", "text_english",
             "detected_lang", "sentiment_label", "ai_score"]].drop_duplicates("comment_id")
    return df.reset_index(drop=True)

COMMENTS_DF = load_comments()

# ── Load already-annotated IDs ─────────────────────────────────────────────────
def load_done_ids():
    if not RESULTS_CSV.exists():
        return set()
    try:
        done = pd.read_csv(RESULTS_CSV)
        return set(done["comment_id"].astype(str).tolist())
    except Exception:
        return set()

# ── Flask app ──────────────────────────────────────────────────────────────────
app = Flask(__name__)

@app.route("/")
def index():
    total   = len(COMMENTS_DF)
    done    = len(load_done_ids())
    phones  = ["Samsung A55", "Pixel 8", "Pixel 8a"]
    counts  = {p: int((COMMENTS_DF["phone"] == p).sum()) for p in phones}
    return render_template("index.html",
                           total=total, done=done,
                           phone_counts=json.dumps(counts))


@app.route("/api/next")
def api_next():
    """Return the next un-annotated comment, optionally filtered by phone."""
    phone_filter = request.args.get("phone", "all")
    done_ids     = load_done_ids()

    pool = COMMENTS_DF[~COMMENTS_DF["comment_id"].isin(done_ids)]
    if phone_filter != "all":
        pool = pool[pool["phone"] == phone_filter]

    if pool.empty:
        return jsonify({"done": True})

    row = pool.sample(1).iloc[0]
    lang = str(row.get("detected_lang", "en"))
    return jsonify({
        "done":          False,
        "comment_id":    row["comment_id"],
        "phone":         row["phone"],
        "text":          row["text_english"],        # always show English
        "original_text": row["text"] if lang != "en" else None,
        "detected_lang": lang,
        "ai_label":      row["sentiment_label"],
        "ai_score":      int(row["ai_score"]),
        "remaining":     len(pool),
    })


@app.route("/api/submit", methods=["POST"])
def api_submit():
    """Save one annotation row."""
    data        = request.json
    comment_id  = data["comment_id"]
    user_label  = data["user_label"]       # "positive" | "neutral" | "negative"
    user_score  = {"positive": 1, "neutral": 0, "negative": -1}[user_label]

    # Look up AI score
    row = COMMENTS_DF[COMMENTS_DF["comment_id"] == comment_id]
    if row.empty:
        return jsonify({"ok": False, "error": "unknown comment_id"}), 400

    row = row.iloc[0]
    ai_score = int(row["ai_score"])
    match    = user_score == ai_score

    # Append to CSV
    write_header = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "comment_id", "phone", "text",
                "ai_label", "ai_score",
                "user_label", "user_score",
                "agreement", "annotated_at"
            ])
        writer.writerow([
            comment_id,
            row["phone"],
            row["text"].replace("\n", " "),
            row["sentiment_label"],
            ai_score,
            user_label,
            user_score,
            int(match),
            datetime.utcnow().isoformat(),
        ])

    return jsonify({
        "ok":         True,
        "ai_score":   ai_score,
        "user_score": user_score,
        "match":      match,
    })


@app.route("/api/stats")
def api_stats():
    """Return per-phone agreement statistics from saved CSV."""
    if not RESULTS_CSV.exists():
        return jsonify({"rows": 0})

    df = pd.read_csv(RESULTS_CSV)
    if df.empty:
        return jsonify({"rows": 0})

    overall_agree = round(df["agreement"].mean() * 100, 1)

    by_phone = {}
    for phone, grp in df.groupby("phone"):
        agree_pct = round(grp["agreement"].mean() * 100, 1)
        confusion  = {}
        for ai_lbl, user_lbl, cnt in (
            grp.groupby(["ai_label", "user_label"])
               .size()
               .reset_index(name="n")
               .values
        ):
            confusion.setdefault(ai_lbl, {})[user_lbl] = int(cnt)

        by_phone[phone] = {
            "count":       len(grp),
            "agree_pct":   agree_pct,
            "confusion":   confusion,
            "score_diffs": [int(r["user_score"]) - int(r["ai_score"])
                            for _, r in grp.iterrows()],
        }

    return jsonify({
        "rows":          len(df),
        "overall_agree": overall_agree,
        "by_phone":      by_phone,
    })


@app.route("/api/download")
def api_download():
    if not RESULTS_CSV.exists():
        return "No annotations yet.", 404
    return send_file(str(RESULTS_CSV), as_attachment=True,
                     download_name="human_vs_ai_labels.csv")


@app.route("/compare")
def compare():
    return render_template("compare.html")


if __name__ == "__main__":
    print(f"Loaded {len(COMMENTS_DF):,} comments")
    print(f"Results will be saved to: {RESULTS_CSV}")
    app.run(debug=True, port=5000)

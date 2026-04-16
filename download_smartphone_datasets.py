#!/usr/bin/env python3
"""
Download smartphone-specific datasets from Hugging Face for
Smartphone Ergonomics & Aesthetic Design Analysis project.

Targets:
  1. Weyls/amazonreviews_cellphonesonly_finetuneready_maxprice600  (~2,900 rows, pre-filtered $0-$600)
  2. stephaniestv/Electronics_Product_Review_With_Sentiment         (~100K-1M rows, pre-labeled)
  3. McAuley-Lab/Amazon-Reviews-2023 (Cell Phones, 10K row sample)

Run:
    pip install datasets huggingface_hub pandas pyarrow
    python download_smartphone_datasets.py
"""

import os
import pandas as pd
from datasets import load_dataset

OUTPUT_DIR = "huggingface_datasets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_BRANDS = ["samsung", "pixel", "oneplus", "galaxy", "nord"]

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def save_splits(ds, folder: str, label: str, max_rows_csv: int = 200_000):
    """Save each split of a DatasetDict to CSV (capped) and parquet (full)."""
    os.makedirs(folder, exist_ok=True)
    for split, data in ds.items():
        n = len(data)
        print(f"    [{label}] {split}: {n:,} rows | cols: {data.column_names}")
        # Always save parquet (efficient, lossless)
        parquet_path = os.path.join(folder, f"{split}.parquet")
        data.to_parquet(parquet_path)
        print(f"      -> parquet: {parquet_path}")
        # Save CSV only if manageable size
        if n <= max_rows_csv:
            csv_path = os.path.join(folder, f"{split}.csv")
            data.to_csv(csv_path, index=False)
            print(f"      -> csv:     {csv_path}")
        else:
            print(f"      -> csv skipped (too large: {n:,} rows, use parquet)")


# ---------------------------------------------------------------------------
# Dataset 1: Pre-filtered mid-range phone reviews  ($0–$600, phones only)
# ---------------------------------------------------------------------------

def download_midrange_phones():
    print("\n" + "="*60)
    print("1/3  Weyls — Mid-Range Phone Reviews ($0-$600)")
    print("="*60)
    ds = load_dataset("Weyls/amazonreviews_cellphonesonly_finetuneready_maxprice600")
    folder = os.path.join(OUTPUT_DIR, "midrange_phones_weyls")
    save_splits(ds, folder, "Weyls")

    # Quick brand filter preview
    for split, data in ds.items():
        df = data.to_pandas()
        # Try common text columns
        text_col = next((c for c in ["text", "review", "reviewText", "body", "content"] if c in df.columns), None)
        title_col = next((c for c in ["title", "product_title", "name", "asin_title"] if c in df.columns), None)
        search_col = title_col or text_col
        if search_col:
            pattern = "|".join(TARGET_BRANDS)
            brand_df = df[df[search_col].str.lower().str.contains(pattern, na=False)]
            brand_path = os.path.join(folder, f"{split}_target_brands.csv")
            brand_df.to_csv(brand_path, index=False)
            print(f"    Brand-filtered rows ({pattern}): {len(brand_df):,} -> {brand_path}")
    return True


# ---------------------------------------------------------------------------
# Dataset 2: Electronics reviews with pre-labeled sentiment
# ---------------------------------------------------------------------------

def download_electronics_sentiment():
    print("\n" + "="*60)
    print("2/3  stephaniestv — Electronics Reviews + Sentiment Labels")
    print("="*60)
    ds = load_dataset("stephaniestv/Electronics_Product_Review_With_Sentiment")
    folder = os.path.join(OUTPUT_DIR, "electronics_sentiment_stephaniestv")
    save_splits(ds, folder, "Sentiment", max_rows_csv=150_000)
    return True


# ---------------------------------------------------------------------------
# Dataset 3: McAuley-Lab Amazon Reviews 2023 — Cell Phones (10K sample)
# ---------------------------------------------------------------------------

def download_amazon_reviews_sample(sample_size: int = 10_000):
    """
    McAuley-Lab/Amazon-Reviews-2023 uses a loading script that newer versions
    of `datasets` no longer support. We pull the first parquet shard directly
    via hf_hub_download instead.

    Available parquet directories (confirmed):
      raw_meta_Cell_Phones_and_Accessories/  — product metadata (titles, prices, images)
      benchmark/0core/rating_only/           — rating-only benchmark rows

    For full reviews, download shard file via snapshot_download.
    """
    print("\n" + "="*60)
    print(f"3/3  McAuley-Lab — Amazon Reviews 2023: Cell Phones (direct parquet, first shard)")
    print("="*60)

    from huggingface_hub import hf_hub_download

    folder = os.path.join(OUTPUT_DIR, "amazon_reviews_mcauley_sample")
    os.makedirs(folder, exist_ok=True)

    # Download the first (smallest) meta parquet shard — contains product titles,
    # descriptions, prices, images. Useful for filtering $300-$600 phones.
    shard_file = "raw_meta_Cell_Phones_and_Accessories/full-00000-of-00007.parquet"
    print(f"    Downloading shard: {shard_file}")
    local_path = hf_hub_download(
        repo_id="McAuley-Lab/Amazon-Reviews-2023",
        filename=shard_file,
        repo_type="dataset",
        local_dir=folder,
    )
    print(f"    Downloaded to: {local_path}")

    df = pd.read_parquet(local_path)
    print(f"    Columns: {list(df.columns)}")
    print(f"    Rows: {len(df):,}")

    # Sample and save CSV
    sample = df.head(sample_size)
    csv_path = os.path.join(folder, "meta_sample.csv")
    sample.to_csv(csv_path, index=False)
    print(f"    -> csv (sample {sample_size:,}): {csv_path}")

    # Brand filter on title column
    title_col = next((c for c in ["title", "main_category", "store"] if c in df.columns), None)
    if title_col:
        pattern = "|".join(TARGET_BRANDS)
        brand_df = df[df[title_col].astype(str).str.lower().str.contains(pattern, na=False)]
        brand_path = os.path.join(folder, "meta_target_brands.csv")
        brand_df.to_csv(brand_path, index=False)
        print(f"    Brand-filtered rows: {len(brand_df):,} -> {brand_path}")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Smartphone Dataset Downloader — Hugging Face")
    print("=" * 60)

    results = {}

    try:
        results["midrange_phones"] = download_midrange_phones()
    except Exception as e:
        print(f"  ERROR: {e}")
        results["midrange_phones"] = False

    try:
        results["electronics_sentiment"] = download_electronics_sentiment()
    except Exception as e:
        print(f"  ERROR: {e}")
        results["electronics_sentiment"] = False

    try:
        results["amazon_reviews_sample"] = download_amazon_reviews_sample(10_000)
    except Exception as e:
        print(f"  ERROR (try 'raw_review_Cell_Phones_&_Accessories' config name): {e}")
        results["amazon_reviews_sample"] = False

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for name, ok in results.items():
        status = "✓" if ok else "✗"
        print(f"  {status}  {name}")

    print(f"\nAll files saved under: {os.path.abspath(OUTPUT_DIR)}/")


if __name__ == "__main__":
    main()

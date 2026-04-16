# 📱 Smartphone Ergonomics & Aesthetic Design Analysis - Dataset Research

## Project Overview
- **Product Focus**: Mid-range smartphones ($300–$600 segment)
- **Analysis Goals**: 
  - Text analytics for pain points and feature requests
  - Image processing for design comparison
  - Benchmarking: Samsung A-series vs. Google Pixel A vs. OnePlus Nord

---

## 🏆 Top 3 Recommended Datasets

### 1. McAuley-Lab/Amazon-Reviews-2023
- **Downloads**: 35,870
- **Size**: 10B+ reviews
- **Why it's perfect**:
  - Largest Amazon review dataset available
  - Contains product metadata (titles, descriptions, images)
  - Includes Cell Phones & Accessories category
  - Raw review text perfect for sentiment analysis
  - Can filter by price range ($300-$600)
- **Use Cases**:
  - Identify pain points: "hard to hold", "slippery", "camera bump"
  - Cluster feature requests: battery life, screen size, weight
  - Sentiment analysis for brand comparison

```python
from datasets import load_dataset
dataset = load_dataset("McAuley-Lab/Amazon-Reviews-2023", "raw_review_Cell_Phones_&_Accessories")
```

---

### 2. stephaniestv/Electronics_Product_Review_With_Sentiment
- **Downloads**: 653
- **Size**: 100K - 1M reviews
- **Why it's useful**:
  - Pre-labeled sentiment analysis
  - Focused on electronics products
  - Ready for text classification tasks
  - CSV format for easy processing
- **Use Cases**:
  - Quick start for sentiment analysis
  - Training classification models
  - Benchmark sentiment approaches

```python
from datasets import load_dataset
dataset = load_dataset("stephaniestv/Electronics_Product_Review_With_Sentiment")
```

---

### 3. Weyls/amazonreviews_cellphonesonly_finetuneready_maxprice600
- **Downloads**: 19
- **Size**: ~2,900 reviews
- **Why it's perfect**:
  - **Already filtered for cellphones only**
  - **Price capped at $600** (matches your mid-range focus!)
  - Fine-tuning ready format
  - Perfect for Samsung A-series, Pixel A, OnePlus Nord analysis
- **Use Cases**:
  - Direct analysis of mid-range phone reviews
  - Fine-tuning language models
  - Brand comparison analysis

```python
from datasets import load_dataset
dataset = load_dataset("Weyls/amazonreviews_cellphonesonly_finetuneready_maxprice600")
```

---

## 📊 Additional Useful Datasets

### For Product Images:
- **ashraq/fashion-product-images-small** (1,288 downloads)
  - Product images with metadata
  - Can adapt methodology for phone images

### For Multilingual Analysis:
- **defunct-datasets/amazon_reviews_multi** (2,269 downloads)
  - Reviews in 6 languages
  - Good for global market analysis

---

## 🔧 Implementation Strategy

### Phase 1: Text Analytics
1. Download McAuley-Lab/Amazon-Reviews-2023 (Cell Phones category)
2. Filter for mid-range smartphones ($300-$600)
3. Extract pain points using NLP:
   - Keyword extraction: "heavy", "slippery", "bezel", "camera bump"
   - Topic modeling for feature clusters
   - Sentiment analysis by brand

### Phase 2: Competitive Benchmarking
1. Use Weyls dataset for focused mid-range analysis
2. Compare Samsung A-series vs Pixel A vs OnePlus Nord
3. Create visualization of:
   - Common complaints per brand
   - Feature request frequency
   - Sentiment distribution

### Phase 3: Image Analysis (External Data)
For image processing, you'll need to supplement with:
- GSMArena scraping for spec sheets
- Official product images from manufacturers
- Consider using existing phone image datasets from Kaggle

---

## 🚀 Quick Start Code

```python
# Download the most relevant datasets
from datasets import load_dataset
import pandas as pd

# 1. Main Amazon reviews (large scale)
print("Downloading Amazon Reviews 2023...")
amazon_reviews = load_dataset("McAuley-Lab/Amazon-Reviews-2023", 
                               "raw_review_Cell_Phones_&_Accessories",
                               split="train[:10000]")  # Start with subset

# 2. Mid-range phone reviews (pre-filtered)
print("Downloading mid-range phone reviews...")
midrange_phones = load_dataset("Weyls/amazonreviews_cellphonesonly_finetuneready_maxprice600")

# 3. Electronics sentiment (pre-labeled)
print("Downloading electronics sentiment...")
electronics_sentiment = load_dataset("stephaniestv/Electronics_Product_Review_With_Sentiment")

print("✅ Datasets ready for analysis!")
```

---

## 📝 Notes

- **McAuley-Lab/Amazon-Reviews-2023** is the most comprehensive but largest
- **Weyls dataset** is pre-filtered for your exact use case (mid-range phones)
- For GSMArena data, you'll need to scrape or find Kaggle datasets
- Image analysis will require additional data sources beyond Hugging Face

---

## 🔗 Useful Links

- [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- [Weyls/amazonreviews_cellphonesonly](https://huggingface.co/datasets/Weyls/amazonreviews_cellphonesonly_finetuneready_maxprice600)
- [stephaniestv/Electronics_Product_Review](https://huggingface.co/datasets/stephaniestv/Electronics_Product_Review_With_Sentiment)

================================================================================
Smartphone Ergonomics & Aesthetic Design Analysis
README
================================================================================

PROJECT OVERVIEW
----------------
Analyses mid-range smartphone ($300–$600) design sentiment using:
  - YouTube comments scraped via YouTube Data API v3
  - Amazon product reviews from Hugging Face datasets
  - NLP pipeline: cleaning, sentiment scoring, aspect extraction, benchmarking

Phones benchmarked: Samsung Galaxy A-series | Google Pixel A-series | OnePlus Nord


DATA SOURCES
------------
1. YouTube Videos & Comments (scraped via youtube_scraper.py)
   - API: YouTube Data API v3
   - Queries: Samsung Galaxy A55/A35, Google Pixel 8a/7a, OnePlus Nord 4/CE 4
   - 39 videos, 6,605 comments collected 2026-03-24

2. Weyls — Mid-Range Phone Amazon Reviews (Hugging Face)
   - URL: https://huggingface.co/datasets/Weyls/amazonreviews_cellphonesonly_finetuneready_maxprice600
   - 2,900 phone reviews, price-filtered $0–$600
   - Columns: prompt, completion

3. stephaniestv — Electronics Reviews + Sentiment Labels (Hugging Face)
   - URL: https://huggingface.co/datasets/stephaniestv/Electronics_Product_Review_With_Sentiment
   - 175,907 electronics reviews, pre-labeled sentiment
   - Columns: rating, title, text, asin, review_sentiment, ...

4. McAuley-Lab — Amazon Reviews 2023 Product Metadata (Hugging Face)
   - URL: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
   - 184,070 cell phone product records (first shard)
   - Columns: title, price, average_rating, features, description, images, ...


FILE STRUCTURE
--------------
/
├── youtube_scraper.py              Scrape YouTube comments for target phones
├── download_smartphone_datasets.py Download HuggingFace datasets
├── process_comments.py             Full NLP pipeline (clean → sentiment → ABSA → benchmarking)
├── visualize.py                    Generate all charts and word clouds
├── requirements.txt                Python dependencies
├── readme.txt                      This file

├── youtube_data/
│   ├── comments_raw_*.csv          All scraped YouTube comments (6,605 rows)
│   ├── comments_design_*.csv       Design-keyword filtered comments (1,525 rows)
│   ├── videos_*.csv                Video metadata (39 videos)
│   └── manifest_*.json             Scrape run summary + quota usage

├── huggingface_datasets/
│   ├── midrange_phones_weyls/      Weyls dataset (CSV + Parquet)
│   ├── electronics_sentiment_stephaniestv/ stephaniestv dataset (Parquet)
│   └── amazon_reviews_mcauley_sample/     McAuley metadata sample (CSV + Parquet)

└── processed_data/
    ├── comments_cleaned.csv        All comments + brand tag + cleaned text
    ├── comments_sentiment.csv      + sentiment_label (positive/neutral/negative) + score
    ├── comments_absa.csv           One row per comment×aspect (1,300 rows)
    ├── design_positive.csv         Positive design mentions by brand + aspect (498 rows)
    ├── design_negative.csv         Pain points by brand + aspect (404 rows)
    ├── benchmarking_matrix.csv     Brand × feature sentiment % comparison table
    ├── lessons_learned.txt         Auto-generated pipeline observations log
    └── figures/
        ├── wordcloud_positive.png  Word cloud of positive design comments
        ├── wordcloud_negative.png  Word cloud of negative design comments
        ├── sentiment_by_brand.png  Grouped bar: sentiment % by brand
        ├── aspect_heatmap.png      Heatmap: mention frequency by brand × aspect
        ├── absa_by_brand.png       Stacked bars: ABSA pos/neg % per brand × aspect
        └── benchmarking_heatmap.png Colour-coded competitor matrix


HOW TO RUN
----------
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-scrape YouTube data
python youtube_scraper.py

# 3. (Optional) Re-download HuggingFace datasets
python download_smartphone_datasets.py

# 4. Run the NLP pipeline
python process_comments.py

# 5. Generate visualizations
python visualize.py

# 6. Run with BERTopic topic modelling (requires ~500 MB extra install)
pip install bertopic
python process_comments.py --topics

# 7. Use faster 2-class sentiment model (distilbert, 2x speed)
python process_comments.py --fast


SENTIMENT MODEL
---------------
Default: cardiffnlp/twitter-roberta-base-sentiment-latest
  - 3-class: positive / neutral / negative
  - Trained on 124M tweets — handles informal/short text well
  - ~500 MB download on first run, cached in ~/.cache/huggingface/

Fast mode: distilbert-base-uncased-finetuned-sst-2-english
  - 2-class: positive / negative
  - 65 MB, ~2x faster


ASPECT CATEGORIES (ABSA)
------------------------
ergonomics     hold, grip, slippery, comfortable, one hand, palm
camera_design  camera bump, camera module, protrusion, sticks out
display        bezel, border, notch, punch hole, screen border
materials      plastic, glass, metal, matte, glossy, finish, texture
size_weight    thin, thick, bulky, heavy, light, compact, pocket
premium_feel   premium, cheap, build quality, solid, sturdy, flimsy


KEY FINDINGS (from 2026-03-24 run)
------------------------------------
  Total comments analysed : 6,605
  Brand distribution      : OnePlus 2,000 | Samsung 1,614 | Pixel 1,572 | Other 1,419
  Sentiment breakdown     : Neutral 56.9% | Positive 27.7% | Negative 15.4%
  ABSA rows               : 1,300 (comments matched at least one design aspect)
  Top aspect              : size_weight (704 mentions)

  Benchmarking highlights:
    Samsung ergonomics    55.6% positive   (best among 3 brands)
    Pixel ergonomics      47.4% positive
    OnePlus ergonomics    12.5% positive   (clear design opportunity)
    Camera design         very few mentions — expand keywords in future runs


LESSONS LEARNED (auto-generated)
----------------------------------
See processed_data/lessons_learned.txt for automated pipeline observations.
Manual observations:
  - YouTube quota: 906 / 10,000 daily units used (safe to re-run daily)
  - Sarcasm in comments can flip sentiment polarity (e.g. "amazing how heavy it is")
  - Stopword removal accidentally removes negation words like "not" — kept full text for ABSA
  - camera_design keywords too specific — only 6 matches; broaden in v2 (add "module", "lens area")
  - 1,419 "other" brand comments (comparison videos) provide useful cross-brand context


DEPENDENCIES
------------
See requirements.txt
================================================================================

#!/usr/bin/env python3
"""
YouTube Comment Scraper — Smartphone Ergonomics & Aesthetic Design Analysis
============================================================================
Scrapes comments from YouTube videos reviewing mid-range smartphones
(Samsung A-series, Google Pixel A, OnePlus Nord) using the YouTube Data API v3.

API quota: 10,000 units/day (free tier)
  - search.list          = 100 units/call
  - videos.list          = 1 unit/call
  - commentThreads.list  = 1 unit/call

Usage:
    pip install google-api-python-client pandas python-dotenv tqdm

    Option A — env var:
        export YOUTUBE_API_KEY="YOUR_API_KEY_HERE"
        python youtube_scraper.py

    Option B — .env file (recommended):
        echo 'YOUTUBE_API_KEY=YOUR_API_KEY_HERE' > .env
        python youtube_scraper.py
"""

import os
import time
import json
import datetime
import pandas as pd
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass  # dotenv optional

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_KEY = os.environ.get("YOUTUBE_API_KEY", "")
OUTPUT_DIR = Path("youtube_data")
OUTPUT_DIR.mkdir(exist_ok=True)

# Search queries — each targets a specific brand/model in the $300-$600 range
SEARCH_QUERIES = [
    "Samsung Galaxy A55 review",
    "Samsung Galaxy A35 review ergonomics design",
    "Google Pixel 8a review",
    "Google Pixel 7a review design build quality",
    "OnePlus Nord 4 review",
    "OnePlus Nord CE 4 review design",
    "mid range smartphone design comparison 2024",
    "best smartphone under 500 design build",
]

# Per-query limits (stay well within quota)
MAX_VIDEOS_PER_QUERY = 5  # search.list: 5 results = 100 units/query
MAX_COMMENTS_PER_VIDEO = 100  # commentThreads.list: ~1-2 units per page
MAX_COMMENT_PAGES = 2  # 100 comments/page × 2 pages = up to 200/video

# ---------------------------------------------------------------------------
# API Client
# ---------------------------------------------------------------------------


def get_youtube_client():
    return build("youtube", "v3", developerKey=API_KEY)


# ---------------------------------------------------------------------------
# Search for videos
# ---------------------------------------------------------------------------


def search_videos(youtube, query: str, max_results: int = 5) -> list[dict]:
    """Search for videos matching a query. Costs 100 units per call."""
    try:
        response = (
            youtube.search()
            .list(
                q=query,
                part="id,snippet",
                type="video",
                maxResults=max_results,
                relevanceLanguage="en",
                videoCaption="any",
                order="relevance",
            )
            .execute()
        )
    except HttpError as e:
        print(f"  [search] HTTP error for '{query}': {e}")
        return []

    videos = []
    for item in response.get("items", []):
        videos.append(
            {
                "video_id": item["id"]["videoId"],
                "title": item["snippet"]["title"],
                "channel": item["snippet"]["channelTitle"],
                "published_at": item["snippet"]["publishedAt"],
                "description": item["snippet"]["description"][:300],
                "query": query,
            }
        )
    return videos


# ---------------------------------------------------------------------------
# Get video metadata
# ---------------------------------------------------------------------------


def get_video_details(youtube, video_ids: list[str]) -> dict:
    """Fetch view count, like count, duration. Costs 1 unit per call."""
    if not video_ids:
        return {}
    try:
        response = (
            youtube.videos()
            .list(
                part="statistics,contentDetails,snippet",
                id=",".join(video_ids),
            )
            .execute()
        )
    except HttpError as e:
        print(f"  [details] HTTP error: {e}")
        return {}

    details = {}
    for item in response.get("items", []):
        vid = item["id"]
        stats = item.get("statistics", {})
        details[vid] = {
            "view_count": int(stats.get("viewCount", 0)),
            "like_count": int(stats.get("likeCount", 0)),
            "comment_count": int(stats.get("commentCount", 0)),
            "duration": item["contentDetails"]["duration"],
            "tags": item["snippet"].get("tags", []),
        }
    return details


# ---------------------------------------------------------------------------
# Get comments
# ---------------------------------------------------------------------------


def get_comments(youtube, video_id: str, max_pages: int = 2) -> list[dict]:
    """
    Fetch top-level comments for a video.
    Each commentThreads.list page = 1 unit; returns up to 100 comments.
    """
    comments = []
    page_token = None

    for page_num in range(max_pages):
        try:
            kwargs = dict(
                part="snippet",
                videoId=video_id,
                maxResults=100,
                order="relevance",  # top comments first
                textFormat="plainText",
            )
            if page_token:
                kwargs["pageToken"] = page_token

            response = youtube.commentThreads().list(**kwargs).execute()
        except HttpError as e:
            if "commentsDisabled" in str(e) or "403" in str(e):
                print(f"    [comments] Disabled for {video_id}")
            else:
                print(f"    [comments] HTTP error for {video_id}: {e}")
            break

        for item in response.get("items", []):
            top = item["snippet"]["topLevelComment"]["snippet"]
            comments.append(
                {
                    "video_id": video_id,
                    "comment_id": item["id"],
                    "author": top.get("authorDisplayName", ""),
                    "text": top.get("textDisplay", ""),
                    "like_count": top.get("likeCount", 0),
                    "reply_count": item["snippet"].get("totalReplyCount", 0),
                    "published_at": top.get("publishedAt", ""),
                    "updated_at": top.get("updatedAt", ""),
                }
            )

        page_token = response.get("nextPageToken")
        if not page_token:
            break

        time.sleep(0.3)  # be polite

    return comments


# ---------------------------------------------------------------------------
# Keyword filter — keep design/ergonomics relevant comments
# ---------------------------------------------------------------------------

DESIGN_KEYWORDS = [
    "hold",
    "grip",
    "slippery",
    "heavy",
    "light",
    "thin",
    "thick",
    "bezel",
    "camera bump",
    "camera module",
    "weight",
    "ergonomic",
    "design",
    "build quality",
    "material",
    "plastic",
    "glass",
    "metal",
    "premium",
    "cheap",
    "feel",
    "hand",
    "one hand",
    "size",
    "large",
    "small",
    "screen",
    "display",
    "rounded",
    "edge",
    "corner",
    "glossy",
    "matte",
    "finish",
    "aesthetic",
    "look",
    "appearance",
    "color",
    "colour",
    "beautiful",
    "ugly",
    "sleek",
    "bulky",
]


def is_design_relevant(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in DESIGN_KEYWORDS)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("YouTube Comment Scraper — Smartphone Design Analysis")
    print("=" * 60)
    print(f"Output directory: {OUTPUT_DIR.resolve()}")

    youtube = get_youtube_client()

    all_videos = []
    all_comments = []
    seen_video_ids = set()

    for query in tqdm(SEARCH_QUERIES, desc="Queries"):
        print(f"\n[QUERY] {query}")
        videos = search_videos(youtube, query, max_results=MAX_VIDEOS_PER_QUERY)
        print(f"  Found {len(videos)} videos")

        # Deduplicate across queries
        new_videos = [v for v in videos if v["video_id"] not in seen_video_ids]
        for v in new_videos:
            seen_video_ids.add(v["video_id"])

        # Enrich with stats
        video_ids = [v["video_id"] for v in new_videos]
        details = get_video_details(youtube, video_ids)
        for v in new_videos:
            v.update(details.get(v["video_id"], {}))

        all_videos.extend(new_videos)

        # Scrape comments
        for v in new_videos:
            vid = v["video_id"]
            title = v["title"][:50]
            print(f"  Scraping comments: [{vid}] {title}...")
            comments = get_comments(youtube, vid, max_pages=MAX_COMMENT_PAGES)
            print(f"    -> {len(comments)} comments fetched")
            all_comments.extend(comments)
            time.sleep(0.5)

        time.sleep(1)  # between queries

    # ------------------------------------------------------------------
    # Save raw data
    # ------------------------------------------------------------------
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    videos_df = pd.DataFrame(all_videos)
    videos_path = OUTPUT_DIR / f"videos_{ts}.csv"
    videos_df.to_csv(videos_path, index=False)
    print(f"\nSaved {len(videos_df)} videos -> {videos_path}")

    comments_df = pd.DataFrame(all_comments)
    comments_path = OUTPUT_DIR / f"comments_raw_{ts}.csv"
    comments_df.to_csv(comments_path, index=False)
    print(f"Saved {len(comments_df)} comments -> {comments_path}")

    # ------------------------------------------------------------------
    # Design-relevant filter
    # ------------------------------------------------------------------
    if not comments_df.empty and "text" in comments_df.columns:
        design_df = comments_df[comments_df["text"].apply(is_design_relevant)].copy()
        design_path = OUTPUT_DIR / f"comments_design_{ts}.csv"
        design_df.to_csv(design_path, index=False)
        print(f"Saved {len(design_df)} design-relevant comments -> {design_path}")
    else:
        design_df = pd.DataFrame()
        print("No comments to filter.")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Scrape Summary")
    print("=" * 60)
    print(f"  Total unique videos : {len(all_videos)}")
    print(f"  Total comments      : {len(all_comments)}")
    print(f"  Design-relevant     : {len(design_df)}")
    print(f"\n  Estimated quota used:")
    n_queries = len(SEARCH_QUERIES)
    n_videos = len(all_videos)
    n_comment_pages = len(all_comments) // 100 + 1
    est_units = n_queries * 100 + n_videos + n_comment_pages
    print(f"    search calls      : {n_queries} × 100 = {n_queries * 100} units")
    print(f"    video detail calls: ~{n_videos} units")
    print(f"    comment pages     : ~{n_comment_pages} units")
    print(f"    TOTAL (estimated) : ~{est_units} / 10,000 daily units")

    # Save manifest
    manifest = {
        "timestamp": ts,
        "videos_file": str(videos_path),
        "comments_raw_file": str(comments_path),
        "comments_design_file": str(design_path) if not design_df.empty else None,
        "total_videos": len(all_videos),
        "total_comments": len(all_comments),
        "design_relevant_comments": len(design_df),
        "estimated_quota_units": est_units,
    }
    manifest_path = OUTPUT_DIR / f"manifest_{ts}.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n  Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

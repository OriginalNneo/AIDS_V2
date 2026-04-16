#!/usr/bin/env python3
"""
Reddit Post & Comment Scraper — Smartphone Ergonomics & Aesthetic Design Analysis
==================================================================================
Scrapes posts and comments from Reddit about mid-range smartphone design
using Reddit's public JSON endpoints (no API key required).

Rate limits: ~60 requests/min for unauthenticated access.
Uses a 2-second delay between requests to stay safe.

Usage:
    pip install requests pandas tqdm
    python reddit_scraper.py
"""

import os
import time
import json
import datetime
import pandas as pd
from pathlib import Path

import requests
from tqdm import tqdm

OUTPUT_DIR = Path("reddit_data")
OUTPUT_DIR.mkdir(exist_ok=True)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)

REQUEST_DELAY = 1.5

SUBREDDITS = [
    "smartphones",
    "android",
    "GooglePixel",
    "oneplus",
    "GalaxyA55",
    "gadgets",
]

SEARCH_QUERIES = [
    "Samsung Galaxy A55 review design",
    "Samsung Galaxy A35 build quality",
    "Google Pixel 8a design build",
    "OnePlus Nord 4 review design",
    "mid range smartphone design comparison 2024",
    "best smartphone under 500 design build",
    "smartphone ergonomics grip feel",
]

MAX_POSTS_PER_QUERY = 10
MAX_COMMENTS_PER_POST = 30
SORT_OPTIONS = ["relevance", "new", "top", "comments"]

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


def reddit_get(url: str, params: dict = None) -> dict | None:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }
    try:
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 60))
            print(f"  Rate limited. Waiting {retry_after}s...")
            time.sleep(retry_after)
            resp = requests.get(url, headers=headers, params=params, timeout=15)
        if resp.status_code == 200:
            return resp.json()
        else:
            print(f"  HTTP {resp.status_code} for {url[:80]}")
            return None
    except requests.RequestException as e:
        print(f"  Request error: {e}")
        return None


def search_posts(
    query: str, subreddit: str = None, sort: str = "relevance", limit: int = 15
) -> list[dict]:
    params = {
        "q": query,
        "sort": sort,
        "limit": limit,
        "type": "link",
    }
    if subreddit:
        url = f"https://www.reddit.com/r/{subreddit}/search.json"
        params["restrict_sr"] = "on"
    else:
        url = "https://www.reddit.com/search.json"

    data = reddit_get(url, params)
    if not data:
        return []

    posts = []
    for child in data.get("data", {}).get("children", []):
        d = child["data"]
        if d.get("over_18", False):
            continue
        if d.get("is_self", False) and len(d.get("selftext", "")) < 20:
            continue
        posts.append(
            {
                "post_id": d["name"],
                "subreddit": d["subreddit"],
                "title": d["title"],
                "author": d.get("author", "[deleted]"),
                "selftext": d.get("selftext", ""),
                "score": d.get("score", 0),
                "upvote_ratio": d.get("upvote_ratio", 0),
                "num_comments": d.get("num_comments", 0),
                "created_utc": datetime.datetime.utcfromtimestamp(
                    d["created_utc"]
                ).isoformat()
                if d.get("created_utc")
                else "",
                "url": f"https://www.reddit.com{d.get('permalink', '')}",
                "query": query,
            }
        )
    return posts


def get_comments(permalink: str, limit: int = 50) -> list[dict]:
    url = f"https://www.reddit.com{permalink}.json?limit={limit}&sort=top"
    data = reddit_get(url)
    if not data or len(data) < 2:
        return []

    comments = []
    listing = data[1].get("data", {}).get("children", [])

    def flatten(children, depth=0):
        for child in children:
            if child["kind"] == "t1":
                cd = child["data"]
                comments.append(
                    {
                        "comment_id": cd.get("id", ""),
                        "author": cd.get("author", "[deleted]"),
                        "text": cd.get("body", ""),
                        "score": cd.get("score", 0),
                        "created_utc": datetime.datetime.utcfromtimestamp(
                            cd["created_utc"]
                        ).isoformat()
                        if cd.get("created_utc")
                        else "",
                        "is_submitter": cd.get("is_submitter", False),
                        "depth": depth,
                        "permalink": cd.get("permalink", ""),
                    }
                )
                replies = cd.get("replies")
                if isinstance(replies, dict):
                    flatten(
                        replies.get("data", {}).get("children", []),
                        depth + 1,
                    )

    flatten(listing)
    return comments


def main():
    print("=" * 60)
    print("Reddit Scraper — Smartphone Design Analysis")
    print("=" * 60)
    print(f"Output directory: {OUTPUT_DIR.resolve()}")

    all_posts = []
    all_comments = []
    seen_post_ids = set()

    target_subreddits = SUBREDDITS[:3]
    for sub in target_subreddits:
        for query in tqdm(SEARCH_QUERIES, desc=f"r/{sub}"):
            print(f"\n[SEARCH] r/{sub} — {query}")
            posts = search_posts(query, subreddit=sub, limit=MAX_POSTS_PER_QUERY)
            new_posts = [p for p in posts if p["post_id"] not in seen_post_ids]
            for p in new_posts:
                seen_post_ids.add(p["post_id"])

            print(f"  Found {len(new_posts)} new posts")
            all_posts.extend(new_posts)

            for p in new_posts:
                if p["num_comments"] < 3:
                    continue
                print(f"  Scraping comments: {p['title'][:60]}...")
                permalink = (
                    f"/r/{p['subreddit']}/comments/{p['post_id'].replace('t3_', '')}"
                )
                try:
                    real_permalink = p["url"].replace("https://www.reddit.com", "")
                    comments = get_comments(real_permalink, limit=MAX_COMMENTS_PER_POST)
                except Exception:
                    comments = get_comments(permalink, limit=MAX_COMMENTS_PER_POST)
                print(f"    -> {len(comments)} comments")

                for c in comments:
                    c["post_id"] = p["post_id"]
                    c["post_title"] = p["title"]
                    c["subreddit"] = p["subreddit"]
                all_comments.extend(comments)

                time.sleep(REQUEST_DELAY)

            time.sleep(REQUEST_DELAY)

    for query in tqdm(SEARCH_QUERIES, desc="Reddit-wide"):
        print(f"\n[SEARCH] site-wide — {query}")
        posts = search_posts(query, sort="top", limit=MAX_POSTS_PER_QUERY)
        new_posts = [p for p in posts if p["post_id"] not in seen_post_ids]
        for p in new_posts:
            seen_post_ids.add(p["post_id"])

        print(f"  Found {len(new_posts)} new posts")
        all_posts.extend(new_posts)

        for p in new_posts:
            if p["num_comments"] < 3:
                continue
            print(f"  Scraping comments: {p['title'][:60]}...")
            real_permalink = p["url"].replace("https://www.reddit.com", "")
            comments = get_comments(real_permalink, limit=MAX_COMMENTS_PER_POST)
            print(f"    -> {len(comments)} comments")

            for c in comments:
                c["post_id"] = p["post_id"]
                c["post_title"] = p["title"]
                c["subreddit"] = p["subreddit"]
            all_comments.extend(comments)

            time.sleep(REQUEST_DELAY)

        time.sleep(REQUEST_DELAY)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    posts_df = pd.DataFrame(all_posts)
    posts_path = OUTPUT_DIR / f"posts_{ts}.csv"
    posts_df.to_csv(posts_path, index=False)
    print(f"\nSaved {len(posts_df)} posts -> {posts_path}")

    comments_df = pd.DataFrame(all_comments)
    comments_path = OUTPUT_DIR / f"comments_raw_{ts}.csv"
    comments_df.to_csv(comments_path, index=False)
    print(f"Saved {len(comments_df)} comments -> {comments_path}")

    if not comments_df.empty and "text" in comments_df.columns:
        design_df = comments_df[comments_df["text"].apply(is_design_relevant)].copy()
        design_path = OUTPUT_DIR / f"comments_design_{ts}.csv"
        design_df.to_csv(design_path, index=False)
        print(f"Saved {len(design_df)} design-relevant comments -> {design_path}")
    else:
        design_df = pd.DataFrame()
        print("No comments to filter.")

    if not posts_df.empty and "selftext" in posts_df.columns:
        design_posts_df = posts_df[
            (posts_df["selftext"].apply(is_design_relevant))
            | (posts_df["title"].apply(is_design_relevant))
        ].copy()
        design_posts_path = OUTPUT_DIR / f"posts_design_{ts}.csv"
        design_posts_df.to_csv(design_posts_path, index=False)
        print(
            f"Saved {len(design_posts_df)} design-relevant posts -> {design_posts_path}"
        )
    else:
        design_posts_df = pd.DataFrame()

    print("\n" + "=" * 60)
    print("Scrape Summary")
    print("=" * 60)
    print(f"  Total unique posts       : {len(all_posts)}")
    print(f"  Total comments           : {len(all_comments)}")
    print(f"  Design-relevant comments : {len(design_df)}")
    print(f"  Design-relevant posts    : {len(design_posts_df)}")

    manifest = {
        "timestamp": ts,
        "posts_file": str(posts_path),
        "comments_raw_file": str(comments_path),
        "comments_design_file": str(design_path) if not design_df.empty else None,
        "posts_design_file": str(design_posts_path)
        if not design_posts_df.empty
        else None,
        "total_posts": len(all_posts),
        "total_comments": len(all_comments),
        "design_relevant_comments": len(design_df),
        "design_relevant_posts": len(design_posts_df),
    }
    manifest_path = OUTPUT_DIR / f"manifest_{ts}.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n  Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

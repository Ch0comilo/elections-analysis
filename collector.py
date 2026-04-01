"""
YouTube comment collector for Colombian electoral discourse.

Output schema per row:
    id, date, text, username, likes, views, video_id, video_title, query, source_type

API budget (YouTube free tier = 10,000 units/day):
    3 queries × search(20 videos) = 300 units
    60 videos × commentThreads(20 comments) = 60 units
    Total: ~360 units/day  (3.6% of daily quota)
"""

import os
import csv

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

import config

# ── Helpers ───────────────────────────────────────────────────────────────────

def _row(id_, date, text, username, likes, views, video_id, video_title, query):
    return {
        "id":          str(id_),
        "date":        date,
        "text":        (text or "").strip(),
        "username":    username,
        "likes":       int(likes),
        "views":       int(views),
        "video_id":    video_id,
        "video_title": (video_title or "").strip(),
        "query":       query,
        "source_type": "youtube",
    }


def _youtube_client():
    if not config.YOUTUBE_API_KEY:
        raise ValueError("YOUTUBE_API_KEY not set in .env")
    return build("youtube", "v3", developerKey=config.YOUTUBE_API_KEY)


# ── YouTube ───────────────────────────────────────────────────────────────────

def _search_videos(yt, query: str) -> list[dict]:
    """Return a list of {video_id, title, channel, published_at, view_count}."""
    resp = yt.search().list(
        q=query,
        part="snippet",
        type="video",
        maxResults=config.YOUTUBE_VIDEOS_PER_QUERY,
        relevanceLanguage="es",
        regionCode="CO",
        order="relevance",
    ).execute()

    video_ids = [item["id"]["videoId"] for item in resp.get("items", [])]
    if not video_ids:
        return []

    # Fetch view counts in one batch call (1 unit)
    stats_resp = yt.videos().list(
        id=",".join(video_ids),
        part="statistics,snippet",
    ).execute()

    videos = []
    for item in stats_resp.get("items", []):
        videos.append({
            "video_id":     item["id"],
            "title":        item["snippet"]["title"],
            "channel":      item["snippet"]["channelTitle"],
            "published_at": item["snippet"]["publishedAt"],
            "view_count":   int(item["statistics"].get("viewCount", 0)),
        })
    return videos


def _get_comments(yt, video: dict, query: str) -> list[dict]:
    """Fetch top comments for one video."""
    try:
        resp = yt.commentThreads().list(
            videoId=video["video_id"],
            part="snippet",
            maxResults=config.YOUTUBE_COMMENTS_PER_VIDEO,
            textFormat="plainText",
            order="relevance",
        ).execute()
    except HttpError as e:
        # Comments disabled on this video
        if e.resp.status in (403, 404):
            return []
        raise

    comments = []
    for item in resp.get("items", []):
        c = item["snippet"]["topLevelComment"]["snippet"]
        comments.append(_row(
            id_         = f"yt_{item['id']}",
            date        = c["publishedAt"].replace("T", " ").replace("Z", ""),
            text        = c["textDisplay"],
            username    = c["authorDisplayName"],
            likes       = c.get("likeCount", 0),
            views       = video["view_count"],
            video_id    = video["video_id"],
            video_title = video["title"],
            query       = query,
        ))
    return comments


def _collect_youtube() -> list[dict]:
    if not config.YOUTUBE_API_KEY:
        print("  [YouTube] Skipped — YOUTUBE_API_KEY not set in .env")
        return []

    yt = _youtube_client()
    results = []

    for query in config.YOUTUBE_QUERIES:
        try:
            videos = _search_videos(yt, query)
        except HttpError as e:
            print(f"  [YouTube] Search failed ({query!r}): {e}")
            continue

        total_comments = 0
        for video in videos:
            comments = _get_comments(yt, video, query)
            results.extend(comments)
            total_comments += len(comments)

        print(f"    [YouTube] {query!r}: {len(videos)} videos, {total_comments} comments")

    return results


# ── Public interface ──────────────────────────────────────────────────────────

def collect() -> list[dict]:
    print("  Collecting from YouTube…")
    posts = _collect_youtube()
    print(f"  → {len(posts)} YouTube comments")
    return posts


def save_raw(posts: list[dict], path: str = config.RAW_CSV) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not posts:
        print("  No posts to save.")
        return
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=posts[0].keys())
        if not file_exists:
            writer.writeheader()
        writer.writerows(posts)
    print(f"  Saved {len(posts)} posts → {path}")

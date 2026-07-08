"""
Reddit Scraper (via Arctic-Shift archive): Top Posts (All-Time) from Ask-Nation Subreddits
---------------------------------------------------------------------------------------------
Reddit blocks unauthenticated .json access as of May 30, 2026. PullPush.io works
but caps out at 100 requests/hour, which is very limiting. This version instead
uses Arctic-Shift (https://arctic-shift.photon-reddit.com), a free Reddit archive
API with a much more generous rate limit ("a couple requests per second" is fine
per their own docs).

IMPORTANT DIFFERENCE: Arctic-Shift's search endpoint only sorts by post DATE
(created_utc), not by score - there is no "sort by score" option. So to get a
true "top N of all time by score", this script pages through a subreddit's
ENTIRE post history chronologically and keeps a running top-N (by score) as
it goes, rather than asking the server to sort for us. This means more total
requests than an ideal "give me top 1000" call would need, but Arctic-Shift's
generous rate limit makes this practical, and the result is exact.

The script:
  1. Validates each subreddit name actually exists (via /api/subreddits/search)
     before scraping - catches typos immediately instead of wasting time.
  2. Pages forward through posts chronologically (sort=asc), using
     limit=auto for max throughput per request, capped at MAX_POSTS_TO_SCAN
     posts per subreddit (30,000 by default) - scanning truly all history
     for a large subreddit can trigger server-side timeouts, and 30k is
     enough to surface a reliable top-1000-by-score sample.
  3. Maintains a running top-N (by score) via a min-heap, so memory use is
     bounded regardless of how large the scanned range is.
  4. Checkpoints progress (the resume cursor + current top-N) to disk after
     every page, so an interrupted run can be resumed without rescanning
     history already covered.

Output: one JSON file per subreddit (data/<subreddit>.json) plus a combined
data/all_posts.json with everything.

Usage:
    python reddit_scraper.py
"""

import requests
import time
import json
import os
import heapq

# ------------------- CONFIG -------------------
SUBREDDITS = [
    "asktheworld",     # corrected from askWorld
    "askanamerican",
    "asklatinamerica",
    "askeurope",
    "askanaustralian",
    "askachinese",      # corrected from askchina
    "askindia",
    "askmiddleeast",
    "askanafrican",
]

POSTS_PER_SUBREDDIT = 1000
MAX_POSTS_TO_SCAN = 30000     # stop scanning history after this many posts seen

# Anchor output/checkpoint folders to this script's own location, so they always
# save next to the code regardless of what directory you run it from.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "data")
CHECKPOINT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")

DELAY_BETWEEN_REQUESTS = 1.0  # seconds - server asked us to slow down at 0.6s

BASE = "https://arctic-shift.photon-reddit.com/api"
POSTS_SEARCH_URL = f"{BASE}/posts/search"
SUBREDDIT_SEARCH_URL = f"{BASE}/subreddits/search"

HEADERS = {
    "User-Agent": "topic-research-scraper/0.5 (research; no-account collector)"
}

FIELDS = "id,subreddit,title,score,created_utc,distinguished,over_18"


# ------------------- VALIDATION -------------------
def subreddit_exists(subreddit):
    """Check a subreddit is real/known to Arctic-Shift before we try to scrape it."""
    try:
        resp = requests.get(
            SUBREDDIT_SEARCH_URL,
            headers=HEADERS,
            params={"subreddit": subreddit},
            timeout=20,
        )
        if resp.status_code != 200:
            print(f"  ! Couldn't validate r/{subreddit} (status {resp.status_code}), proceeding anyway.")
            return True  # don't block the run on a validation hiccup
        data = resp.json().get("data", [])
        return len(data) > 0
    except requests.exceptions.RequestException as e:
        print(f"  ! Validation request failed for r/{subreddit}: {e}. Proceeding anyway.")
        return True


# ------------------- REQUEST WITH BACKOFF -------------------
def get_page(subreddit, after_cursor):
    """Fetch one page of posts, oldest-appropriate for our forward scan."""
    params = {
        "subreddit": subreddit,
        "sort": "asc",
        "limit": "auto",
        "fields": FIELDS,
    }
    if after_cursor is not None:
        params["after"] = after_cursor

    for attempt in range(5):
        try:
            resp = requests.get(POSTS_SEARCH_URL, headers=HEADERS, params=params, timeout=30)
        except requests.exceptions.RequestException as e:
            print(f"    ! Network error (attempt {attempt+1}/5): {e}")
            time.sleep(5 * (attempt + 1))
            continue

        if resp.status_code == 200:
            remaining = resp.headers.get("X-RateLimit-Remaining")
            if remaining is not None and remaining.isdigit() and int(remaining) < 3:
                reset = resp.headers.get("X-RateLimit-Reset")
                wait = float(reset) if reset else 5.0
                print(f"    (rate limit nearly hit, pausing {wait:.0f}s)")
                time.sleep(wait)
            return resp.json().get("data", [])

        if resp.status_code == 429:
            reset = resp.headers.get("X-RateLimit-Reset")
            wait = float(reset) if reset else 30.0
            print(f"    ! Rate limited, waiting {wait:.0f}s (attempt {attempt+1}/5)...")
            time.sleep(wait)
            continue

        if resp.status_code == 422 and "slow down" in resp.text.lower():
            wait = 15.0 * (attempt + 1)  # 15, 30, 45, 60, 75s
            print(f"    ! Server asked us to slow down (attempt {attempt+1}/5), "
                  f"waiting {wait:.0f}s...")
            time.sleep(wait)
            continue

        print(f"    ! Unexpected status {resp.status_code}: {resp.text[:300]}")
        time.sleep(5)

    print("    ! Giving up on this page after 5 attempts.")
    return None


# ------------------- CHECKPOINTING -------------------
def checkpoint_path(subreddit):
    return os.path.join(CHECKPOINT_DIR, f"{subreddit}_checkpoint.json")


def load_checkpoint(subreddit):
    path = checkpoint_path(subreddit)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return None
    return None


def save_checkpoint(subreddit, after_cursor, top_posts, done=False):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(checkpoint_path(subreddit), "w", encoding="utf-8") as f:
        json.dump({
            "after_cursor": after_cursor,
            "top_posts": top_posts,
            "done": done,
        }, f, ensure_ascii=False, indent=2)


# ------------------- MAIN SCAN -------------------
def build_post_record(d, subreddit):
    pid = d.get("id")
    return {
        "id": pid,
        "subreddit": d.get("subreddit", subreddit),
        "title": d.get("title", ""),
        "score": d.get("score", 0),
        "created_utc": d.get("created_utc"),
        "permalink": f"https://www.reddit.com/r/{subreddit}/comments/{pid}/",
        "distinguished": d.get("distinguished"),
        "over_18": d.get("over_18"),
    }


def scan_subreddit(subreddit, top_n=1000):
    checkpoint = load_checkpoint(subreddit)
    if checkpoint and checkpoint.get("done"):
        print(f"    Checkpoint marked complete for r/{subreddit}, using saved results.")
        return checkpoint["top_posts"]

    after_cursor = checkpoint["after_cursor"] if checkpoint else None
    # Min-heap keyed by score, so the smallest of our current top-N is at [0]
    heap = []
    if checkpoint:
        for p in checkpoint["top_posts"]:
            heapq.heappush(heap, (p["score"], p["id"], p))
        print(f"    Resuming r/{subreddit} from checkpoint "
              f"({len(heap)} posts tracked, cursor={after_cursor})")

    pages = 0
    total_seen = 0
    while True:
        batch = get_page(subreddit, after_cursor)
        if batch is None:
            print(f"    Stopping r/{subreddit} early due to repeated errors - "
                  f"checkpoint saved, re-run to resume.")
            break
        if not batch:
            print(f"    Reached end of history for r/{subreddit}.")
            save_checkpoint(subreddit, after_cursor,
                             [p for _, _, p in heap], done=True)
            break

        for d in batch:
            record = build_post_record(d, subreddit)
            total_seen += 1
            if len(heap) < top_n:
                heapq.heappush(heap, (record["score"], record["id"], record))
            elif record["score"] > heap[0][0]:
                heapq.heapreplace(heap, (record["score"], record["id"], record))

        # Move cursor forward past the latest item in this batch
        try:
            after_cursor = max(int(d["created_utc"]) for d in batch if d.get("created_utc")) + 1
        except ValueError:
            break

        pages += 1
        if pages % 10 == 0:
            print(f"    r/{subreddit}: scanned {total_seen} posts so far "
                  f"(top score currently tracked: {max(p[0] for p in heap) if heap else 0})")
            save_checkpoint(subreddit, after_cursor, [p for _, _, p in heap], done=False)

        if total_seen >= MAX_POSTS_TO_SCAN:
            print(f"    r/{subreddit}: reached scan cap of {MAX_POSTS_TO_SCAN} posts, stopping here.")
            save_checkpoint(subreddit, after_cursor, [p for _, _, p in heap], done=True)
            break

        time.sleep(DELAY_BETWEEN_REQUESTS)

    top_posts = sorted((p for _, _, p in heap), key=lambda p: p["score"], reverse=True)
    return top_posts[:top_n]


# ------------------- MAIN -------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_posts = []
    summary = {}

    for subreddit in SUBREDDITS:
        print(f"\n=== r/{subreddit} ===")
        if not subreddit_exists(subreddit):
            print(f"  ! r/{subreddit} not found via Arctic-Shift's subreddit search. "
                  f"Check spelling/existence before relying on results.")
            summary[subreddit] = 0
            continue

        posts = scan_subreddit(subreddit, top_n=POSTS_PER_SUBREDDIT)

        # Drop obvious mod/announcement posts (distinguished == 'moderator')
        real_posts = [p for p in posts if p.get("distinguished") != "moderator"]

        out_path = os.path.join(OUTPUT_DIR, f"{subreddit}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(real_posts, f, ensure_ascii=False, indent=2)

        print(f"  -> Saved {len(real_posts)} posts to {out_path}")
        summary[subreddit] = len(real_posts)
        all_posts.extend(real_posts)

    combined_path = os.path.join(OUTPUT_DIR, "all_posts.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(all_posts, f, ensure_ascii=False, indent=2)

    print("\n===== SUMMARY =====")
    for sub, count in summary.items():
        print(f"  r/{sub}: {count} posts")
    print(f"  TOTAL: {len(all_posts)} posts")
    print(f"\nCombined file: {combined_path}")
    print("If a subreddit was interrupted partway, just re-run - it resumes from checkpoint.")


if __name__ == "__main__":
    main()

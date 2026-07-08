"""
Reddit Scraper (via Arctic-Shift archive): Portugal vs Croatia disallowed-goal
controversy - 2026 FIFA World Cup, Round of 32 (Portugal 2-1 Croatia)
---------------------------------------------------------------------------
See PROJECT_PLAN.md for the full objective/data/models writeup. Summary of the
scraping approach:

Reddit blocks unauthenticated .json access as of May 30, 2026. PullPush.io works
but caps out at 100 requests/hour. This script instead uses Arctic-Shift
(https://arctic-shift.photon-reddit.com), a free Reddit archive API with a much
more generous rate limit.

IMPORTANT LIVE CONSTRAINT (verified by hand before writing this script): Arctic-
Shift's full-text search parameters (`title`, `selftext`, `query`) are currently
returning `{"error": "Under maintenance"}`. Plain `subreddit`/`sort`/`after`/
`before` params work fine, so instead of asking the server to keyword-search for
us, we:
  1. Page forward chronologically (sort=asc) through each subreddit, scoped to a
     date window bracketing the match (SINCE/UNTIL below).
  2. Filter every post client-side with regex (same `re` pattern taught in
     LAB1_WEB.pdf's "Regular Expressions" section) for either (a) both team
     names, or (b) a named entity of the incident (Gvardiol/Pasalic/Matanovic/
     "connected ball") - this catches team-specific-subreddit threads that
     don't necessarily namedrop the opposing team.
  3. For every matching post, pull its comment tree via /api/comments/tree
     (up to MAX_COMMENTS_PER_POST per request, no "load more" truncation) -
     this is the actual data the network+content analysis run on; see
     PROJECT_PLAN.md sec 3.1 (network model = reply graph, following the
     "Building a Graph from Bluesky" exercise in LAB 3/4) and sec 3.2 (VADER/
     AFINN sentiment + spaCy NER, following LAB 5/6).

A hard per-subreddit comment budget keeps the sample balanced across communities
instead of letting the first large subreddit consume the whole dataset. Within
each subreddit, posts are fetched biggest-first (by num_comments) so the budget
buys the highest-signal threads - match threads, big analysis posts - rather
than being spent on the first ones found chronologically.

Output: per-subreddit data/posts_<sub>.json and data/comments_<sub>.json, plus
combined data/all_posts.json and data/all_comments.json.

Usage:
    python reddit_scraper.py
"""

import requests
import time
import json
import os
import re
from datetime import datetime, timezone

from lingua import Language, LanguageDetectorBuilder

# ------------------- CONFIG -------------------
# 3 neutral hubs + 1 Croatia comparison subreddit. r/portugal is intentionally
# excluded because it produced too few usable English comments; see
# DATA_SCOPE_NOTES.md.
SUBREDDITS = [
    "soccer",            # neutral hub, huge volume, has flair (team-support signal)
    "football",          # neutral, confirmed association-football content (not NFL)
    "worldcup",          # neutral, event-specific
    "croatia",           # Croatia-leaning (no viable dedicated football sub exists)
]

# Date window bracketing the match (kickoff confirmed as 2026-07-03 01:00 CEST via
# the r/croatia match-thread title, found live while smoke-testing this scraper),
# widened generously to catch pre-match hype and days of post-match fallout.
SINCE = int(datetime(2026, 6, 28, tzinfo=timezone.utc).timestamp())
UNTIL = int(datetime(2026, 7, 8, tzinfo=timezone.utc).timestamp())

# Client-side relevance filter (server-side full-text search is down - see docstring).
TEAM_PAIR_RE = re.compile(r"portugal.{0,40}croatia|croatia.{0,40}portugal", re.IGNORECASE)
INCIDENT_RE = re.compile(
    r"gvardiol|pa[sÅ¡]ali[cÄ‡]|matanovi[cÄ‡]|connected ball|chip.{0,20}ball|semi-automated offside",
    re.IGNORECASE,
)


def is_relevant(title, selftext):
    text = f"{title or ''} {selftext or ''}"
    return bool(TEAM_PAIR_RE.search(text) or INCIDENT_RE.search(text))


MAX_POSTS_TO_SCAN = 20000       # per-subreddit safety cap while scanning the date window
MAX_COMMENTS_PER_POST = 4000    # per-request cap - kept well under Arctic-Shift's own
                                # 25,000 ceiling because smaller requests are faster and
                                # throttle less; see COMMENTS_PER_SUBREDDIT_BUDGET below
                                # for the overall per-subreddit size control
COMMENTS_PER_SUBREDDIT_BUDGET = 10000
                                # hard cap per subreddit (50,000 total across 5) - set by hand.
                                # Posts are fetched biggest-first (by
                                # num_comments) within each subreddit so the
                                # quota is spent on the highest-signal threads
                                # rather than the first chronological matches.
TOTAL_COMMENT_BUDGET = COMMENTS_PER_SUBREDDIT_BUDGET * len(SUBREDDITS)

# Anchor output/checkpoint folders to this script's own location.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "data")
CHECKPOINT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")

DELAY_BETWEEN_REQUESTS = 1.0    # seconds - server asked us to slow down at 0.6s
COMMENT_REQUEST_DELAY = 3.0     # comments/tree is a much heavier call (up to 25k
                                # comments serialized per request) than posts/search,
                                # so it gets more spacing between requests
COMMENT_REQUEST_TIMEOUT = 90    # seconds - large trees take longer to generate/transfer

BASE = "https://arctic-shift.photon-reddit.com/api"
POSTS_SEARCH_URL = f"{BASE}/posts/search"
COMMENTS_TREE_URL = f"{BASE}/comments/tree"
SUBREDDIT_SEARCH_URL = f"{BASE}/subreddits/search"

HEADERS = {
    "User-Agent": "topic-research-scraper/0.6 (research; no-account collector)"
}

POST_FIELDS = "id,subreddit,title,selftext,author,score,created_utc,num_comments,link_flair_text,distinguished,over_18"

BOT_AUTHORS = {"AutoModerator", "[deleted]", None}

# Same comment-language method used by language analysis/comments_language_split.py:
# two-language lingua detector, treating a comment as native only when Croatian
# confidence is clearly high.
CROATIA_LANG_DETECTOR = LanguageDetectorBuilder.from_languages(
    Language.ENGLISH,
    Language.CROATIAN,
).build()
CROATIA_NATIVE_LANG = Language.CROATIAN
NATIVE_CONF_THRESHOLD = 0.60
MIN_CHARS_FOR_LANG = 12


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
            return True
        data = resp.json().get("data", [])
        return len(data) > 0
    except requests.exceptions.RequestException as e:
        print(f"  ! Validation request failed for r/{subreddit}: {e}. Proceeding anyway.")
        return True


# ------------------- REQUEST WITH BACKOFF -------------------
def api_get(url, params, max_attempts=3, timeout=30):
    """GET with the retry/backoff Arctic-Shift needs: rate limits, 429s, and its
    own 422 'slow down' response. Shared by both the posts-search and the
    comments-tree calls (the latter passes a longer timeout). max_attempts
    defaults to 3 (not 5) and the slow-down backoff is capped at 10/20/30s
    (not 15/30/45/60/75s) - tightened under a hard 1-hour deadline, so one
    stubborn post costs at most ~60s before being skipped, not ~225s."""
    for attempt in range(max_attempts):
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=timeout)
        except requests.exceptions.RequestException as e:
            print(f"    ! Network error (attempt {attempt+1}/{max_attempts}): {e}")
            time.sleep(5 * (attempt + 1))
            continue

        if resp.status_code == 200:
            remaining = resp.headers.get("X-RateLimit-Remaining")
            if remaining is not None and remaining.isdigit() and int(remaining) < 3:
                wait = float(resp.headers.get("X-RateLimit-Reset", 5.0))
                print(f"    (rate limit nearly hit, pausing {wait:.0f}s)")
                time.sleep(wait)
            return resp.json().get("data", [])

        if resp.status_code == 429:
            wait = float(resp.headers.get("X-RateLimit-Reset", 30.0))
            print(f"    ! Rate limited, waiting {wait:.0f}s (attempt {attempt+1}/{max_attempts})...")
            time.sleep(wait)
            continue

        if resp.status_code == 422 and "slow down" in resp.text.lower():
            wait = 10.0 * (attempt + 1)  # 10, 20, 30s (max_attempts=3)
            print(f"    ! Server asked us to slow down (attempt {attempt+1}/{max_attempts}), "
                  f"waiting {wait:.0f}s...")
            time.sleep(wait)
            continue

        print(f"    ! Unexpected status {resp.status_code}: {resp.text[:300]}")
        time.sleep(5)

    print("    ! Giving up after repeated errors.")
    return None


# ------------------- CHECKPOINTING -------------------
def checkpoint_path(subreddit, phase):
    return os.path.join(CHECKPOINT_DIR, f"{subreddit}_{phase}_checkpoint.json")


def load_checkpoint(subreddit, phase):
    path = checkpoint_path(subreddit, phase)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return None
    return None


def save_checkpoint(subreddit, phase, data):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(checkpoint_path(subreddit, phase), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ------------------- PHASE 1: FIND RELEVANT POSTS -------------------
def build_post_record(d, subreddit):
    pid = d.get("id")
    return {
        "id": pid,
        "subreddit": d.get("subreddit", subreddit),
        "title": d.get("title", ""),
        "selftext": d.get("selftext", ""),
        "author": d.get("author"),
        "score": d.get("score", 0),
        "created_utc": d.get("created_utc"),
        "num_comments": d.get("num_comments", 0),
        "link_flair_text": d.get("link_flair_text"),
        "permalink": f"https://www.reddit.com/r/{subreddit}/comments/{pid}/",
        "distinguished": d.get("distinguished"),
        "over_18": d.get("over_18"),
    }


def scan_subreddit_for_posts(subreddit):
    """Page chronologically through [SINCE, UNTIL] and keep only posts matching
    is_relevant(). Checkpointed so an interrupted run can resume."""
    checkpoint = load_checkpoint(subreddit, "posts")
    if checkpoint and checkpoint.get("done"):
        print(f"    Checkpoint marked complete for r/{subreddit} posts, using saved results.")
        return checkpoint["matches"]

    after_cursor = checkpoint["after_cursor"] if checkpoint else SINCE
    matches = checkpoint["matches"] if checkpoint else []
    total_seen = checkpoint["total_seen"] if checkpoint else 0
    if checkpoint:
        print(f"    Resuming r/{subreddit} post scan from checkpoint "
              f"({len(matches)} matches so far, cursor={after_cursor})")

    pages = 0
    while True:
        batch = api_get(POSTS_SEARCH_URL, {
            "subreddit": subreddit,
            "sort": "asc",
            "limit": "auto",
            "fields": POST_FIELDS,
            "after": after_cursor,
            "before": UNTIL,
        })
        if batch is None:
            print(f"    Stopping r/{subreddit} post scan early due to repeated errors - "
                  f"checkpoint saved, re-run to resume.")
            save_checkpoint(subreddit, "posts",
                             {"after_cursor": after_cursor, "matches": matches,
                              "total_seen": total_seen, "done": False})
            break
        if not batch:
            print(f"    Reached end of date window for r/{subreddit}.")
            save_checkpoint(subreddit, "posts",
                             {"after_cursor": after_cursor, "matches": matches,
                              "total_seen": total_seen, "done": True})
            break

        for d in batch:
            total_seen += 1
            if d.get("distinguished") == "moderator":
                continue
            if is_relevant(d.get("title"), d.get("selftext")):
                matches.append(build_post_record(d, subreddit))

        try:
            after_cursor = max(int(d["created_utc"]) for d in batch if d.get("created_utc")) + 1
        except ValueError:
            break

        pages += 1
        if pages % 10 == 0:
            print(f"    r/{subreddit}: scanned {total_seen} posts, {len(matches)} relevant so far")
            save_checkpoint(subreddit, "posts",
                             {"after_cursor": after_cursor, "matches": matches,
                              "total_seen": total_seen, "done": False})

        if total_seen >= MAX_POSTS_TO_SCAN or after_cursor >= UNTIL:
            print(f"    r/{subreddit}: reached scan limit ({total_seen} posts / date window), stopping.")
            save_checkpoint(subreddit, "posts",
                             {"after_cursor": after_cursor, "matches": matches,
                              "total_seen": total_seen, "done": True})
            break

        time.sleep(DELAY_BETWEEN_REQUESTS)

    return matches


# ------------------- PHASE 2: PULL FULL COMMENT TREES -------------------
def build_comment_record(item, subreddit):
    # /comments/tree wraps each comment as {"kind": "t1", "data": {...}}
    d = item.get("data", item)
    return {
        "id": d.get("id"),
        "subreddit": subreddit,
        "body": d.get("body", ""),
        "author": d.get("author"),
        "parent_id": d.get("parent_id"),
        "link_id": d.get("link_id"),
        "score": d.get("score", 0),
        "created_utc": d.get("created_utc"),
        "distinguished": d.get("distinguished"),
    }


def collect_comments_for_posts(subreddit, posts, comment_budget):
    """Fetch comment trees for `posts`, biggest (by num_comments) first, stopping
    once this subreddit has collected `comment_budget` comments - this is how
    COMMENTS_PER_SUBREDDIT_BUDGET is enforced by main(). Checkpointed
    per-post so a resume never re-fetches a finished post.

    IMPORTANT: a post whose comment-tree fetch fails after all retries is
    SKIPPED, not treated as fatal - one huge/flaky thread must not silently
    kill collection for every post after it in the list. Skipped posts are
    recorded in `failed_post_ids` and reported in the run summary."""
    if comment_budget <= 0:
        checkpoint = load_checkpoint(subreddit, "comments")
        print(f"    Comment budget exhausted before reaching r/{subreddit} - "
              f"skipping new fetches (using whatever was already checkpointed).")
        if checkpoint:
            return checkpoint["comments"], checkpoint.get("failed_post_ids", [])
        return [], []

    checkpoint = load_checkpoint(subreddit, "comments")
    if checkpoint and checkpoint.get("done"):
        print(f"    Checkpoint marked complete for r/{subreddit} comments, using saved results.")
        return checkpoint["comments"], checkpoint.get("failed_post_ids", [])

    # Fetch highest-engagement posts first, so a limited budget buys the most
    # signal (match threads / big analysis posts) instead of being spent on
    # whichever relevant posts happened to be found earliest chronologically.
    posts_by_priority = sorted(posts, key=lambda p: p.get("num_comments", 0), reverse=True)

    done_post_ids = set(checkpoint["done_post_ids"]) if checkpoint else set()
    # .get() with a default: an existing checkpoint from before this field existed
    # (e.g. from an interrupted run) shouldn't crash a resume.
    failed_post_ids = list(checkpoint.get("failed_post_ids", [])) if checkpoint else []
    comments = checkpoint["comments"] if checkpoint else []
    if checkpoint:
        print(f"    Resuming r/{subreddit} comment collection "
              f"({len(done_post_ids)}/{len(posts)} posts already done)")

    def checkpoint_now(done):
        save_checkpoint(subreddit, "comments", {
            "done_post_ids": list(done_post_ids),
            "failed_post_ids": failed_post_ids,
            "comments": comments,
            "done": done,
        })

    for i, post in enumerate(posts_by_priority):
        if post["id"] in done_post_ids:
            continue

        remaining_slots = comment_budget - len(comments)
        if remaining_slots <= 0:
            print(f"    r/{subreddit}: hit its {comment_budget}-comment budget "
                  f"({len(comments)} collected) - stopping with "
                  f"{len(posts_by_priority) - i} post(s) left unfetched (still available "
                  f"on a future run if the budget is raised).")
            checkpoint_now(done=False)
            return comments, failed_post_ids

        tree = api_get(
            COMMENTS_TREE_URL,
            {"link_id": post["id"], "limit": min(MAX_COMMENTS_PER_POST, remaining_slots)},
            timeout=COMMENT_REQUEST_TIMEOUT,
        )
        done_post_ids.add(post["id"])  # attempted either way - never retried forever

        if tree is None:
            print(f"    ! Giving up on comments for post {post['id']} after retries - "
                  f"skipping it and continuing with the rest of r/{subreddit}.")
            failed_post_ids.append(post["id"])
            checkpoint_now(done=False)
            time.sleep(COMMENT_REQUEST_DELAY)
            continue

        for item in tree:
            if len(comments) >= comment_budget:
                break
            record = build_comment_record(item, subreddit)
            if record["author"] in BOT_AUTHORS or record["distinguished"] == "moderator":
                continue
            comments.append(record)

        if len(comments) >= comment_budget:
            print(f"    r/{subreddit}: hit its {comment_budget}-comment budget "
                  f"({len(comments)} collected) after post {post['id']}.")
            checkpoint_now(done=False)
            return comments, failed_post_ids

        if (i + 1) % 20 == 0 or (i + 1) == len(posts_by_priority):
            print(f"    r/{subreddit}: pulled comments for {i+1}/{len(posts_by_priority)} posts "
                  f"({len(comments)} comments total, {len(failed_post_ids)} posts skipped)")
            checkpoint_now(done=False)

        time.sleep(COMMENT_REQUEST_DELAY)

    checkpoint_now(done=True)
    return comments, failed_post_ids


# ------------------- CROATIA COMMENT LANGUAGE FILTER -------------------
def classify_croatia_comment_lang(comment):
    """Same comment-language rule as language analysis/comments_language_split.py."""
    body = (comment.get("body") or "").strip()
    if len(body) < MIN_CHARS_FOR_LANG:
        return "unknown"
    conf = CROATIA_LANG_DETECTOR.compute_language_confidence(body, CROATIA_NATIVE_LANG)
    return "native" if conf >= NATIVE_CONF_THRESHOLD else "english"


def keep_english_croatia_comments(comments):
    kept = []
    counts = {"english": 0, "native": 0, "unknown": 0}
    for comment in comments:
        lang = classify_croatia_comment_lang(comment)
        counts[lang] += 1
        if lang == "english":
            comment["lang"] = "english"
            kept.append(comment)

    discarded = counts["native"] + counts["unknown"]
    return kept, {
        "subreddit": "croatia",
        "method": "lingua two-language detector: English vs Croatian; same thresholds as language analysis/comments_language_split.py",
        "native_conf_threshold": NATIVE_CONF_THRESHOLD,
        "min_chars_for_lang": MIN_CHARS_FOR_LANG,
        "total_before_language_filter": len(comments),
        "kept_english": counts["english"],
        "discarded_total": discarded,
        "discarded_native": counts["native"],
        "discarded_unknown_or_short": counts["unknown"],
    }


def write_croatia_language_filter_summary(stats):
    path = os.path.join(OUTPUT_DIR, "croatia_comment_language_filter_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return path

# ------------------- MAIN -------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_posts = []
    all_comments = []
    summary = {}

    for subreddit in SUBREDDITS:
        print(f"\n=== r/{subreddit} ===")
        if not subreddit_exists(subreddit):
            print(f"  ! r/{subreddit} not found via Arctic-Shift's subreddit search. "
                  f"Check spelling/existence before relying on results.")
            summary[subreddit] = {"posts": 0, "comments": 0}
            continue

        print(f"  [Phase 1/2] Scanning r/{subreddit} for relevant posts...")
        posts = scan_subreddit_for_posts(subreddit)
        posts_path = os.path.join(OUTPUT_DIR, f"posts_{subreddit}.json")
        with open(posts_path, "w", encoding="utf-8") as f:
            json.dump(posts, f, ensure_ascii=False, indent=2)
        print(f"  -> Saved {len(posts)} relevant posts to {posts_path}")

        print(f"  [Phase 2/2] Fetching comment trees for r/{subreddit} "
              f"(per-subreddit budget: {COMMENTS_PER_SUBREDDIT_BUDGET})...")
        comments, failed_post_ids = collect_comments_for_posts(
            subreddit,
            posts,
            COMMENTS_PER_SUBREDDIT_BUDGET,
        )
        if subreddit.lower() == "croatia":
            comments, lang_stats = keep_english_croatia_comments(comments)
            lang_summary_path = write_croatia_language_filter_summary(lang_stats)
            print(f"  -> r/croatia English-language filter kept {lang_stats['kept_english']} "
                  f"of {lang_stats['total_before_language_filter']} comments; "
                  f"discarded {lang_stats['discarded_total']} "
                  f"({lang_stats['discarded_native']} native, "
                  f"{lang_stats['discarded_unknown_or_short']} unknown/short).")
            print(f"  -> Wrote Croatia language-filter summary to {lang_summary_path}")

        comments_path = os.path.join(OUTPUT_DIR, f"comments_{subreddit}.json")
        with open(comments_path, "w", encoding="utf-8") as f:
            json.dump(comments, f, ensure_ascii=False, indent=2)
        print(f"  -> Saved {len(comments)} comments to {comments_path}")
        if failed_post_ids:
            print(f"  ! {len(failed_post_ids)} post(s) had NO comments collected (gave up after "
                  f"retries): {failed_post_ids}")

        summary[subreddit] = {"posts": len(posts), "comments": len(comments),
                               "failed_posts": failed_post_ids}
        all_posts.extend(posts)
        all_comments.extend(comments)

    with open(os.path.join(OUTPUT_DIR, "all_posts.json"), "w", encoding="utf-8") as f:
        json.dump(all_posts, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, "all_comments.json"), "w", encoding="utf-8") as f:
        json.dump(all_comments, f, ensure_ascii=False, indent=2)

    print("\n===== SUMMARY =====")
    total_failed = 0
    for sub, counts in summary.items():
        failed = counts.get("failed_posts", [])
        total_failed += len(failed)
        note = f", {len(failed)} posts skipped (no comments)" if failed else ""
        print(f"  r/{sub}: {counts['posts']} posts, {counts['comments']} comments{note}")
    print(f"  TOTAL: {len(all_posts)} posts, {len(all_comments)} comments"
          f"{f', {total_failed} posts skipped overall' if total_failed else ''}")
    print(f"\nCombined files: data/all_posts.json, data/all_comments.json")
    print("If a subreddit was interrupted partway, just re-run - it resumes from checkpoint.")
    if total_failed:
        print("Posts skipped for comments are recorded per-subreddit in "
              "checkpoints/<sub>_comments_checkpoint.json under 'failed_post_ids' - "
              "worth noting as a data-completeness limitation in the report.")


if __name__ == "__main__":
    main()




"""
Comment-level language split for r/portugal & r/croatia, parallel to
language_split.py. Gathers the comment trees for the posts in
out/posts_<sub>.json, detects each comment's language, tags english/native/
unknown, and writes an English-only (VADER-ready) subset.

Usage:
    py "language analysis/comments_language_split.py"           # gather + split
    py "language analysis/comments_language_split.py" --report  # re-report cache
"""

import os
import sys
import json
import time
from collections import defaultdict

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, PARENT_DIR)
import reddit_scraper as rs  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "language_split", os.path.join(THIS_DIR, "language_split.py"))
ls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ls)

OUT_DIR = ls.OUT_DIR
SUBREDDITS = ls.SUBREDDITS
NATIVE_LANG = ls.NATIVE_LANG

PER_POST_LIMIT = rs.MAX_COMMENTS_PER_POST


def gather_comments(subreddit):
    posts_path = os.path.join(OUT_DIR, f"posts_{subreddit}.json")
    with open(posts_path, "r", encoding="utf-8") as f:
        posts = json.load(f)
    print(f"\n=== r/{subreddit}: gathering comments for {len(posts)} posts ===")

    by_id = {}
    failed = []
    for i, post in enumerate(posts, 1):
        tree = rs.api_get(
            rs.COMMENTS_TREE_URL,
            {"link_id": post["id"], "limit": PER_POST_LIMIT},
            timeout=rs.COMMENT_REQUEST_TIMEOUT,
        )
        if tree is None:
            failed.append(post["id"])
            time.sleep(rs.COMMENT_REQUEST_DELAY)
            continue
        for item in tree:
            rec = rs.build_comment_record(item, subreddit)
            if rec["author"] in rs.BOT_AUTHORS or rec["distinguished"] == "moderator":
                continue
            if not rec.get("id"):
                continue
            by_id[rec["id"]] = rec
        if i % 10 == 0 or i == len(posts):
            print(f"    {i}/{len(posts)} posts -> {len(by_id)} comments so far")
        time.sleep(rs.COMMENT_REQUEST_DELAY)

    if failed:
        print(f"    ! {len(failed)} post(s) had no comments fetched (gave up): {failed}")
    print(f"    -> r/{subreddit}: {len(by_id)} comments gathered.")
    return list(by_id.values())


def enrich(subreddit, comments, detector):
    native_lang = NATIVE_LANG[subreddit]
    for c in comments:
        body = (c.get("body") or "").strip()
        if len(body) < ls.MIN_CHARS_FOR_LANG:
            c["lang"] = "unknown"
        else:
            conf = detector.compute_language_confidence(body, native_lang)
            c["lang"] = "native" if conf >= ls.NATIVE_CONF_THRESHOLD else "english"
        off = ls.day_offset(c.get("created_utc"))
        c["day_offset"] = off
        c["phase"] = ls.phase_of(off)
    return comments


def summarize(subreddit, comments):
    by_lang = defaultdict(int)
    phase_lang = defaultdict(lambda: defaultdict(int))
    for c in comments:
        by_lang[c["lang"]] += 1
        phase_lang[c["phase"]][c["lang"]] += 1
    return {
        "subreddit": subreddit,
        "total_gathered": len(comments),
        "by_language": dict(by_lang),
        "by_phase_language": {ph: dict(lc) for ph, lc in phase_lang.items()},
        "kept_english": by_lang["english"],
    }


PHASE_ORDER = ["before", "match_day", "after", "unknown"]


def print_report(summaries):
    print("\n" + "=" * 64)
    print("COMMENT LANGUAGE-SPLIT REPORT")
    print("=" * 64)
    grand = defaultdict(int)
    for s in summaries:
        print(f"\nr/{s['subreddit']}")
        print(f"  total comments gathered : {s['total_gathered']}")
        bl = s["by_language"]
        print(f"  english      : {bl.get('english', 0)}")
        print(f"  mother-tongue: {bl.get('native', 0)}")
        print(f"  unknown/short: {bl.get('unknown', 0)}")
        print(f"  -> kept (English-only) : {s['kept_english']}")
        print(f"  by phase x language:")
        print(f"      {'phase':<10}{'english':>9}{'mother':>9}{'unknown':>9}{'total':>9}")
        for ph in PHASE_ORDER:
            lc = s["by_phase_language"].get(ph)
            if not lc:
                continue
            print(f"      {ph:<10}{lc.get('english',0):>9}{lc.get('native',0):>9}"
                  f"{lc.get('unknown',0):>9}{sum(lc.values()):>9}")
        for k, v in bl.items():
            grand[k] += v
    print("\n" + "-" * 64)
    tot = sum(s["total_gathered"] for s in summaries)
    print(f"COMBINED: {tot} comments gathered  |  "
          f"english={grand['english']}, mother-tongue={grand['native']}, "
          f"unknown={grand['unknown']}")
    print("=" * 64)


def main():
    report_only = "--report" in sys.argv
    detectors = ls.build_detectors()
    os.makedirs(OUT_DIR, exist_ok=True)
    summaries = []

    for sub in SUBREDDITS:
        all_path = os.path.join(OUT_DIR, f"comments_{sub}.json")
        if report_only:
            with open(all_path, "r", encoding="utf-8") as f:
                comments = json.load(f)
            print(f"r/{sub}: re-reporting from cache ({len(comments)} comments).")
        else:
            comments = gather_comments(sub)
            comments = enrich(sub, comments, detectors[sub])
            with open(all_path, "w", encoding="utf-8") as f:
                json.dump(comments, f, ensure_ascii=False, indent=2)
            en_only = [c for c in comments if c["lang"] == "english"]
            with open(os.path.join(OUT_DIR, f"comments_{sub}_en.json"), "w", encoding="utf-8") as f:
                json.dump(en_only, f, ensure_ascii=False, indent=2)

        summaries.append(summarize(sub, comments))

    with open(os.path.join(OUT_DIR, "comments_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"subreddits": summaries}, f, ensure_ascii=False, indent=2)

    print_report(summaries)
    if not report_only:
        print(f"\nWrote: {OUT_DIR}\\comments_*.json (+ *_en.json), comments_summary.json")


if __name__ == "__main__":
    main()

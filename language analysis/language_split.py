"""
Language-split analysis for r/portugal & r/croatia: how much of the on-topic
discussion around the Portugal-Croatia disallowed goal is written in the mother
tongue (Croatian/Portuguese) vs English. Side experiment; reads nothing from
../data and writes only to ./out.

Usage:
    py "language analysis/language_split.py"            # full run (hits the API)
    py "language analysis/language_split.py" --report   # re-report from ./out cache
"""

import os
import sys
import csv
import json
import time
import re
from collections import defaultdict
from datetime import datetime, timezone, timedelta, date

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, PARENT_DIR)
import reddit_scraper as rs  # noqa: E402
from lingua import Language, LanguageDetectorBuilder  # noqa: E402

# The two country subreddits (the main project uses r/PortugalCaralho instead;
# these general subs are where mother-tongue posting concentrates).
SUBREDDITS = ["portugal", "croatia"]

NATIVE_LANG = {
    "portugal": Language.PORTUGUESE,
    "croatia": Language.CROATIAN,
}

# Match-specific relevance terms in the mother tongue - the concepts from the
# English filters, translated. Kept match-specific so they don't match other
# games in the window; a hit here that the English filter misses is a real gain.
NATIVE_FILTERS = {
    "croatia": [
        re.compile(r"hrvatsk\w+.{0,40}portugal|portugal\w*.{0,40}hrvatsk\w+", re.IGNORECASE),
        re.compile(r"\bvatreni\b", re.IGNORECASE),
        re.compile(r"poni[sš]t\w*\s+(gol|pogod)\w*", re.IGNORECASE),
        re.compile(r"poluautomat\w*", re.IGNORECASE),
        re.compile(r"povezan\w*\s+lopt\w*", re.IGNORECASE),
    ],
    "portugal": [
        re.compile(r"cro[aá]cia.{0,40}portugal|portugal.{0,40}cro[aá]cia", re.IGNORECASE),
        # "seleção" intentionally excluded: polysemous ("etapas de seleção") and
        # over-matches generic national-team posts.
        re.compile(r"gol\w?\s+anulad\w*|golo\s+anulad\w*", re.IGNORECASE),
        re.compile(r"semiautom[aá]tic\w*", re.IGNORECASE),
        re.compile(r"bola\s+con[ei]tad\w*", re.IGNORECASE),
    ],
}

# Kickoff 2026-07-03 01:00 CEST; bin by fan-local (UTC+2) calendar day.
CEST = timezone(timedelta(hours=2))
MATCH_DAY = date(2026, 7, 3)

OUT_DIR = os.path.join(THIS_DIR, "out")

NATIVE_CONF_THRESHOLD = 0.60
MIN_CHARS_FOR_LANG = 12


def native_match(subreddit, title, selftext):
    text = f"{title or ''} {selftext or ''}"
    return any(pat.search(text) for pat in NATIVE_FILTERS[subreddit])


def scan_subreddit(subreddit):
    """Page through [SINCE, UNTIL] once, keeping posts that match either the
    English or the translated filter (deduped by id). Returns
    (total_scanned, kept_records)."""
    print(f"\n=== r/{subreddit} : scanning {_fmt(rs.SINCE)} -> {_fmt(rs.UNTIL)} ===")
    after = rs.SINCE
    total_seen = 0
    kept = {}
    pages = 0

    while True:
        batch = rs.api_get(rs.POSTS_SEARCH_URL, {
            "subreddit": subreddit,
            "sort": "asc",
            "limit": "auto",
            "fields": rs.POST_FIELDS,
            "after": after,
            "before": rs.UNTIL,
        })
        if batch is None:
            print("    ! repeated errors - stopping this subreddit early "
                  "(partial results).")
            break
        if not batch:
            print(f"    reached end of window ({total_seen} posts scanned).")
            break

        for d in batch:
            total_seen += 1
            title, selftext = d.get("title"), d.get("selftext")
            en = rs.is_relevant(title, selftext)
            nat = native_match(subreddit, title, selftext)
            if en or nat:
                rec = rs.build_post_record(d, subreddit)
                rec["match_en"] = bool(en)
                rec["match_native"] = bool(nat)
                kept[rec["id"]] = rec

        try:
            after = max(int(d["created_utc"]) for d in batch if d.get("created_utc")) + 1
        except ValueError:
            break

        pages += 1
        if pages % 10 == 0:
            print(f"    r/{subreddit}: scanned {total_seen}, kept {len(kept)} relevant so far")

        if total_seen >= rs.MAX_POSTS_TO_SCAN or after >= rs.UNTIL:
            print(f"    r/{subreddit}: reached scan limit / window end "
                  f"({total_seen} scanned).")
            break

        time.sleep(rs.DELAY_BETWEEN_REQUESTS)

    print(f"    -> r/{subreddit}: {len(kept)} relevant posts (of {total_seen} scanned).")
    return total_seen, list(kept.values())


def build_detectors():
    return {
        sub: LanguageDetectorBuilder.from_languages(Language.ENGLISH, NATIVE_LANG[sub]).build()
        for sub in SUBREDDITS
    }


def classify_lang(detector, native_lang, rec):
    text = f"{rec.get('title', '')} {rec.get('selftext', '')}".strip()
    if len(text) < MIN_CHARS_FOR_LANG:
        return "unknown"
    conf = detector.compute_language_confidence(text, native_lang)
    return "native" if conf >= NATIVE_CONF_THRESHOLD else "english"


def day_offset(created_utc):
    if not created_utc:
        return None
    d = datetime.fromtimestamp(int(created_utc), CEST).date()
    return (d - MATCH_DAY).days


def phase_of(offset):
    if offset is None:
        return "unknown"
    if offset < 0:
        return "before"
    if offset == 0:
        return "match_day"
    return "after"


def enrich(subreddit, records, detector):
    native_lang = NATIVE_LANG[subreddit]
    for rec in records:
        rec["lang"] = classify_lang(detector, native_lang, rec)
        off = day_offset(rec.get("created_utc"))
        rec["day_offset"] = off
        rec["phase"] = phase_of(off)
    return records


def summarize(subreddit, total_seen, records):
    en_only = sum(1 for r in records if r["match_en"] and not r["match_native"])
    native_only = sum(1 for r in records if r["match_native"] and not r["match_en"])
    both = sum(1 for r in records if r["match_en"] and r["match_native"])

    lang_counts = defaultdict(int)
    for r in records:
        lang_counts[r["lang"]] += 1

    phase_lang = defaultdict(lambda: defaultdict(int))
    for r in records:
        phase_lang[r["phase"]][r["lang"]] += 1

    per_day = defaultdict(lambda: defaultdict(int))
    for r in records:
        per_day[r["day_offset"]][r["lang"]] += 1

    return {
        "subreddit": subreddit,
        "total_scanned": total_seen,
        "total_relevant": len(records),
        "filter_provenance": {
            "english_only": en_only,
            "native_only": native_only,
            "both_filters": both,
        },
        "by_language": dict(lang_counts),
        "by_phase_language": {ph: dict(lc) for ph, lc in phase_lang.items()},
        "by_day_language": {
            (str(k) if k is not None else "unknown"): dict(v)
            for k, v in sorted(per_day.items(), key=lambda kv: (kv[0] is None, kv[0]))
        },
    }


PHASE_ORDER = ["before", "match_day", "after", "unknown"]
LANG_ORDER = ["english", "native", "unknown"]


def print_report(summaries):
    print("\n" + "=" * 68)
    print("LANGUAGE-SPLIT REPORT  (window: {} -> {}, match day 2026-07-03 CEST)".format(
        _fmt(rs.SINCE, dateonly=True), _fmt(rs.UNTIL, dateonly=True)))
    print("=" * 68)

    grand = defaultdict(int)
    grand_phase = defaultdict(lambda: defaultdict(int))
    for s in summaries:
        print(f"\nr/{s['subreddit']}")
        print(f"  posts scanned in window : {s['total_scanned']}")
        print(f"  relevant posts (union)  : {s['total_relevant']}")
        fp = s["filter_provenance"]
        print(f"    - English filter only : {fp['english_only']}")
        print(f"    - Native filter only  : {fp['native_only']}   "
              f"(<- posts the English filter MISSED)")
        print(f"    - matched by both     : {fp['both_filters']}")
        bl = s["by_language"]
        print(f"  by written language     : "
              f"english={bl.get('english', 0)}, "
              f"mother-tongue={bl.get('native', 0)}, "
              f"unknown={bl.get('unknown', 0)}")
        print(f"  by phase x language:")
        print(f"      {'phase':<10} {'english':>8} {'mother':>8} {'unknown':>8} {'total':>8}")
        for ph in PHASE_ORDER:
            lc = s["by_phase_language"].get(ph)
            if not lc:
                continue
            tot = sum(lc.values())
            print(f"      {ph:<10} {lc.get('english', 0):>8} {lc.get('native', 0):>8} "
                  f"{lc.get('unknown', 0):>8} {tot:>8}")
            for lang, n in lc.items():
                grand[(lang,)] += n
                grand_phase[ph][lang] += n

    print("\n" + "-" * 68)
    print("COMBINED (both subreddits)")
    total_all = sum(s["total_relevant"] for s in summaries)
    print(f"  total relevant posts    : {total_all}")
    print(f"  english={grand[('english',)]}, "
          f"mother-tongue={grand[('native',)]}, "
          f"unknown={grand[('unknown',)]}")
    print(f"  by phase x language:")
    print(f"      {'phase':<10} {'english':>8} {'mother':>8} {'unknown':>8} {'total':>8}")
    for ph in PHASE_ORDER:
        lc = grand_phase.get(ph)
        if not lc:
            continue
        tot = sum(lc.values())
        print(f"      {ph:<10} {lc.get('english', 0):>8} {lc.get('native', 0):>8} "
              f"{lc.get('unknown', 0):>8} {tot:>8}")
    print("=" * 68)


def write_outputs(summaries, records_by_sub):
    os.makedirs(OUT_DIR, exist_ok=True)
    for sub, records in records_by_sub.items():
        with open(os.path.join(OUT_DIR, f"posts_{sub}.json"), "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"window": {"since": rs.SINCE, "until": rs.UNTIL},
                   "match_day": MATCH_DAY.isoformat(),
                   "subreddits": summaries}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(OUT_DIR, "by_day.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subreddit", "day_offset", "phase", "english", "mother_tongue", "unknown", "total"])
        for s in summaries:
            for day_str, lc in s["by_day_language"].items():
                off = None if day_str == "unknown" else int(day_str)
                tot = sum(lc.values())
                w.writerow([s["subreddit"], day_str, phase_of(off),
                            lc.get("english", 0), lc.get("native", 0),
                            lc.get("unknown", 0), tot])
    print(f"\nWrote: {OUT_DIR}\\posts_*.json, summary.json, by_day.csv")


def _fmt(ts, dateonly=False):
    dt = datetime.fromtimestamp(ts, timezone.utc)
    return dt.strftime("%Y-%m-%d") if dateonly else dt.strftime("%Y-%m-%d %H:%MZ")


def main():
    report_only = "--report" in sys.argv
    detectors = build_detectors()
    summaries = []
    records_by_sub = {}

    for sub in SUBREDDITS:
        cache = os.path.join(OUT_DIR, f"posts_{sub}.json")
        if report_only:
            if not os.path.exists(cache):
                print(f"  ! --report but no cache at {cache}; run a full scan first.")
                continue
            with open(cache, "r", encoding="utf-8") as f:
                records = json.load(f)
            total_seen = -1
            print(f"r/{sub}: re-reporting from cache ({len(records)} posts).")
        else:
            total_seen, records = scan_subreddit(sub)
            records = enrich(sub, records, detectors[sub])

        records_by_sub[sub] = records
        summaries.append(summarize(sub, total_seen, records))

    if not summaries:
        print("Nothing to report.")
        return

    if not report_only:
        write_outputs(summaries, records_by_sub)
    print_report(summaries)


if __name__ == "__main__":
    main()

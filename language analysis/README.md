# Language-split analysis (side experiment)

A **separate** experiment from the main dataset in [`../data/`](../data/). It does
**not** read or write anything there — everything lands in [`./out/`](./out/).

## The question

For the sentiment analysis we need to decide whether to translate Croatian /
Portuguese comments or use a multilingual model. Before spending effort on that,
measure the thing that actually decides it: **how much relevant discussion in the
two country subreddits is in the mother tongue vs. English, across the 11-day
window around the match, and when does it peak?**

## Method

`language_split.py` targets **r/portugal** and **r/croatia** over the same date
window the main scraper uses (imported from `../reddit_scraper.py`:
`SINCE = 2026-06-28` → `UNTIL = 2026-07-08`, ~11 fan-local days, match on
2026-07-03).

For each subreddit it:

1. **Pages once** chronologically through the window (reusing the main scraper's
   `api_get` backoff/paging).
2. Applies **two relevance filters** to every post:
   - **English** — reused verbatim from `reddit_scraper.is_relevant`
     (team-pair regex + incident-entity regex).
   - **Translated** — the same concepts rewritten in the mother tongue
     (`NATIVE_FILTERS` in the script).
3. **Detects the written language** of each kept post with
   [`lingua`](https://github.com/pemistahl/lingua-py), restricted to
   `{English, mother-tongue}` — a two-language whitelist is far more accurate on
   short post titles than open-set detection.
4. **Bins by time** relative to the match: exact `day_offset` (CEST/UTC+2 day
   boundaries) and a coarse `phase` ∈ {`before`, `match_day`, `after`}.
5. **Reports** totals, filter provenance, and a language × time breakdown.

### Why one scan, not two literal searches

Arctic-Shift's server-side full-text search is down (see `../reddit_scraper.py`
docstring), so — exactly like the main scraper — both "searches" are **client-side
regex passes**. Running them over a **single** chronological scan means a post
caught by *both* filters is stored **once**, keyed by post id. That is how
"don't count duplicates twice" is guaranteed structurally rather than by a
post-hoc dedupe. Each post still carries `match_en` / `match_native` tags so the
report can show how many posts each filter contributes — in particular
**native-only** posts, i.e. ones the English filter would have missed.

### Two independent axes (don't conflate them)

- **Which filter matched** (`match_en` / `match_native`) — a property of the
  keyword set.
- **What language the post is written in** (`lang`) — decided independently by
  `lingua`.

A post can be English-language yet caught by the native filter (e.g. an English
post that says "Seleção"), or vice-versa. Both are reported.

## Translated filters (best-effort — review before trusting recall)

Kept deliberately **match-specific**; generic football words (`árbitro`,
`ofsajd`, `impedimento` on their own) are omitted because within an 11-day window
they also match other games. Player names (Gvardiol/Pašalić/Matanović) and Latin
terms ("connected ball", "semi-automated offside") are language-neutral and
already in the English filter, so a **native-only** match here is genuinely a
post the English filter missed.

| Concept | Croatian (r/croatia) | Portuguese (r/portugal) |
|---|---|---|
| team pairing | Hrvatska ↔ Portugal | Croácia ↔ Portugal |
| national team | Vatreni | — (see note) |
| disallowed goal | poništen gol / pogodak | gol(o) anulado |
| semi-automated (offside) | poluautomatsko (zaleđe) | (impedimento) semiautomático |
| connected ball | povezana lopta | bola conectada / conetada |

> **Note on national-team nicknames.** Croatian `Vatreni` is a low-ambiguity
> proper nickname and is kept. Portuguese `Seleção` was **removed** after a spot
> check: it is polysemous (`etapas de seleção` = a recruitment *selection
> process*) and also matched generic national-team / Ronaldo posts unrelated to
> the disallowed goal — it inflated the r/portugal native-only count with false
> positives. Only match-specific Portuguese terms are kept.

Edit `NATIVE_FILTERS` in `language_split.py` to extend recall.

## Run

```bash
# full run (hits the Arctic-Shift API; a few minutes, throttled + resumable-ish)
py "language analysis/language_split.py"

# re-print the report from cached ./out/posts_*.json without re-scanning
py "language analysis/language_split.py" --report
```

Requires `lingua-language-detector` (`py -m pip install lingua-language-detector`)
and `requests` (already used by the main scraper).

## Output (`./out/`)

- `posts_<sub>.json` — every kept post + `match_en`, `match_native`, `lang`,
  `day_offset`, `phase`.
- `by_day.csv` — per `(subreddit, day_offset)` counts split by language.
- `summary.json` — all aggregate numbers.
- A text report to stdout (totals, filter provenance, phase × language).

## Limitations to disclose

- **r/portugal ≠ r/PortugalCaralho.** This experiment uses the general country
  subs (where mother-tongue posting concentrates); the main project uses
  r/PortugalCaralho. `SUBREDDITS` is a one-line change.
- **Translated filters are hand-written** and non-exhaustive; native-only counts
  are a *lower bound* on missed native content.
- **`lingua` on short titles** can mislabel; posts under 12 chars are `unknown`,
  and the 0.60 confidence cut is tunable (`NATIVE_CONF_THRESHOLD`).
- **CEST = UTC+2** is assumed for "day of the match" boundaries.
- Post-level only. A parallel comment-level split would need the comment trees
  (out of scope here; the main scraper already collects those).

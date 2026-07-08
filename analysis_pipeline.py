"""
End-to-end Reddit analysis pipeline for the WSA project.

The script is intentionally data-driven: it reads every data/posts_*.json and
data/comments_*.json file it finds, so you can rerun the scraper with a changed
subreddit list and then rerun this pipeline without editing analysis code.
Subreddits with too little usable English data, currently r/portugal, can be
excluded by default or via --exclude-subreddit.

Outputs:
  output/analysis_posts.csv
  output/analysis_comments.csv
  output/reply_edges.csv
  output/network_summary.json
  output/centrality_top_users.csv
  output/user_communities.csv
  output/comment_sentiment.csv
  output/sentiment_method_comparison.json
  output/sentiment_by_subreddit.csv
  output/sentiment_by_community.csv
  output/entities_by_sentiment.csv

Plotting is intentionally NOT done here. This script only computes and stores
data. Run make_report.py afterwards to render figures/ and LaTeX tables/ from
these output files.

Course mapping:
  - Data preparation: Lab 1 / Lab 2 style structured social data handling.
  - Reply graph + metrics: Lab 3 and lectures 03-06.
  - Louvain/modularity/assortativity: Lab 4 and lectures 07-08.
  - VADER polarity: Lab 5 and lectures 09-10. AFINN is included only as a
    superficial cross-check, not as the main sentiment model.
  - Entity extraction/NER: Lab 6 and lecture 11. spaCy is optional here; the
    script also counts project-specific entities with regex because football
    names/VAR terms are easy for generic NER to miss.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_OUTPUT_DIR = ROOT / "output"
DEFAULT_EXCLUDED_SUBREDDITS = {"portugal", "portugalcaralho"}
CROATIA_LANGUAGE_SUMMARY = "croatia_comment_language_filter_summary.json"

DELETED_BODIES = {"", "[deleted]", "[removed]", "deleted", "removed"}
DELETED_AUTHORS = {"", "[deleted]", "AutoModerator"}

ENTITY_PATTERNS = {
    "Portugal": r"\bportugal|portuguese\b",
    "Croatia": r"\bcroatia|croatian\b",
    "VAR": r"\bVAR\b|video assistant referee",
    "FIFA": r"\bFIFA\b",
    "Referee": r"\bref(?:eree)?s?\b|officials?\b",
    "Offside": r"\boffside\b",
    "Connected ball": r"connected ball|chip.{0,20}ball|ball.{0,20}chip|semi-automated offside",
    "Gvardiol": r"\bgvardiol\b",
    "Pasalic": r"\bpa[sš]ali[cć]\b",
    "Matanovic": r"\bmatanovi[cć]\b",
}


def require_dependencies():
    missing = []
    try:
        import pandas as pd  # noqa: F401
    except ImportError:
        missing.append("pandas")
    try:
        import networkx as nx  # noqa: F401
    except ImportError:
        missing.append("networkx")
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # noqa: F401
    except ImportError:
        missing.append("vaderSentiment")
    try:
        from afinn import Afinn  # noqa: F401
    except ImportError:
        missing.append("afinn")

    if missing:
        packages = " ".join(missing)
        raise SystemExit(
            "Missing required package(s): "
            f"{packages}\nInstall them with: py -3 -m pip install -r requirements.txt"
        )


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def utc_date(ts):
    if ts is None or (isinstance(ts, float) and math.isnan(ts)):
        return ""
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return ""


def strip_reddit_prefix(value):
    if value is None:
        return ""
    value = str(value)
    return value.split("_", 1)[1] if "_" in value else value


def clean_text(value):
    if value is None:
        return ""
    return str(value).replace("\u0000", "").strip()


def sentiment_label(compound):
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def discover_json_files(data_dir: Path, prefix: str):
    files = []
    for path in sorted(data_dir.glob(f"{prefix}_*.json")):
        if path.name in {f"{prefix}_all.json", "all_posts.json", "all_comments.json"}:
            continue
        files.append(path)
    return files


def load_posts(data_dir: Path, excluded_subreddits):
    records = []
    for path in discover_json_files(data_dir, "posts"):
        for post in load_json(path):
            post_id = str(post.get("id", "")).strip()
            if not post_id:
                continue
            subreddit = str(post.get("subreddit", "")).lower()
            if subreddit in excluded_subreddits:
                continue
            records.append(
                {
                    "post_id": post_id,
                    "post_fullname": f"t3_{post_id}",
                    "post_subreddit": post.get("subreddit", ""),
                    "post_title": clean_text(post.get("title", "")),
                    "post_selftext": clean_text(post.get("selftext", "")),
                    "post_author": post.get("author") or "",
                    "post_score": post.get("score", 0),
                    "post_created_utc": post.get("created_utc"),
                    "post_created_iso": utc_date(post.get("created_utc")),
                    "post_num_comments": post.get("num_comments", 0),
                    "post_flair": post.get("link_flair_text") or "",
                    "post_permalink": post.get("permalink", ""),
                    "source_file": path.name,
                }
            )
    return records


def load_comments(data_dir: Path, posts_by_id, excluded_subreddits):
    records = []
    for path in discover_json_files(data_dir, "comments"):
        for comment in load_json(path):
            comment_id = str(comment.get("id", "")).strip()
            author = str(comment.get("author") or "").strip()
            body = clean_text(comment.get("body", ""))
            if not comment_id or author in DELETED_AUTHORS or body.lower() in DELETED_BODIES:
                continue
            comment_subreddit = str(comment.get("subreddit", "")).lower()
            if comment_subreddit in excluded_subreddits:
                continue
            comment_lang = str(comment.get("lang", "") or "").lower()
            if comment_subreddit == "croatia" and comment_lang and comment_lang != "english":
                continue

            link_id = str(comment.get("link_id", "")).strip()
            post_id = strip_reddit_prefix(link_id)
            post = posts_by_id.get(post_id, {})
            post_subreddit = str(post.get("post_subreddit", comment.get("subreddit", ""))).lower()
            if post_subreddit in excluded_subreddits:
                continue
            if post_subreddit == "croatia" and comment_lang and comment_lang != "english":
                continue

            records.append(
                {
                    "comment_id": comment_id,
                    "comment_fullname": f"t1_{comment_id}",
                    "body": body,
                    "comment_author": author,
                    "parent_id": comment.get("parent_id", ""),
                    "link_id": link_id,
                    "post_id": post_id,
                    "comment_subreddit": comment.get("subreddit", ""),
                    "comment_lang": comment.get("lang", ""),
                    "post_subreddit": post.get("post_subreddit", comment.get("subreddit", "")),
                    "post_author": post.get("post_author", ""),
                    "post_title": post.get("post_title", ""),
                    "post_flair": post.get("post_flair", ""),
                    "comment_score": comment.get("score", 0),
                    "comment_created_utc": comment.get("created_utc"),
                    "comment_created_iso": utc_date(comment.get("created_utc")),
                    "source_file": path.name,
                }
            )
    return records


def write_csv(path: Path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare_data(data_dir: Path, output_dir: Path, excluded_subreddits):
    posts = load_posts(data_dir, excluded_subreddits)
    posts_by_id = {post["post_id"]: post for post in posts}
    comments = load_comments(data_dir, posts_by_id, excluded_subreddits)

    write_csv(output_dir / "analysis_posts.csv", posts)
    write_csv(output_dir / "analysis_comments.csv", comments)

    return posts, comments


def write_scope_summary(data_dir: Path, output_dir: Path, excluded_subreddits):
    summary = {
        "excluded_subreddits": sorted(excluded_subreddits),
        "croatia_policy": (
            "r/croatia is retained only as an English-filtered small comparison point. "
            "If Croatia comments contain a lang field, analysis_pipeline.py keeps only lang=english."
        ),
    }
    croatia_summary_path = data_dir / CROATIA_LANGUAGE_SUMMARY
    if croatia_summary_path.exists():
        summary["croatia_language_filter"] = load_json(croatia_summary_path)
    write_json(output_dir / "data_scope_summary.json", summary)


def build_reply_edges(comments, posts_by_id):
    comment_author_by_fullname = {
        row["comment_fullname"]: row["comment_author"]
        for row in comments
        if row.get("comment_fullname") and row.get("comment_author")
    }
    post_author_by_fullname = {
        row["post_fullname"]: row["post_author"]
        for row in posts_by_id.values()
        if row.get("post_fullname") and row.get("post_author")
    }

    edges = []
    skipped = Counter()
    for row in comments:
        source = row["comment_author"]
        parent_id = str(row.get("parent_id") or "")
        if parent_id.startswith("t1_"):
            target = comment_author_by_fullname.get(parent_id)
            parent_type = "comment"
        elif parent_id.startswith("t3_"):
            target = post_author_by_fullname.get(parent_id)
            parent_type = "post"
        else:
            target = None
            parent_type = "unknown"

        if not target:
            skipped["missing_parent_author"] += 1
            continue
        if source == target:
            skipped["self_loop"] += 1
            continue

        edges.append(
            {
                "source": source,
                "target": target,
                "weight": 1,
                "comment_id": row["comment_id"],
                "post_id": row["post_id"],
                "parent_id": parent_id,
                "parent_type": parent_type,
                "subreddit": row["post_subreddit"],
                "created_utc": row["comment_created_utc"],
            }
        )

    return edges, skipped


def graph_from_edges(edges):
    import networkx as nx

    directed = nx.DiGraph()
    for edge in edges:
        source = edge["source"]
        target = edge["target"]
        subreddit = edge.get("subreddit", "")
        if directed.has_edge(source, target):
            directed[source][target]["weight"] += 1
            directed[source][target]["comments"] += 1
            directed[source][target]["subreddits"].add(subreddit)
        else:
            directed.add_edge(
                source,
                target,
                weight=1,
                comments=1,
                subreddits={subreddit} if subreddit else set(),
            )

    for _, _, data in directed.edges(data=True):
        data["subreddits"] = ",".join(sorted(data["subreddits"]))

    undirected = directed.to_undirected()
    return directed, undirected


def user_subreddit_attributes(comments, posts):
    counts = defaultdict(Counter)
    flair_counts = defaultdict(Counter)
    for row in comments:
        author = row["comment_author"]
        if row.get("post_subreddit"):
            counts[author][row["post_subreddit"]] += 1
        if row.get("post_flair"):
            flair_counts[author][row["post_flair"]] += 1

    # Post authors who received replies but never commented are still nodes in the
    # reply graph. Attribute them to the subreddit/flair of the post they wrote so
    # they are not left as a meaningless "unknown" group in the mixing matrices.
    for post in posts:
        author = post.get("post_author")
        if not author:
            continue
        if post.get("post_subreddit"):
            counts[author][post["post_subreddit"]] += 1
        if post.get("post_flair"):
            flair_counts[author][post["post_flair"]] += 1

    attrs = {}
    for author, counter in counts.items():
        attrs[author] = {
            "dominant_subreddit": counter.most_common(1)[0][0],
            "comment_count": sum(counter.values()),
            "dominant_flair": flair_counts[author].most_common(1)[0][0] if flair_counts[author] else "",
        }
    return attrs


def giant_component(graph):
    import networkx as nx

    if graph.number_of_nodes() == 0:
        return graph.copy()
    components = list(nx.connected_components(graph))
    if not components:
        return graph.copy()
    largest = max(components, key=len)
    return graph.subgraph(largest).copy()


def run_network_analysis(edges, comments, posts, output_dir: Path):
    import networkx as nx

    directed, undirected = graph_from_edges(edges)
    user_attrs = user_subreddit_attributes(comments, posts)
    nx.set_node_attributes(directed, user_attrs)
    nx.set_node_attributes(undirected, user_attrs)

    graph = giant_component(undirected)
    graph.remove_nodes_from(list(nx.isolates(graph)))

    degree_c = nx.degree_centrality(graph) if graph.number_of_nodes() > 1 else {}
    closeness_c = nx.closeness_centrality(graph) if graph.number_of_nodes() > 1 else {}
    if graph.number_of_nodes() > 2500:
        betweenness_c = nx.betweenness_centrality(graph, k=500, seed=42)
        betweenness_mode = "approximate_k_500"
    else:
        betweenness_c = nx.betweenness_centrality(graph)
        betweenness_mode = "exact"

    communities = []
    modularity = None
    if graph.number_of_edges() > 0:
        communities = list(nx.community.louvain_communities(graph, weight="weight", seed=42))
        modularity = nx.community.modularity(graph, communities, weight="weight")

    user_to_community = {}
    for idx, community in enumerate(communities):
        for user in community:
            user_to_community[user] = idx

    centrality_rows = []
    for user in graph.nodes:
        attrs = user_attrs.get(user, {})
        centrality_rows.append(
            {
                "user": user,
                "degree": graph.degree(user),
                "degree_centrality": degree_c.get(user, 0.0),
                "closeness_centrality": closeness_c.get(user, 0.0),
                "betweenness_centrality": betweenness_c.get(user, 0.0),
                "community": user_to_community.get(user, ""),
                "dominant_subreddit": attrs.get("dominant_subreddit", ""),
                "dominant_flair": attrs.get("dominant_flair", ""),
                "comment_count": attrs.get("comment_count", 0),
            }
        )

    centrality_rows.sort(key=lambda row: row["betweenness_centrality"], reverse=True)
    write_csv(output_dir / "centrality_top_users.csv", centrality_rows[:100])
    write_csv(output_dir / "all_user_centrality.csv", centrality_rows)

    community_rows = []
    for user, community in sorted(user_to_community.items(), key=lambda item: (item[1], item[0])):
        attrs = user_attrs.get(user, {})
        community_rows.append(
            {
                "user": user,
                "community": community,
                "dominant_subreddit": attrs.get("dominant_subreddit", ""),
                "dominant_flair": attrs.get("dominant_flair", ""),
                "comment_count": attrs.get("comment_count", 0),
            }
        )
    write_csv(output_dir / "user_communities.csv", community_rows)

    # Attribute assortativity (Lab 4 / Newman): do users mostly reply to users of
    # the same subreddit / flair? Positive => same-attribute homophily.
    assortativity = {}
    for attr in ["dominant_subreddit", "dominant_flair"]:
        values = nx.get_node_attributes(graph, attr)
        if len(set(v for v in values.values() if v)) > 1:
            try:
                assortativity[attr] = nx.attribute_assortativity_coefficient(graph, attr)
            except Exception as exc:  # NetworkX can fail on degenerate attribute mixes.
                assortativity[attr] = f"not_computable: {exc}"
        else:
            assortativity[attr] = "not_computable"

    # Degree assortativity (Lab 3 exercise): do high-degree users reply to other
    # high-degree users (positive) or to low-degree users (negative)?
    if graph.number_of_edges() > 0:
        try:
            degree_assortativity = nx.degree_assortativity_coefficient(graph)
        except Exception as exc:
            degree_assortativity = f"not_computable: {exc}"
    else:
        degree_assortativity = "not_computable"

    summary = {
        "directed_nodes": directed.number_of_nodes(),
        "directed_edges": directed.number_of_edges(),
        "undirected_nodes": undirected.number_of_nodes(),
        "undirected_edges": undirected.number_of_edges(),
        "giant_component_nodes": graph.number_of_nodes(),
        "giant_component_edges": graph.number_of_edges(),
        "density": nx.density(graph) if graph.number_of_nodes() > 1 else 0,
        "connected_components": nx.number_connected_components(undirected) if undirected.number_of_nodes() else 0,
        "communities": len(communities),
        "modularity": modularity,
        "attribute_assortativity": assortativity,
        "degree_assortativity": degree_assortativity,
        "betweenness_mode": betweenness_mode,
    }
    write_json(output_dir / "network_summary.json", summary)

    try:
        nx.write_graphml(graph, output_dir / "reply_graph_giant_component.graphml")
    except TypeError:
        pass

    return {
        "graph": graph,
        "centrality_rows": centrality_rows,
        "user_to_community": user_to_community,
        "attribute_assortativity": assortativity,
        "degree_assortativity": degree_assortativity,
        "summary": summary,
    }


def run_sentiment(comments, output_dir: Path):
    import pandas as pd
    from afinn import Afinn
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    afinn = Afinn()
    rows = []
    for row in comments:
        scores = analyzer.polarity_scores(row["body"])
        compound = scores["compound"]
        afinn_score = afinn.score(row["body"])
        enriched = dict(row)
        enriched.update(
            {
                "vader_neg": scores["neg"],
                "vader_neu": scores["neu"],
                "vader_pos": scores["pos"],
                "vader_compound": compound,
                "sentiment_label": sentiment_label(compound),
                "afinn_score": afinn_score,
                "afinn_label": "positive" if afinn_score > 0 else "negative" if afinn_score < 0 else "neutral",
            }
        )
        rows.append(enriched)

    write_csv(output_dir / "comment_sentiment.csv", rows)

    if rows:
        df = pd.DataFrame(rows)
        comparison = {
            "purpose": (
                "AFINN is used only as a superficial cross-check against VADER. "
                "VADER remains the main method because it is better suited to short informal social-media text."
            ),
            "comments": int(len(df)),
            "vader_avg_compound": float(df["vader_compound"].mean()),
            "afinn_avg_score": float(df["afinn_score"].mean()),
            "vader_afinn_pearson_correlation": float(df["vader_compound"].corr(df["afinn_score"])),
            "same_positive_neutral_negative_label_share": float((df["sentiment_label"] == df["afinn_label"]).mean()),
            "interpretation_hint": (
                "If the correlation is positive and the broad labels often agree, report that AFINN broadly supports "
                "the VADER pattern. Prefer VADER for final discussion because it handles social-media cues better."
            ),
        }
    else:
        comparison = {"comments": 0, "purpose": "No comments available for sentiment comparison."}
    write_json(output_dir / "sentiment_method_comparison.json", comparison)
    return rows


def aggregate_sentiment(rows, group_field):
    buckets = defaultdict(lambda: Counter({"positive": 0, "neutral": 0, "negative": 0}))
    compounds = defaultdict(list)
    for row in rows:
        key = row.get(group_field) or "unknown"
        buckets[key][row["sentiment_label"]] += 1
        compounds[key].append(float(row["vader_compound"]))

    out = []
    for key, counts in sorted(buckets.items(), key=lambda item: str(item[0])):
        total = sum(counts.values())
        out.append(
            {
                group_field: key,
                "comments": total,
                "positive": counts["positive"],
                "neutral": counts["neutral"],
                "negative": counts["negative"],
                "positive_pct": counts["positive"] / total if total else 0,
                "neutral_pct": counts["neutral"] / total if total else 0,
                "negative_pct": counts["negative"] / total if total else 0,
                "avg_vader_compound": sum(compounds[key]) / len(compounds[key]) if compounds[key] else 0,
            }
        )
    return out


def enrich_with_communities(sentiment_rows, user_to_community, output_dir: Path):
    rows = []
    for row in sentiment_rows:
        enriched = dict(row)
        enriched["community"] = user_to_community.get(row["comment_author"], "")
        rows.append(enriched)

    by_subreddit = aggregate_sentiment(rows, "post_subreddit")
    by_community = aggregate_sentiment(rows, "community")
    write_csv(output_dir / "sentiment_by_subreddit.csv", by_subreddit)
    write_csv(output_dir / "sentiment_by_community.csv", by_community)

    day_rows = []
    for row in rows:
        iso = row.get("comment_created_iso") or ""
        day = iso[:10] if len(iso) >= 10 else "unknown"
        row["comment_day"] = day
        day_rows.append(row)
    write_csv(output_dir / "sentiment_over_time.csv", aggregate_sentiment(day_rows, "comment_day"))
    write_csv(output_dir / "combined_comments.csv", rows)

    return rows, by_subreddit, by_community


def load_spacy_model():
    try:
        import spacy
    except ImportError:
        return None
    for model_name in ["en_core_web_sm", "en_core_web_md", "en_core_web_lg"]:
        try:
            return spacy.load(model_name)
        except OSError:
            continue
    return None


def extract_entities(rows, output_dir: Path, use_spacy: bool):
    compiled = {
        label: re.compile(pattern, flags=re.IGNORECASE)
        for label, pattern in ENTITY_PATTERNS.items()
    }
    nlp = load_spacy_model() if use_spacy else None

    entity_rows = []
    for row in rows:
        text = row["body"]
        found = set()
        for label, pattern in compiled.items():
            if pattern.search(text):
                found.add(label)

        if nlp is not None:
            doc = nlp(text[:100000])
            for ent in doc.ents:
                if ent.label_ in {"PERSON", "ORG", "GPE", "NORP", "EVENT"}:
                    found.add(ent.text.strip())

        for entity in sorted(found):
            entity_rows.append(
                {
                    "comment_id": row["comment_id"],
                    "entity": entity,
                    "sentiment_label": row["sentiment_label"],
                    "vader_compound": row["vader_compound"],
                    "post_subreddit": row["post_subreddit"],
                    "community": row.get("community", ""),
                }
            )

    write_csv(output_dir / "comment_entities.csv", entity_rows)

    grouped = defaultdict(lambda: Counter({"positive": 0, "neutral": 0, "negative": 0}))
    compounds = defaultdict(list)
    for row in entity_rows:
        entity = row["entity"]
        grouped[entity][row["sentiment_label"]] += 1
        compounds[entity].append(float(row["vader_compound"]))

    summary = []
    for entity, counts in grouped.items():
        total = sum(counts.values())
        summary.append(
            {
                "entity": entity,
                # One count per comment that mentions the entity (deduplicated per
                # comment above), not the raw number of textual occurrences.
                "comments_mentioning": total,
                "positive": counts["positive"],
                "neutral": counts["neutral"],
                "negative": counts["negative"],
                "avg_vader_compound": sum(compounds[entity]) / len(compounds[entity]),
            }
        )
    summary.sort(key=lambda row: row["comments_mentioning"], reverse=True)
    write_csv(output_dir / "entities_by_sentiment.csv", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Reddit network + VADER sentiment analysis.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-spacy", action="store_true", help="Skip spaCy NER and use regex entities only.")
    parser.add_argument(
        "--exclude-subreddit",
        action="append",
        default=sorted(DEFAULT_EXCLUDED_SUBREDDITS),
        help="Subreddit to ignore during analysis. Defaults: portugal and PortugalCaralho. Can be repeated.",
    )
    args = parser.parse_args()

    require_dependencies()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    excluded_subreddits = {sub.lower().removeprefix("r/") for sub in args.exclude_subreddit}
    write_scope_summary(args.data_dir, args.output_dir, excluded_subreddits)
    posts, comments = prepare_data(args.data_dir, args.output_dir, excluded_subreddits)
    posts_by_id = {post["post_id"]: post for post in posts}
    edges, skipped = build_reply_edges(comments, posts_by_id)
    write_csv(args.output_dir / "reply_edges.csv", edges)
    write_json(args.output_dir / "reply_edge_skips.json", skipped)

    network_result = run_network_analysis(edges, comments, posts, args.output_dir)
    sentiment_rows = run_sentiment(comments, args.output_dir)
    combined_rows, _by_subreddit, _by_community = enrich_with_communities(
        sentiment_rows,
        network_result["user_to_community"],
        args.output_dir,
    )
    extract_entities(combined_rows, args.output_dir, use_spacy=not args.no_spacy)

    print("Analysis complete.")
    print(f"Posts: {len(posts)}")
    print(f"Comments: {len(comments)}")
    print(f"Reply edges: {len(edges)}")
    print(f"Skipped reply edges: {dict(skipped)}")
    print(f"Excluded subreddits: {sorted(excluded_subreddits)}")
    print(f"Output directory: {args.output_dir}")
    print("Now render figures/tables with: python make_report.py")


if __name__ == "__main__":
    main()

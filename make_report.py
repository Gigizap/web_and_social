"""
Standalone reporting script for the WSA project.

This script does NO analysis of its own: it only *reads* the artifacts that
analysis_pipeline.py has already written to output/, computes some descriptive
statistics about the initial data, and renders all figures + LaTeX tables.

Separation of concerns:
  analysis_pipeline.py  ->  computes + stores everything in output/ (the logic)
  make_report.py        ->  reads output/ and produces figures/ + tables/ (the views)

Run it after the pipeline:
    conda activate SOCIAL
    python analysis_pipeline.py      # produces output/*
    python make_report.py            # produces figures/* and tables/*

Inputs (from output/):
    analysis_posts.csv, analysis_comments.csv          (initial data)
    comment_sentiment.csv                              (per-comment VADER + AFINN)
    sentiment_by_subreddit.csv, sentiment_by_community.csv, sentiment_over_time.csv
    entities_by_sentiment.csv
    all_user_centrality.csv                            (degree/centrality/community)
    network_summary.json, sentiment_method_comparison.json
    reply_graph_giant_component.graphml                (giant component + node attrs)

Outputs:
    figures/*.png    all charts
    tables/*.tex     LaTeX tables
    output/dataset_stats.json   descriptive stats about the initial data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: only save files, never open a window
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "output"
DEFAULT_FIGURES_DIR = ROOT / "figures"
DEFAULT_TABLES_DIR = ROOT / "tables"

# Fixed, colour-blind-friendly sentiment colours reused across every chart so the
# same colour always means the same thing.
SENTIMENT_COLORS = {"negative": "#d62728", "neutral": "#7f7f7f", "positive": "#2ca02c"}
# A stable qualitative palette for subreddits (pies + anywhere subreddits appear).
SUBREDDIT_PALETTE = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860"]


# --------------------------------------------------------------------------- #
# small IO helpers
# --------------------------------------------------------------------------- #
def read_csv(path: Path):
    if not path.exists():
        print(f"  ! skipping (missing): {path.name}")
        return None
    return pd.read_csv(path)


def read_json(path: Path):
    if not path.exists():
        print(f"  ! skipping (missing): {path.name}")
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig, figures_dir: Path, name: str, caption: str | None = None, tight_bbox=False):
    if caption:
        fig.text(0.5, 0.01, caption, ha="center", va="bottom", fontsize=8)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight" if tight_bbox else None)
    plt.close(fig)
    print(f"  -> figures/{name}")


def save_table(df: pd.DataFrame, tables_dir: Path, name: str, caption: str, label: str):
    tables_dir.mkdir(parents=True, exist_ok=True)
    body = df.to_latex(
        index=False, escape=True,
        column_format="l" + "r" * (df.shape[1] - 1),
        float_format=lambda v: f"{v:g}",  # drop trailing zeros: 0.064000 -> 0.064
    )
    tex = (
        "\\begin{table}[ht]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        f"{body}"
        "\\end{table}\n"
    )
    (tables_dir / name).write_text(tex, encoding="utf-8")
    print(f"  -> tables/{name}")


def stacked_from_pct(ax, labels, rows):
    """Stacked bars from pre-aggregated *_pct columns (shares that sum to 1)."""
    negative = [r["negative_pct"] for r in rows]
    neutral = [r["neutral_pct"] for r in rows]
    positive = [r["positive_pct"] for r in rows]
    ax.bar(labels, negative, label="negative", color=SENTIMENT_COLORS["negative"])
    ax.bar(labels, neutral, bottom=negative, label="neutral", color=SENTIMENT_COLORS["neutral"])
    ax.bar(
        labels, positive,
        bottom=[n + u for n, u in zip(negative, neutral)],
        label="positive", color=SENTIMENT_COLORS["positive"],
    )


# --------------------------------------------------------------------------- #
# 1. initial-data descriptive stats  (pies, per-day volume, basic distributions)
# --------------------------------------------------------------------------- #
def initial_data_report(posts, comments, output_dir, figures_dir, tables_dir):
    print("Initial-data stats...")
    stats = {}

    # --- headline counts ---
    stats["n_posts"] = int(len(posts))
    stats["n_comments"] = int(len(comments))
    stats["n_unique_comment_authors"] = int(comments["comment_author"].nunique())
    stats["n_unique_post_authors"] = int(posts["post_author"].replace("", pd.NA).dropna().nunique())

    # --- per-subreddit breakdown ---
    posts_by_sub = posts["post_subreddit"].value_counts()
    comments_by_sub = comments["post_subreddit"].value_counts()

    # Pie: share of POSTS per subreddit.
    _pie(posts_by_sub, "Posts per subreddit", figures_dir, "initial_posts_by_subreddit.png")
    # Pie: share of COMMENTS per subreddit.
    _pie(comments_by_sub, "Comments per subreddit", figures_dir, "initial_comments_by_subreddit.png")

    # --- relevant comments per day (days on the x-axis) ---
    days = pd.to_datetime(comments["comment_created_iso"], errors="coerce").dt.date
    per_day = days.value_counts().sort_index()
    per_day = per_day[per_day.index.notna()]
    if not per_day.empty:
        fig, ax = plt.subplots(figsize=(max(8, len(per_day) * 0.5), 5))
        ax.bar([str(d) for d in per_day.index], per_day.values, color="#4c72b0")
        ax.set_ylabel("Number of comments")
        ax.set_xlabel("Day")
        ax.set_title("Relevant Comments per Day")
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")
        fig.tight_layout()
        save_fig(fig, figures_dir, "initial_comments_per_day.png")
        stats["first_day"] = str(per_day.index.min())
        stats["last_day"] = str(per_day.index.max())
        stats["peak_day"] = str(per_day.idxmax())
        stats["peak_day_comments"] = int(per_day.max())

    # --- posts per day (companion to the comments-per-day chart) ---
    pdays = pd.to_datetime(posts["post_created_iso"], errors="coerce").dt.date
    posts_per_day = pdays.value_counts().sort_index()
    posts_per_day = posts_per_day[posts_per_day.index.notna()]
    if not posts_per_day.empty:
        fig, ax = plt.subplots(figsize=(max(8, len(posts_per_day) * 0.5), 5))
        ax.bar([str(d) for d in posts_per_day.index], posts_per_day.values, color="#dd8452")
        ax.set_ylabel("Number of posts")
        ax.set_xlabel("Day")
        ax.set_title("Relevant Posts per Day")
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")
        fig.tight_layout()
        save_fig(fig, figures_dir, "initial_posts_per_day.png")

    # --- comment length distribution (words) ---
    word_counts = comments["body"].fillna("").str.split().str.len()
    stats["comment_words_mean"] = round(float(word_counts.mean()), 2)
    stats["comment_words_median"] = int(word_counts.median())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(word_counts.clip(upper=200), bins=50, color="#4c72b0")
    ax.set_xlabel("Words per comment (clipped at 200)")
    ax.set_ylabel("Number of comments")
    ax.set_title("Comment Length Distribution")
    fig.tight_layout()
    save_fig(
        fig, figures_dir, "initial_comment_length.png",
        caption=f"Mean {stats['comment_words_mean']} words, median {stats['comment_words_median']} words.",
    )

    # --- comments per post ---
    comments_per_post = comments.groupby("post_id").size()
    stats["comments_per_post_mean"] = round(float(comments_per_post.mean()), 2)
    stats["comments_per_post_median"] = int(comments_per_post.median())

    # --- per-subreddit table (.tex) ---
    table = pd.DataFrame(
        {
            "Subreddit": posts_by_sub.index.union(comments_by_sub.index),
        }
    )
    table["Posts"] = table["Subreddit"].map(posts_by_sub).fillna(0).astype(int)
    table["Comments"] = table["Subreddit"].map(comments_by_sub).fillna(0).astype(int)
    authors_by_sub = comments.groupby("post_subreddit")["comment_author"].nunique()
    table["Unique authors"] = table["Subreddit"].map(authors_by_sub).fillna(0).astype(int)
    table = table.sort_values("Comments", ascending=False)
    save_table(
        table, tables_dir, "dataset_by_subreddit.tex",
        caption="Collected posts, comments and unique comment authors per subreddit.",
        label="tab:dataset_by_subreddit",
    )

    with (output_dir / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"  -> output/dataset_stats.json")
    return stats


def _pie(series, title, figures_dir, name):
    labels = [str(i) for i in series.index]
    colors = [SUBREDDIT_PALETTE[i % len(SUBREDDIT_PALETTE)] for i in range(len(labels))]
    fig, ax = plt.subplots(figsize=(8, 6))
    # No wedge labels: the legend already names each slice, so labels only clutter.
    wedges, autotexts = ax.pie(
        series.values, colors=colors,
        autopct=lambda p: f"{p:.1f}%", pctdistance=1.15,
        startangle=90, counterclock=False,
        wedgeprops={"edgecolor": "white", "linewidth": 1},
    )[0:3:2]
    for t in autotexts:
        t.set_fontsize(9)
    ax.set_title(title)
    total = int(series.sum())
    ax.legend(
        wedges, [f"{lbl} (n={int(v)}, {v / total * 100:.1f}%)" for lbl, v in zip(labels, series.values)],
        title=f"Total = {total}", loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9,
    )
    save_fig(fig, figures_dir, name, tight_bbox=True)


# --------------------------------------------------------------------------- #
# 2. sentiment figures
# --------------------------------------------------------------------------- #
def sentiment_report(comment_sentiment, by_subreddit, by_community, over_time, method, figures_dir, tables_dir):
    print("Sentiment figures...")

    # Overall distribution of VADER compound scores.
    if comment_sentiment is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(comment_sentiment["vader_compound"], bins=50, color="#4c72b0")
        ax.axvline(-0.05, color="#d62728", linestyle="--", linewidth=1, label="negative / neutral cut (-0.05)")
        ax.axvline(0.05, color="#2ca02c", linestyle="--", linewidth=1, label="neutral / positive cut (+0.05)")
        ax.set_xlabel("VADER compound score  (-1 = very negative ... +1 = very positive)")
        ax.set_ylabel("Number of comments")
        ax.set_title("Overall Sentiment Distribution (VADER)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_fig(fig, figures_dir, "sentiment_overall.png")

        # VADER vs AFINN agreement.
        r = comment_sentiment["vader_compound"].corr(comment_sentiment["afinn_score"])
        fig, ax = plt.subplots(figsize=(6.5, 6))
        ax.scatter(
            comment_sentiment["vader_compound"], comment_sentiment["afinn_score"],
            s=8, alpha=0.1, edgecolors="none", color="#4c72b0",
        )
        ax.axhline(0, color="grey", linewidth=0.6)
        ax.axvline(0, color="grey", linewidth=0.6)
        ax.set_xlabel("VADER compound (main method)")
        ax.set_ylabel("AFINN score (cross-check)")
        ax.set_title(f"VADER vs AFINN  (Pearson r = {r:.3f})")
        fig.text(
            0.5, 0.01,
            "Each dot is one comment. A positive trend means the simple AFINN lexicon broadly agrees with VADER.",
            ha="center", va="bottom", fontsize=8,
        )
        fig.tight_layout(rect=[0, 0.05, 1, 1])
        save_fig(fig, figures_dir, "sentiment_vader_vs_afinn.png")

    # Stacked share by subreddit.
    if by_subreddit is not None:
        rows = by_subreddit.sort_values("comments", ascending=False).to_dict("records")
        labels = [str(r["post_subreddit"]) for r in rows]
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.9), 5.5))
        stacked_from_pct(ax, labels, rows)
        ax.set_ylabel("Share of comments")
        ax.set_xlabel("Subreddit")
        ax.set_ylim(0, 1)
        ax.set_title("VADER Sentiment by Subreddit")
        ax.legend(title="VADER sentiment", loc="upper right", framealpha=0.9)
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        save_fig(fig, figures_dir, "sentiment_by_subreddit.png")

    # Stacked share by community (top by volume).
    if by_community is not None:
        rows = by_community.sort_values("comments", ascending=False).head(15).to_dict("records")
        labels = [str(int(r["community"])) if pd.notna(r["community"]) else "?" for r in rows]
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.8), 5.5))
        stacked_from_pct(ax, labels, rows)
        ax.set_ylabel("Share of comments")
        ax.set_xlabel("Louvain community ID (top 15 by volume)")
        ax.set_ylim(0, 1)
        ax.set_title("VADER Sentiment by Louvain Community")
        ax.legend(title="VADER sentiment", loc="upper right", framealpha=0.9)
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        save_fig(fig, figures_dir, "sentiment_by_community.png")

    # Sentiment over time (share per day).
    if over_time is not None:
        ot = over_time[over_time["comment_day"] != "unknown"].sort_values("comment_day")
        rows = ot.to_dict("records")
        labels = [str(r["comment_day"]) for r in rows]
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.55), 5.5))
        stacked_from_pct(ax, labels, rows)
        ax.set_ylabel("Share of comments")
        ax.set_xlabel("Day")
        ax.set_ylim(0, 1)
        ax.set_title("VADER Sentiment over Time")
        ax.legend(title="VADER sentiment", loc="upper right", framealpha=0.9)
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")
        fig.tight_layout()
        save_fig(fig, figures_dir, "sentiment_over_time.png")

    # Sentiment-method comparison table.
    if method is not None and "comments" in method:
        rowspec = [
            ("Comments scored", method.get("comments")),
            ("Mean VADER compound", _round(method.get("vader_avg_compound"))),
            ("Mean AFINN score", _round(method.get("afinn_avg_score"))),
            ("VADER-AFINN correlation", _round(method.get("vader_afinn_pearson_correlation"))),
            ("Same 3-way label share", _round(method.get("same_positive_neutral_negative_label_share"))),
        ]
        df = pd.DataFrame(rowspec, columns=["Metric", "Value"])
        df["Value"] = df["Value"].map(fmt_num)
        save_table(
            df, tables_dir, "sentiment_method_comparison.tex",
            caption="VADER (main) vs AFINN (cross-check) sentiment agreement.",
            label="tab:sentiment_method",
        )
    if by_subreddit is not None:
        tbl = by_subreddit[["post_subreddit", "comments", "positive_pct", "neutral_pct", "negative_pct", "avg_vader_compound"]].copy()
        tbl.columns = ["Subreddit", "Comments", "Positive %", "Neutral %", "Negative %", "Avg compound"]
        for c in ["Positive %", "Neutral %", "Negative %"]:
            tbl[c] = (tbl[c] * 100).round(1)
        tbl["Avg compound"] = tbl["Avg compound"].round(3)
        save_table(
            tbl.sort_values("Comments", ascending=False), tables_dir, "sentiment_by_subreddit.tex",
            caption="Sentiment breakdown per subreddit (VADER).",
            label="tab:sentiment_by_subreddit",
        )


# --------------------------------------------------------------------------- #
# 3. entity figures
# --------------------------------------------------------------------------- #
def entity_report(entities, figures_dir, tables_dir, top=20):
    if entities is None:
        return
    print("Entity figures...")
    rows = entities.sort_values("comments_mentioning", ascending=False).head(top)

    # Stacked bar: mentions split by comment sentiment.
    r = rows.iloc[::-1]  # biggest on top
    labels = r["entity"].tolist()
    fig, ax = plt.subplots(figsize=(10, max(5, len(labels) * 0.4)))
    ax.barh(labels, r["negative"], label="negative", color=SENTIMENT_COLORS["negative"])
    ax.barh(labels, r["neutral"], left=r["negative"], label="neutral", color=SENTIMENT_COLORS["neutral"])
    ax.barh(
        labels, r["positive"], left=(r["negative"] + r["neutral"]),
        label="positive", color=SENTIMENT_COLORS["positive"],
    )
    ax.set_xlabel("Number of comments mentioning the entity")
    ax.set_title("Top Entities, split by comment sentiment")
    ax.legend(title="VADER sentiment", loc="lower right", framealpha=0.9)
    fig.tight_layout()
    save_fig(fig, figures_dir, "entities_top_by_sentiment.png")

    # Diverging bar: average sentiment per entity (who is talked about warmly/coldly).
    r2 = rows.sort_values("avg_vader_compound")
    colors = [SENTIMENT_COLORS["positive"] if v >= 0 else SENTIMENT_COLORS["negative"] for v in r2["avg_vader_compound"]]
    fig, ax = plt.subplots(figsize=(10, max(5, len(r2) * 0.4)))
    ax.barh(r2["entity"], r2["avg_vader_compound"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Average VADER compound of comments mentioning the entity")
    ax.set_title("Average Sentiment per Entity")
    fig.text(
        0.5, 0.01,
        "Green = entity is discussed in net-positive comments, red = net-negative.",
        ha="center", va="bottom", fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_fig(fig, figures_dir, "entities_avg_sentiment.png")

    tbl = rows[["entity", "comments_mentioning", "positive", "neutral", "negative", "avg_vader_compound"]].copy()
    tbl.columns = ["Entity", "Comments", "Positive", "Neutral", "Negative", "Avg compound"]
    tbl["Avg compound"] = tbl["Avg compound"].round(3)
    save_table(
        tbl, tables_dir, "top_entities.tex",
        caption="Most-mentioned entities/terms with sentiment split.",
        label="tab:top_entities",
    )


# --------------------------------------------------------------------------- #
# 4. network figures
# --------------------------------------------------------------------------- #
def network_report(centrality, summary, graph, figures_dir, tables_dir):
    print("Network figures...")

    if centrality is not None:
        # Degree distribution (log-log): is it heavy-tailed / scale-free-ish?
        deg = centrality["degree"]
        fig, ax = plt.subplots(figsize=(7, 6))
        counts = deg.value_counts().sort_index()
        ax.scatter(counts.index, counts.values, s=14, color="#4c72b0")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Degree (number of reply partners)")
        ax.set_ylabel("Number of users")
        ax.set_title("Degree Distribution (log-log)")
        fig.text(
            0.5, 0.01,
            "A roughly straight downward line means a few hubs and many low-degree users (heavy-tailed).",
            ha="center", va="bottom", fontsize=8,
        )
        fig.tight_layout(rect=[0, 0.05, 1, 1])
        save_fig(fig, figures_dir, "network_degree_distribution.png")

        # Community sizes.
        sizes = centrality["community"].dropna().astype(int).value_counts().sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar([str(i) for i in sizes.index], sizes.values, color="#55a868")
        ax.set_xlabel("Louvain community ID")
        ax.set_ylabel("Number of users")
        ax.set_title("Largest Louvain Communities")
        fig.tight_layout()
        save_fig(fig, figures_dir, "network_community_sizes.png")

        # Top bridge users by betweenness.
        top_b = centrality.sort_values("betweenness_centrality", ascending=False).head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(top_b["user"], top_b["betweenness_centrality"], color="#8172b3")
        ax.set_xlabel("Betweenness centrality")
        ax.set_title("Top Bridge Users (highest betweenness)")
        fig.tight_layout()
        save_fig(fig, figures_dir, "network_top_bridge_users.png")

        tbl = centrality.sort_values("betweenness_centrality", ascending=False).head(10)[
            ["user", "degree", "degree_centrality", "betweenness_centrality", "closeness_centrality", "community", "dominant_subreddit"]
        ].copy()
        tbl.columns = ["User", "Degree", "Degree c.", "Betweenness", "Closeness", "Community", "Subreddit"]
        for c in ["Degree c.", "Betweenness", "Closeness"]:
            tbl[c] = tbl[c].round(4)
        save_table(
            tbl, tables_dir, "top_users.tex",
            caption="Top users by betweenness centrality (bridges between groups).",
            label="tab:top_users",
        )

    # Graph-derived figures (need the giant component itself).
    if graph is not None:
        user_to_community = {}
        if centrality is not None:
            for _, row in centrality.iterrows():
                if pd.notna(row["community"]):
                    user_to_community[str(row["user"])] = int(row["community"])
        att = summary.get("attribute_assortativity", {}) if summary else {}
        deg_coeff = summary.get("degree_assortativity") if summary else None

        _plot_network(graph, user_to_community, figures_dir)
        _plot_degree_assortativity(graph, deg_coeff, figures_dir)
        _plot_attribute_mixing(graph, "dominant_subreddit", att.get("dominant_subreddit"), "Subreddit", figures_dir, "network_mixing_subreddit.png")
        _plot_attribute_mixing(graph, "dominant_flair", att.get("dominant_flair"), "Flair", figures_dir, "network_mixing_flair.png")

    # Network summary table.
    if summary is not None:
        keys = [
            ("Nodes (giant component)", summary.get("giant_component_nodes")),
            ("Edges (giant component)", summary.get("giant_component_edges")),
            ("Density", _round(summary.get("density"), 5)),
            ("Connected components", summary.get("connected_components")),
            ("Communities", summary.get("communities")),
            ("Modularity", _round(summary.get("modularity"))),
            ("Degree assortativity", _round(summary.get("degree_assortativity"))),
            ("Subreddit assortativity", _round((summary.get("attribute_assortativity") or {}).get("dominant_subreddit"))),
            ("Flair assortativity", _round((summary.get("attribute_assortativity") or {}).get("dominant_flair"))),
        ]
        df = pd.DataFrame(keys, columns=["Metric", "Value"])
        df["Value"] = df["Value"].map(fmt_num)
        save_table(
            df, tables_dir, "network_summary.tex",
            caption="Reply-network summary metrics (undirected giant component).",
            label="tab:network_summary",
        )


def _plot_network(graph, user_to_community, figures_dir, max_nodes=500):
    import networkx as nx
    from collections import Counter
    from matplotlib.lines import Line2D

    if graph.number_of_nodes() == 0:
        return
    if graph.number_of_nodes() > max_nodes:
        top_nodes = sorted(graph.degree, key=lambda item: item[1], reverse=True)[:max_nodes]
        subgraph = graph.subgraph([node for node, _ in top_nodes]).copy()
    else:
        subgraph = graph

    cmap = plt.get_cmap("tab20")
    pos = nx.spring_layout(subgraph, seed=42, k=0.25)
    communities = [user_to_community.get(str(node), -1) for node in subgraph.nodes]
    node_colors = [cmap(c % 20) if c >= 0 else (0.6, 0.6, 0.6, 1.0) for c in communities]
    sizes = [20 + min(subgraph.degree(node) * 8, 180) for node in subgraph.nodes]

    fig, ax = plt.subplots(figsize=(11, 8))
    nx.draw_networkx_edges(subgraph, pos, ax=ax, alpha=0.15, width=0.5)
    nx.draw_networkx_nodes(subgraph, pos, ax=ax, node_size=sizes, node_color=node_colors, alpha=0.85)
    ax.set_title(f"Reply Network by Louvain Community (top {subgraph.number_of_nodes()} nodes)")
    ax.axis("off")

    top_communities = [c for c, _ in Counter(c for c in communities if c >= 0).most_common(10)]
    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=8, color=cmap(c % 20), label=f"Community {c}")
        for c in top_communities
    ]
    if handles:
        ax.legend(handles=handles, title="Louvain community (largest shown)", loc="upper left", fontsize=8, framealpha=0.9)
    save_fig(
        fig, figures_dir, "network_louvain.png",
        caption="Node size grows with the user's number of reply partners (degree); colour marks the Louvain community.",
    )


def _plot_degree_assortativity(graph, coefficient, figures_dir):
    from matplotlib.lines import Line2D

    if graph.number_of_edges() == 0:
        return
    degrees = dict(graph.degree())
    xs, ys = [], []
    for source, target in graph.edges():
        xs.extend((degrees[source], degrees[target]))
        ys.extend((degrees[target], degrees[source]))

    fig, ax = plt.subplots(figsize=(6.5, 7))
    ax.scatter(xs, ys, s=10, alpha=0.15, edgecolors="none", color="#1f77b4")
    if xs and max(max(xs), max(ys)) > 50:
        ax.set_xscale("log")
        ax.set_yscale("log")
    title = "Degree Assortativity"
    if isinstance(coefficient, (int, float)):
        title += f"  (r = {coefficient:.3f})"
    ax.set_title(title)
    ax.set_xlabel("Reply partners of a user (degree)")
    ax.set_ylabel("Reply partners of their neighbour (degree)")
    handle = Line2D([0], [0], marker="o", linestyle="None", color="#1f77b4", markersize=6, label="one reply link (both directions)")
    ax.legend(handles=[handle], loc="upper right", fontsize=8, framealpha=0.9)
    save_fig(
        fig, figures_dir, "network_degree_assortativity.png",
        caption="A down-sloping cloud means very active users mostly reply with low-activity users.\n"
                "r = degree assortativity:  > 0 similar-activity users connect,  < 0 opposites connect,  ~ 0 no preference.",
    )


def _plot_attribute_mixing(graph, attr, coefficient, group_name, figures_dir, name, max_categories=12):
    import numpy as np
    from collections import Counter

    if graph.number_of_edges() == 0:
        return
    values = {node: (graph.nodes[node].get(attr) or "unknown") for node in graph.nodes()}
    counts = Counter(values.values())
    categories = [cat for cat, _ in counts.most_common()]
    if len(categories) < 2:
        return
    if len(categories) > max_categories:
        keep = set(categories[: max_categories - 1])
        values = {n: (v if v in keep else "other") for n, v in values.items()}
        categories = categories[: max_categories - 1] + ["other"]

    index = {cat: i for i, cat in enumerate(categories)}
    matrix = np.zeros((len(categories), len(categories)))
    for source, target in graph.edges():
        i, j = index[values[source]], index[values[target]]
        matrix[i, j] += 1
        matrix[j, i] += 1
    total = matrix.sum()
    if total > 0:
        matrix = matrix / total

    size = max(6, len(categories) * 0.7)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(matrix, cmap="viridis")
    ax.set_xticks(range(len(categories)))
    ax.set_yticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha="right")
    ax.set_yticklabels(categories)
    threshold = matrix.max() * 0.6 if matrix.max() else 0
    for i in range(len(categories)):
        for j in range(len(categories)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if matrix[i, j] < threshold else "black")
    title = f"{group_name} Mixing Matrix"
    if isinstance(coefficient, (int, float)):
        title += f"  (r = {coefficient:.3f})"
    ax.set_title(title)
    ax.set_xlabel(f"{group_name} of one user in the reply link")
    ax.set_ylabel(f"{group_name} of the other user")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of reply links")
    fig.text(
        0.5, 0.01,
        f"Rows and columns are the same {group_name.lower()} groups; the matrix is symmetric.\n"
        "A bright diagonal means users mostly reply within their own group.\n"
        f"r = {group_name.lower()} assortativity:  > 0 same-group replies dominate,  < 0 cross-group.",
        ha="center", va="bottom", fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.13, 1, 1])
    save_fig(fig, figures_dir, name)


# --------------------------------------------------------------------------- #
def _round(value, ndigits=3):
    return round(value, ndigits) if isinstance(value, (int, float)) else value


def fmt_num(value):
    """Format a scalar for a LaTeX table: ints stay ints, floats drop trailing
    zeros, everything else (e.g. 'not_computable') passes through as text."""
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value == int(value):
            return str(int(value))
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def load_graph(path: Path):
    if not path.exists():
        print(f"  ! skipping graph figures (missing): {path.name}")
        return None
    import networkx as nx

    return nx.read_graphml(path)


def main():
    parser = argparse.ArgumentParser(description="Render figures + LaTeX tables from analysis_pipeline.py outputs.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    args = parser.parse_args()

    out = args.output_dir
    if not out.exists():
        raise SystemExit(f"Output directory {out} not found. Run analysis_pipeline.py first.")

    posts = read_csv(out / "analysis_posts.csv")
    comments = read_csv(out / "analysis_comments.csv")
    if posts is not None and comments is not None:
        initial_data_report(posts, comments, out, args.figures_dir, args.tables_dir)

    sentiment_report(
        read_csv(out / "comment_sentiment.csv"),
        read_csv(out / "sentiment_by_subreddit.csv"),
        read_csv(out / "sentiment_by_community.csv"),
        read_csv(out / "sentiment_over_time.csv"),
        read_json(out / "sentiment_method_comparison.json"),
        args.figures_dir, args.tables_dir,
    )

    entity_report(read_csv(out / "entities_by_sentiment.csv"), args.figures_dir, args.tables_dir)

    network_report(
        read_csv(out / "all_user_centrality.csv"),
        read_json(out / "network_summary.json"),
        load_graph(out / "reply_graph_giant_component.graphml"),
        args.figures_dir, args.tables_dir,
    )

    print("\nReport complete.")
    print(f"Figures: {args.figures_dir}")
    print(f"Tables:  {args.tables_dir}")


if __name__ == "__main__":
    main()

"""NLP: embed Banking77 into a vector store and match unseen messages to intents.

Run from the repo root:

    python -m src.nlp.run            # reuse the store if it exists
    python -m src.nlp.run --rebuild  # re-embed and rebuild the collection

Protocol: the store holds the 10,003 training sentences only; the 3,080 test
sentences are queried as if they were new messages arriving without a label.
Two comparisons matter:

  * accuracy against the supervised TF-IDF/logistic-regression baseline (0.891),
  * the coverage/accuracy trade-off, i.e. how much traffic can be routed
    automatically before accuracy drops.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nlp.embed import build_store, encode, get_model
from src.nlp.match import coverage_curve, query, rank_intents, retrieval_metrics

CLEAN_PATH = REPO_ROOT / "data/processed/banking77_clean.parquet"
DIM_PATH = REPO_ROOT / "data/processed/dim_intent.parquet"
OUTPUT_DIR = REPO_ROOT / "nlp/output"
FIGURE_DIR = REPO_ROOT / "figures"

SUPERVISED_BASELINE = 0.8906  # Part B TF-IDF + logistic regression, test split
K = 10

# Wording that does not appear in Banking77, including the vignette's new currency.
DEMO_QUERIES = [
    ("How do I buy Zimbabwe gold in the app?", "new currency"),
    ("Can I keep Zimbabwe gold in my account?", "new currency"),
    ("Someone used my card in a shop I have never been to", "new event"),
    ("I did not ask for the code you just texted me", "new event"),
    ("I sent money to the wrong person, can you stop it?", "new wording"),
    ("What is the weather in Paris today?", "off-topic"),
]


def load_inputs():
    clean = pd.read_parquet(CLEAN_PATH)
    dim = pd.read_parquet(DIM_PATH)
    return clean, dim


def evaluate(collection, model, clean, dim):
    test = clean.loc[clean["split"] == "test"].reset_index(drop=True)
    vectors = encode(model, test["text"])
    labels, similarities = query(collection, vectors, k=K)
    ranked, _ = rank_intents(labels, similarities)
    truth = test["label"].to_numpy()

    metrics = retrieval_metrics(ranked, truth)
    metrics["supervised_baseline"] = SUPERVISED_BASELINE
    metrics["model"] = "sentence-transformers/all-MiniLM-L6-v2"
    metrics["index_size"] = int(collection.count())
    metrics["k_neighbors"] = K

    confidence = similarities[:, 0]
    curve = pd.DataFrame(
        coverage_curve(ranked, truth, confidence, np.arange(0.60, 0.991, 0.01))
    )

    # Operating point: highest coverage that still holds 95% accuracy.
    safe = curve.loc[curve["accuracy"] >= 0.95]
    operating = safe.sort_values("coverage", ascending=False).head(1)
    if len(operating):
        metrics["operating_point_95"] = {
            "threshold": float(operating["threshold"].iloc[0]),
            "coverage": float(operating["coverage"].iloc[0]),
            "accuracy": float(operating["accuracy"].iloc[0]),
        }

    names = dict(zip(dim["intent_id"], dim["intent"]))
    predicted = np.array([ranked[i][0] for i in range(len(truth))])
    per_intent = (
        pd.DataFrame({"label": truth, "correct": predicted == truth})
        .groupby("label")["correct"].agg(["mean", "size"])
        .rename(columns={"mean": "accuracy", "size": "n"})
        .reset_index()
    )
    per_intent["intent"] = per_intent["label"].map(names)
    per_intent = per_intent.sort_values("accuracy")

    return metrics, curve, per_intent, truth, ranked, similarities


def demo(collection, model, dim, intent_names):
    texts = [text for text, _ in DEMO_QUERIES]
    vectors = encode(model, texts)
    labels, similarities = query(collection, vectors, k=K)
    ranked, _ = rank_intents(labels, similarities)

    rows = []
    for i, (text, kind) in enumerate(DEMO_QUERIES):
        top = ranked[i][:3]
        rows.append(
            {
                "query": text,
                "kind": kind,
                "match_1": intent_names[top[0]],
                "sim_1": float(similarities[i].max()),
                "match_2": intent_names[top[1]] if len(top) > 1 else "",
                "match_3": intent_names[top[2]] if len(top) > 2 else "",
            }
        )
    return pd.DataFrame(rows)


def draw_coverage(curve: pd.DataFrame, metrics: dict):
    import matplotlib.pyplot as plt

    from eda._common import apply_style, save_figure

    apply_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(curve["coverage"] * 100, curve["accuracy"] * 100, color="#1f4e79", lw=2)
    ax.axhline(SUPERVISED_BASELINE * 100, color="#c0392b", ls="--", lw=1.2,
               label=f"supervised TF-IDF baseline ({SUPERVISED_BASELINE:.1%})")
    ax.axhline(95, color="#95a5a6", ls=":", lw=1.0, label="95% target")

    point = metrics.get("operating_point_95")
    if point:
        ax.scatter([point["coverage"] * 100], [point["accuracy"] * 100], s=60,
                   color="#e67e22", zorder=5)
        ax.annotate(
            f"{point['coverage']:.0%} routed at {point['accuracy']:.1%}",
            (point["coverage"] * 100, point["accuracy"] * 100),
            xytext=(-12, -28), textcoords="offset points", fontsize=8, color="#b35c00",
        )

    ax.set_xlabel("share of messages routed automatically (%)")
    ax.set_ylabel("top-1 intent accuracy among routed messages (%)")
    ax.set_title("N1  Unseen messages matched to intents through the vector store\n"
                 f"MiniLM embeddings, {metrics['index_size']:,} training messages indexed, "
                 f"{metrics['n_queries']:,} test messages queried",
                 loc="left", fontsize=9.5)
    ax.set_xlim(0, 102)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    path = save_figure(fig, "N1_retrieval_coverage.png")
    return path


def draw_demo(table: pd.DataFrame):
    import textwrap

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from eda._common import apply_style, save_figure

    apply_style()
    fig, ax = plt.subplots(figsize=(9.8, 3.9))
    ax.set_axis_off()

    def short(name: str, width: int = 27) -> str:
        text = name.replace("_", " ")
        return text if len(text) <= width else text[: width - 1] + "\u2026"

    headers = ["new message", "1st match", "2nd match", "3rd match", "sim."]
    xs = [0.00, 0.45, 0.64, 0.81, 0.955]
    for x, h in zip(xs, headers):
        ax.text(x, 1.0, h, fontsize=7.8, fontweight="bold", va="bottom")

    n = len(table)
    step = 1.0 / (n + 0.5)
    for row_i, record in enumerate(table.itertuples()):
        y = 1.0 - (row_i + 0.85) * step
        off_topic = record.kind == "off-topic"
        color = "#9a9a9a" if off_topic else "#222222"
        ax.text(0.0, y, textwrap.fill(record.query, 46), fontsize=6.8, va="center",
                color=color, linespacing=1.25)
        for x, value, width in zip(xs[1:4],
                                   [record.match_1, record.match_2, record.match_3],
                                   [27, 24, 18]):
            ax.text(x, y, short(value, width), fontsize=6.6, va="center", color=color)
        low = record.sim_1 < 0.5
        ax.text(xs[4], y, f"{record.sim_1:.2f}", fontsize=7.4, va="center",
                color="#c0392b" if low else "#1f4e79",
                fontweight="bold" if low else "normal")
        ax.add_patch(Rectangle((0, y - step * 0.46), 1.0, step * 0.92, fill=False,
                               edgecolor="#eeeeee", lw=0.6))

    ax.set_xlim(-0.01, 1.02)
    ax.set_ylim(0, 1.10)
    ax.set_title("N2  New wording that never appears in Banking77\n"
                 "the vector store returns the closest existing intents; off-topic text "
                 "scores low (red) and can be sent to a human",
                 loc="left", fontsize=9.5)
    path = save_figure(fig, "N2_new_phrasings.png")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Vector-store intent matching.")
    parser.add_argument("--rebuild", action="store_true", help="re-embed and rebuild the store")
    args = parser.parse_args()

    clean, dim = load_inputs()
    model = get_model()
    collection, _ = build_store(clean, model, force=args.rebuild)
    print(f"store: {collection.count():,} indexed messages")

    metrics, curve, per_intent, _, _, _ = evaluate(collection, model, clean, dim)
    intent_names = dict(zip(dim["intent_id"], dim["intent"]))
    demo_table = demo(collection, model, dim, intent_names)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2))
    curve.to_csv(OUTPUT_DIR / "coverage_curve.csv", index=False)
    per_intent.to_csv(OUTPUT_DIR / "per_intent_accuracy.csv", index=False)
    demo_table.to_csv(OUTPUT_DIR / "demo_queries.csv", index=False)

    draw_coverage(curve, metrics)
    draw_demo(demo_table)

    print(json.dumps(metrics, indent=2))
    print("\nnew wording:")
    print(demo_table[["query", "match_1", "match_2", "sim_1"]].to_string(index=False))
    print("\nweakest intents:")
    print(per_intent.head(5)[["intent", "accuracy", "n"]].to_string(index=False))


if __name__ == "__main__":
    main()

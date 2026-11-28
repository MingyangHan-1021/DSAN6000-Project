"""Compact versions of B1 and B2 for the one-page EDA proposal.

The full figures in `figures/` carry four and seven panels; at page width they are
unreadable. These two keep only the panels the proposal text refers to and are sized
for a ~7 inch column.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import DANGER_COLOR, OUT_DIR, RISK_COLOR, apply_style, load_data, save_figure, wilson
from b1_confusion import (bootstrap_pairs, classify_pair, fit_classifier,
                          fraud_leakage, label_pairs)
from b2_keywords import build_counts, top_words

LEAK_COLOR = {"same_team": "#95a5a6", "wrong_team": "#e67e22", "ordinary": "#c0392b"}
RISK_RANK = {"high": 0, "medium": 1, "low": 2}


def b1_short():
    clean, dim = load_data()
    train, test, pred, model = fit_classifier(clean)
    dim = dim.sort_values("intent_id").reset_index(drop=True)
    names = dim["intent"].tolist()
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(test["label"], pred, labels=list(range(len(names))))

    pairs = label_pairs(cm, names).merge(
        bootstrap_pairs(test, pred, len(names)), on=["i", "j"], how="left")
    ftype = dict(zip(names, dim["fraud_type"]))
    pairs["kind"] = [classify_pair(r, ftype) for _, r in pairs.iterrows()]
    leak, _ = fraud_leakage(cm, dim)
    leak["p"] = leak["ordinary"] / leak["n"]

    fig, (ax_b, ax_l) = plt.subplots(
        1, 2, figsize=(8.0, 4.7), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.60})

    ordered = pairs.sort_values("count")
    ax_b.barh(range(len(ordered)), ordered["count"], height=0.66,
              color=[DANGER_COLOR[k] for k in ordered["kind"]])
    ax_b.set_yticks(range(len(ordered)),
                    [f"{r.a}\n{r.b}" for r in ordered.itertuples()], fontsize=4.9,
                    linespacing=1.12)
    ax_b.set_ylim(-0.7, len(ordered) - 0.3)
    ax_b.set_xlabel("test sentences confused across the pair", fontsize=6.5)
    ax_b.tick_params(axis="x", labelsize=5.8)
    ax_b.set_title("a. The 20 most frequent intent mix-ups\ndangerous = a fraud queue is lost",
                   loc="left", fontsize=7.8)
    ax_b.legend(handles=[plt.Line2D([], [], marker="s", ls="", ms=4,
                                    color=DANGER_COLOR["dangerous"], label="dangerous"),
                         plt.Line2D([], [], marker="s", ls="", ms=4,
                                    color=DANGER_COLOR["harmless"], label="harmless")],
                loc="lower right", frameon=False, fontsize=5.6)
    ax_b.grid(axis="x", alpha=0.25, lw=0.5)
    ax_b.set_axisbelow(True)

    types = list(leak.index)
    y = np.arange(len(types))
    left = np.zeros(len(types))
    for bucket in ("same_team", "wrong_team", "ordinary"):
        vals = leak[bucket].to_numpy()
        ax_l.barh(y, vals, left=left, height=0.62, color=LEAK_COLOR[bucket],
                  label=bucket.replace("_", " "))
        left += vals
    ax_l.set_yticks(y, [t.replace("_", " ").replace(" ", "\n", 1) if len(t) > 14
                        else t.replace("_", " ") for t in types], fontsize=5.4)
    ax_l.invert_yaxis()
    for yi, (_, row) in enumerate(leak.iterrows()):
        ax_l.text(row["n"] + 6, yi, f"{row['p']:.0%}", va="center", fontsize=5.6,
                  color=LEAK_COLOR["ordinary"])
    ax_l.set_xlim(0, leak["n"].max() * 1.30)
    ax_l.set_xlabel("fraud-typed test sentences", fontsize=6.5)
    ax_l.tick_params(axis="x", labelsize=5.8)
    ax_l.set_title("b. Where they end up\nred = routed to an ordinary queue", loc="left", fontsize=7.8)
    ax_l.legend(loc="lower right", frameon=False, fontsize=5.2, title="predicted queue",
                title_fontsize=5.2)
    ax_l.grid(axis="x", alpha=0.25, lw=0.5)
    ax_l.set_axisbelow(True)

    total = int(leak["n"].sum())
    fig.text(0.012, 0.005,
             f"TF-IDF + logistic regression, train/evaluate on the 10,003 / 3,080 split; "
             f"test accuracy 0.891. {int(leak['ordinary'].sum())} of {total} "
             f"({leak['ordinary'].sum() / total:.1%}) fraud-typed sentences never reach a fraud queue.",
             fontsize=5.8, color="#444444")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save_figure(fig, "B_confusion_pairs_leakage.png")


def b2_short():
    clean, dim = load_data()
    matrix, vocab, doc_type, train_mask = build_counts(clean, dim)
    sizes = doc_type[train_mask].dropna().value_counts().to_dict()
    results = {ft: top_words(matrix, vocab, doc_type, ft, train_mask, top=6) for ft in sizes}
    risk = (dim.dropna(subset=["fraud_type"]).drop_duplicates("fraud_type")
            .set_index("fraud_type")["risk_level"].to_dict())
    order = sorted(results, key=lambda f: (-sizes[f], f))

    fig, axes = plt.subplots(2, 3, figsize=(8.0, 5.3))
    for ax, fraud_type in zip(axes.ravel(), order):
        table = results[fraud_type].iloc[::-1]
        ax.barh(range(len(table)), table["z"], color=RISK_COLOR[risk[fraud_type]],
                height=0.7, alpha=0.9)
        ax.set_yticks(range(len(table)), table["word"], fontsize=6.2)
        ax.set_xlim(0, table["z"].max() * 1.08)
        ax.set_xticks([0, round(table["z"].max())])
        ax.tick_params(axis="x", labelsize=5.6)
        ax.set_title(f"{fraud_type.replace('_', ' ')} ({risk[fraud_type]})",
                     loc="left", fontsize=7.0)
        ax.grid(axis="x", alpha=0.22, lw=0.4)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)

    fig.suptitle("Words and phrases that mark each fraud type\n"
                 "log-odds ratio vs the rest of the training sentences (z-score)",
                 x=0.008, y=0.995, ha="left", fontsize=8.2, fontweight="bold")
    fig.tight_layout(rect=(0, 0.01, 1, 0.935))
    save_figure(fig, "B_keywords_panels.png")


if __name__ == "__main__":
    apply_style()
    b1_short()
    b2_short()

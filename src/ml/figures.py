"""Figures for the local fraud comparison (dev stream only).

Reuses the exact split, vectorizer, classifier and preprocessing of
``src/ml/fraud.py`` so the curves match ``python -m src.ml.run``; nothing here
refits a different model. S3 and the full stream are not touched.

    python -m src.ml.figures
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ml.behavior import add_behavior, load_home_locations, load_messages
from src.ml.fraud import (PATTERNS, _best_f1_threshold, _classifier, _design_matrix,
                          _slice, _vectorizer, split_user_ids)

MESSAGES_PATH = REPO_ROOT / "data/simulated/messages"
USERS_PATH = REPO_ROOT / "data/simulated/users.parquet"
OUTPUT_DIR = REPO_ROOT / "ml/output"
FIGURE_DIR = REPO_ROOT / "figures"

COLORS = {"text_only": "#7f8c8d", "text_behavior": "#1f4e79"}
LABELS = {"text_only": "text only", "text_behavior": "text + behavior"}


def score_models(seed: int = 7) -> dict:
    """Fit both models on the same users and keep the test scores."""
    messages = load_messages(MESSAGES_PATH)
    users = load_home_locations(USERS_PATH)
    frame = add_behavior(messages, users)

    split = split_user_ids(frame["user_id"].to_numpy(), seed=seed)
    parts = {name: _slice(frame, ids) for name, ids in split.items()}
    y = {name: part["is_fraud"].to_numpy(dtype=np.int8) for name, part in parts.items()}

    out = {"y_test": y["test"], "pattern": parts["test"]["fraud_pattern"].to_numpy()}
    for name, with_behavior in (("text_only", False), ("text_behavior", True)):
        vectorizer, scaler, model = _vectorizer(), _Scaler(), _classifier()
        x_fit = _design_matrix(parts["fit"]["text"], parts["fit"], vectorizer, scaler,
                               fit=True, with_behavior=with_behavior)
        model.fit(x_fit, y["fit"])
        val_scores = model.predict_proba(
            _design_matrix(parts["val"]["text"], parts["val"], vectorizer, scaler,
                           fit=False, with_behavior=with_behavior))[:, 1]
        test_scores = model.predict_proba(
            _design_matrix(parts["test"]["text"], parts["test"], vectorizer, scaler,
                           fit=False, with_behavior=with_behavior))[:, 1]
        out[name] = {
            "val_scores": val_scores,
            "test_scores": test_scores,
            "threshold": _best_f1_threshold(y["val"], val_scores),
        }
    return out


def _Scaler():
    from sklearn.preprocessing import StandardScaler

    return StandardScaler()


def draw_pr(scores: dict) -> Path:
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve

    from eda._common import apply_style, save_figure

    apply_style()
    y = scores["y_test"]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))

    for name in ("text_only", "text_behavior"):
        precision, recall, thresholds = precision_recall_curve(y, scores[name]["test_scores"])
        ap = average_precision_score(y, scores[name]["test_scores"])
        ax.plot(recall[:-1], precision[:-1], color=COLORS[name], lw=1.9,
                label=f"{LABELS[name]}  (PR-AUC {ap:.3f})")
        cutoff = scores[name]["threshold"]
        at = scores[name]["test_scores"] >= cutoff
        ax.scatter([at[y == 1].mean()], [(at[y == 1]).sum() / max(at.sum(), 1)],
                   s=55, color=COLORS[name], edgecolor="white", zorder=5)

    ax.axhline(y.mean(), color="#c0392b", ls=":", lw=1.0,
               label=f"fraud prevalence ({y.mean():.1%})")
    ax.set_xlabel("recall on test users")
    ax.set_ylabel("precision on test users")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("M1  Precision and recall for simulated fraud\n"
                 "two models, same users; dots mark the cutoff chosen on validation",
                 loc="left", fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    return save_figure(fig, "M1_fraud_pr_curves.png")


def draw_patterns(scores: dict) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    from eda._common import apply_style, save_figure

    apply_style()
    y = scores["y_test"]
    pattern = scores["pattern"]
    fraud = y == 1

    rows = []
    for name in ("text_only", "text_behavior"):
        for rule, threshold in (("f1", scores[name]["threshold"]), ("fixed", 0.5)):
            flagged = scores[name]["test_scores"] >= threshold
            for p in PATTERNS:
                mask = fraud & (pattern == p)
                rows.append({
                    "model": name, "rule": rule, "pattern": p,
                    "recall": flagged[mask].mean() if mask.any() else np.nan,
                    "n": int(mask.sum()),
                })
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "per_pattern_recall.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    x = np.arange(len(PATTERNS))
    width = 0.38
    for ax, rule, title in zip(
        axes, ("f1", "fixed"),
        ("cutoff chosen on validation (max F1)", "fixed 0.5 cutoff"),
    ):
        for i, name in enumerate(("text_only", "text_behavior")):
            sub = table[(table.model == name) & (table.rule == rule)].set_index("pattern").loc[list(PATTERNS)]
            ax.bar(x + (i - 0.5) * width, sub["recall"], width=width * 0.92,
                   color=COLORS[name], label=LABELS[name])
        ax.set_xticks(x, [p.replace("_", "\n") for p in PATTERNS], fontsize=7.5)
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("recall within the fraud pattern")
    axes[0].legend(frameon=False, fontsize=7.8, loc="upper right")
    fig.suptitle("M2  Which simulated fraud patterns each model catches\n"
                 "same test users; behavior helps most patterns but costs account takeover "
                 "at the F1 cutoff",
                 x=0.012, y=1.02, ha="left", fontsize=9.5, fontweight="bold")
    return save_figure(fig, "M2_recall_by_pattern.png")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scores = score_models()
    draw_pr(scores)
    draw_patterns(scores)

    summary = {
        "text_only_threshold": float(scores["text_only"]["threshold"]),
        "text_behavior_threshold": float(scores["text_behavior"]["threshold"]),
        "n_test": int(len(scores["y_test"])),
        "n_fraud_test": int(scores["y_test"].sum()),
    }
    import json

    (OUTPUT_DIR / "figure_inputs.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

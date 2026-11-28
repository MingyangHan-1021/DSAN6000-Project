"""Retrieval over the vector store and the metrics used to judge it."""

from __future__ import annotations

import numpy as np


def query(collection, embeddings: np.ndarray, k: int = 10):
    """Return neighbor labels (n_queries x k) and cosine similarities."""
    result = collection.query(
        query_embeddings=np.asarray(embeddings).tolist(),
        n_results=k,
        include=["metadatas", "distances"],
    )
    labels = np.array([[int(m["label"]) for m in row] for row in result["metadatas"]])
    similarities = 1.0 - np.array(result["distances"])
    return labels, similarities


def rank_intents(labels: np.ndarray, similarities: np.ndarray):
    """Score each intent by summed similarity of its neighbors, best first."""
    ranked, top_score = [], []
    for i in range(len(labels)):
        score: dict[int, float] = {}
        for label, similarity in zip(labels[i], similarities[i]):
            score[int(label)] = score.get(int(label), 0.0) + float(similarity)
        order = sorted(score.items(), key=lambda item: -item[1])
        ranked.append([label for label, _ in order])
        top_score.append(order[0][1])
    return ranked, np.array(top_score)


def retrieval_metrics(ranked, truth, k_values=(1, 3)) -> dict:
    truth = np.asarray(truth)
    metrics = {"n_queries": int(len(truth))}
    for k in k_values:
        hits = [truth[i] in ranked[i][:k] for i in range(len(truth))]
        metrics[f"top{k}_accuracy"] = float(np.mean(hits))
    return metrics


def coverage_curve(ranked, truth, confidence: np.ndarray, thresholds) -> list[dict]:
    """Accuracy among messages whose best neighbor is at least `threshold` similar."""
    truth = np.asarray(truth)
    correct = np.array([ranked[i][0] == truth[i] for i in range(len(truth))])
    rows = []
    for threshold in thresholds:
        keep = confidence >= threshold
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": float(keep.mean()),
                "accuracy": float(correct[keep].mean()) if keep.any() else float("nan"),
                "n_covered": int(keep.sum()),
            }
        )
    return rows

"""MiniLM sentence embeddings and a persistent Chroma vector store.

The store holds the Banking77 training sentences only. The test split is never
indexed, so a retrieval score on the test split is a score on unseen text.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = REPO_ROOT / "data/nlp/chroma"
COLLECTION = "banking77_intents"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ADD_BATCH = 5000


def get_model():
    """Load all-MiniLM-L6-v2 (384 dimensions, cosine-normalized output)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def encode(model, texts, batch_size: int = 64) -> np.ndarray:
    return model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def get_client():
    import chromadb

    DB_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(DB_PATH))


def build_store(clean: pd.DataFrame, model, force: bool = False):
    """Index the train split. Rebuilds when the collection size does not match."""
    client = get_client()
    if force:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    train = clean.loc[clean["split"] == "train"].reset_index(drop=True)

    if collection.count() == len(train):
        return collection, train

    if collection.count():
        client.delete_collection(COLLECTION)
        collection = client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    vectors = encode(model, train["text"])
    for start in range(0, len(train), ADD_BATCH):
        end = min(start + ADD_BATCH, len(train))
        collection.add(
            ids=[f"train-{i}" for i in range(start, end)],
            embeddings=vectors[start:end].tolist(),
            metadatas=[{"label": int(v)} for v in train["label"].iloc[start:end]],
        )
    return collection, train

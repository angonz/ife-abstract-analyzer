"""Enrich article records with English abstract embeddings via AWS Bedrock."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import boto3
import numpy as np
from sklearn.cluster import KMeans

DEFAULT_MODEL_ID = "amazon.titan-embed-text-v2:0"
MAX_INPUT_CHARS = 8_000


def _get_bedrock_client():
    return boto3.client("bedrock-runtime")


def _load_pending_articles(db_path: Path, limit: Optional[int]) -> List[Tuple[int, str]]:
    query = "SELECT id, abstract_en FROM articles WHERE abstract_en != '' AND embedding_en IS NULL ORDER BY article_order"
    if limit and limit > 0:
        query += f" LIMIT {int(limit)}"

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(query)
        return [(row[0], row[1]) for row in cursor.fetchall()]


def _store_embedding(db_path: Path, article_id: int, embedding: Sequence[float]) -> None:
    embedding_json = json.dumps(list(embedding))
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE articles SET embedding_en = ? WHERE id = ?",
            (embedding_json, article_id),
        )
        conn.commit()


def _embed_text(client, model_id: str, text: str) -> List[float]:
    payload_text = text[:MAX_INPUT_CHARS]
    body = json.dumps({"inputText": payload_text})
    response = client.invoke_model(modelId=model_id, body=body)
    payload = json.loads(response["body"].read())
    embedding = payload.get("embedding") or payload.get("vector")
    if embedding is None:
        raise ValueError("Bedrock response missing embedding/vector field")
    return embedding


def process_embeddings(
    db_path: Path,
    model_id: str = DEFAULT_MODEL_ID,
    limit: Optional[int] = None,
) -> int:
    """Generate embeddings for abstracts lacking vectors. Returns processed count."""
    pending = _load_pending_articles(db_path, limit)
    if not pending:
        return 0

    client = _get_bedrock_client()
    processed = 0
    for article_id, abstract in pending:
        chunks = _chunk_text(abstract, MAX_INPUT_CHARS)
        chunk_embeddings: List[List[float]] = []
        for chunk in chunks:
            chunk_embeddings.append(_embed_text(client, model_id, chunk))

        averaged = _average_embeddings(chunk_embeddings)
        _store_embedding(db_path, article_id, averaged)
        processed += 1
    return processed


def _chunk_text(text: str, max_chars: int) -> List[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for token in text.split():
        token_len = len(token) + 1  # include space
        if current and current_len + token_len > max_chars:
            chunks.append(" ".join(current))
            current = [token]
            current_len = len(token)
        else:
            current.append(token)
            current_len += token_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def _average_embeddings(embeddings: List[List[float]]) -> List[float]:
    if not embeddings:
        raise ValueError("No embeddings provided for averaging")
    length = len(embeddings[0])
    accum = [0.0] * length
    for emb in embeddings:
        if len(emb) != length:
            raise ValueError("Embedding dimensions mismatch during averaging")
        for idx, value in enumerate(emb):
            accum[idx] += value
    count = float(len(embeddings))
    return [value / count for value in accum]


def identify_clusters(
    db_path: Path,
    n_clusters: int = 10,
    random_state: int = 42,
) -> int:
    """Cluster embeddings and store cluster labels/distances. Returns clustered row count."""
    ids, vectors = _load_embeddings(db_path)
    if not vectors:
        return 0
    if len(vectors) < n_clusters:
        raise ValueError(
            f"Not enough embeddings ({len(vectors)}) for {n_clusters} clusters."
        )

    array = np.array(vectors)
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = kmeans.fit_predict(array)
    centers = kmeans.cluster_centers_
    distances = np.linalg.norm(array - centers[labels], axis=1)

    _store_clusters(db_path, ids, labels, distances)
    return len(ids)


def _load_embeddings(db_path: Path) -> Tuple[List[int], List[List[float]]]:
    query = "SELECT id, embedding_en FROM articles WHERE embedding_en IS NOT NULL"
    ids: List[int] = []
    vectors: List[List[float]] = []
    with sqlite3.connect(db_path) as conn:
        for row in conn.execute(query):
            embedding_json = row[1]
            if not embedding_json:
                continue
            vector = json.loads(embedding_json)
            if not isinstance(vector, list):
                continue
            ids.append(row[0])
            vectors.append(vector)
    return ids, vectors


def _store_clusters(
    db_path: Path,
    ids: Sequence[int],
    labels: Sequence[int],
    distances: Sequence[float],
) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "UPDATE articles SET cluster = ?, cluster_distance = ? WHERE id = ?",
            [
                (str(label), float(distance), article_id)
                for article_id, label, distance in zip(ids, labels, distances)
            ],
        )
        conn.commit()

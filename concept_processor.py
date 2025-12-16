"""Generate concise concept labels for articles using an LLM (AWS Bedrock)."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence

import boto3
import numpy as np

DEFAULT_MODEL_ID = "anthropic.claude-3-5-sonnet-20240620-v1:0"
EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
AI_REFERENCE_TERM = "Artificial Intelligence"
PROMPT_TEMPLATE = """Summarize the following abstract into a 1-3 word concept.
Abstract:
{abstract}

Return only the concept, no punctuation.
"""
KEYWORDS_PROMPT_TEMPLATE = (
    """Provide EXACTLY ten single English words that best describe the following abstract. 
    Consider 'Artificial Intelligence' as a synonym for 'AI', and include only 'AI' in the list for both cases. 
    Do not include 'Artificial' nor 'Intelligence' in the list if they are related to AI.\n"
    "Abstract:\n{abstract}\n\n"
    "Return only the ten words separated by commas, no numbering or extra text."""
)
SUMMARY_PROMPT_TEMPLATE = """Summarize the following abstract into one sentence.
Abstract:
{abstract}

Return only the summary, no punctuation.
"""
CLUSTER_NAME_PROMPT = """You are helping label article clusters.
Here are the key concepts for a cluster:
{concepts}

Provide a concise 1-4 word title that best represents this cluster. Return only the title."""
STOPWORDS = {
    "a",
    "an",
    "and",
    "the",
    "is",
    "are",
    "was",
    "were",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "from",
    "by",
    "about",
    "as",
    "at",
    "be",
    "this",
    "that",
    "these",
    "those",
    "into",
    "over",
    "under",
    "up",
    "down",
    "out",
    "off",
    "or",
    "but",
    "not",
}


def _get_bedrock_client():
    return boto3.client("bedrock-runtime")


def _load_pending_concepts(db_path: Path, limit: Optional[int]) -> List[tuple[int, str]]:
    query = "SELECT id, abstract_en FROM articles WHERE abstract_en != '' AND concept IS NULL ORDER BY article_order"
    if limit and limit > 0:
        query += f" LIMIT {int(limit)}"
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(query).fetchall()
        return [(row[0], row[1]) for row in rows]


def _store_concept(db_path: Path, article_id: int, concept: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE articles SET concept = ? WHERE id = ?",
            (concept.strip(), article_id),
        )
        conn.commit()


def _call_llm(client, model_id: str, prompt: str, max_tokens: int = 64) -> str:
    if model_id.startswith("anthropic."):
        body_dict = {
            "anthropic_version": "bedrock-2023-05-31",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        }
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
    else:
        body_dict = {
            "inputText": prompt,
            "textGenerationConfig": {
                "temperature": 0,
                "maxTokenCount": max_tokens,
            },
        }

    response = client.invoke_model(modelId=model_id, body=json.dumps(body_dict))
    payload = json.loads(response["body"].read())

    if model_id.startswith("anthropic."):
        output_messages = payload.get("output")
        if not output_messages and "content" in payload:
            output_messages = [
                {
                    "content": payload.get("content", []),
                }
            ]
        output_text = _extract_text_from_anthropic(output_messages)
    else:
        output_text = payload.get("outputText") or payload.get("results", [{}])[0].get("outputText", "")

    if not output_text:
        raise ValueError("LLM response missing output text")
    return output_text.strip()


def _extract_text_from_anthropic(messages: Optional[List[dict]]) -> str:
    if not messages:
        return ""
    texts: List[str] = []
    for message in messages:
        for block in message.get("content", []):
            if block.get("type") == "text" and block.get("text"):
                texts.append(block["text"])
    return " ".join(texts).strip()


def generate_summaries(
    db_path: Path,
    model_id: str = DEFAULT_MODEL_ID,
    limit: Optional[int] = None,
) -> int:
    """Generate 1-5 word summaries for abstracts lacking them."""
    pending = _load_pending_summaries(db_path, limit)
    if not pending:
        return 0

    client = _get_bedrock_client()
    processed = 0
    total = len(pending)
    for article_id, abstract in pending:
        prompt = SUMMARY_PROMPT_TEMPLATE.format(abstract=abstract[:2000])
        summary = _call_llm(client, model_id, prompt)
        _store_summary(db_path, article_id, summary)
        processed += 1
        _print_progress("Summaries", processed, total)
    return processed


def _load_pending_summaries(db_path: Path, limit: Optional[int]) -> List[tuple[int, str]]:
    query = "SELECT id, abstract_en FROM articles WHERE abstract_en != '' AND summary IS NULL ORDER BY article_order"
    if limit and limit > 0:
        query += f" LIMIT {int(limit)}"
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(query).fetchall()
        return [(row[0], row[1]) for row in rows]


def _store_summary(db_path: Path, article_id: int, summary: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE articles SET summary = ? WHERE id = ?",
            (summary.strip(), article_id),
        )
        conn.commit()


def generate_concepts(
    db_path: Path,
    model_id: str = DEFAULT_MODEL_ID,
    limit: Optional[int] = None,
) -> int:
    """Generate concise concepts for abstracts lacking them."""
    pending = _load_pending_concepts(db_path, limit)
    if not pending:
        return 0

    client = _get_bedrock_client()
    processed = 0
    total = len(pending)
    for article_id, abstract in pending:
        prompt = PROMPT_TEMPLATE.format(abstract=abstract[:2000])
        concept = _call_llm(client, model_id, prompt)
        _store_concept(db_path, article_id, concept)
        processed += 1
        _print_progress("Concepts", processed, total)
    return processed


def generate_concept_lists(
    db_path: Path,
    concept_model_id: str = DEFAULT_MODEL_ID,
    embedding_model_id: str = EMBEDDING_MODEL_ID,
    limit: Optional[int] = None,
) -> int:
    pending = _load_pending_concept_lists(db_path, limit)
    if not pending:
        return 0

    text_client = _get_bedrock_client()
    embed_client = _get_bedrock_client()
    processed = 0
    total = len(pending)
    for article_id, abstract, embedding_json in pending:
        article_vec = np.array(json.loads(embedding_json), dtype=float)
        if article_vec.size == 0:
            continue
        words = _generate_keywords(text_client, concept_model_id, abstract)
        if not words:
            continue
        entries = []
        for word in words:
            try:
                term_vec = np.array(_embed_term(embed_client, embedding_model_id, word), dtype=float)
                distance = _cosine_distance(article_vec, term_vec)
            except Exception:
                distance = 1.0
            entries.append({"word": word, "distance": distance})
        if entries:
            _store_concept_list(db_path, article_id, entries)
            processed += 1
            _print_progress("Concept lists", processed, total)
    return processed


def _print_progress(task: str, processed: int, total: int) -> None:
    percent = (processed / total * 100) if total else 100.0
    print(f"{task}: {processed}/{total} ({percent:.1f}%)", flush=True)


def _load_pending_concept_lists(db_path: Path, limit: Optional[int]) -> List[tuple[int, str, str]]:
    query = "SELECT id, abstract_en, embedding_en FROM articles WHERE embedding_en IS NOT NULL AND concept_list IS NULL"
    if limit and limit > 0:
        query += f" LIMIT {int(limit)}"
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return rows


def _generate_keywords(client, model_id: str, abstract: str) -> List[str]:
    prompt = KEYWORDS_PROMPT_TEMPLATE.format(abstract=abstract[:2000])
    response = _call_llm(client, model_id, prompt)
    words = _extract_words(response)
    if len(words) < 10:
        # fallback to high-frequency words from the abstract itself
        abstract_words = _extract_words(abstract)
        for word in abstract_words:
            if len(words) == 10:
                break
            if word not in words:
                words.append(word)
    if len(words) < 10:
        # final fallback: pad with generic tokens
        while len(words) < 10:
            words.append(f"Concept{len(words)+1}")
    return words[:10]


def _extract_words(text: str) -> List[str]:
    matches = re.findall(r"[A-Za-z]+", text)
    seen = set()
    words: List[str] = []
    for match in matches:
        normalized = match.capitalize()
        key = normalized.lower()
        if key in STOPWORDS:
            continue
        if key in seen:
            continue
        seen.add(key)
        words.append(normalized)
        if len(words) == 10:
            break
    return words


def _embed_term(client, model_id: str, text: str) -> Sequence[float]:
    body = json.dumps({"inputText": text})
    response = client.invoke_model(modelId=model_id, body=body)
    payload = json.loads(response["body"].read())
    embedding = payload.get("embedding") or payload.get("vector")
    if embedding is None:
        raise ValueError("Embedding response missing vector")
    return embedding


def _cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    min_len = min(vec_a.shape[0], vec_b.shape[0])
    vec_a = vec_a[:min_len]
    vec_b = vec_b[:min_len]
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 1.0
    cosine_sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return float(1 - cosine_sim)


def _store_concept_list(db_path: Path, article_id: int, entries: List[dict]) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE articles SET concept_list = ? WHERE id = ?",
            (json.dumps(entries), article_id),
        )
        conn.commit()


def compute_ai_distance(
    db_path: Path,
    embedding_model_id: str = EMBEDDING_MODEL_ID,
    limit: Optional[int] = None,
) -> int:
    pending = _load_pending_ai_distance(db_path, limit)
    if not pending:
        return 0

    client = _get_bedrock_client()
    ai_vector = np.array(_embed_term(client, embedding_model_id, AI_REFERENCE_TERM), dtype=float)
    processed = 0
    for article_id, embedding_json in pending:
        vec = np.array(json.loads(embedding_json), dtype=float)
        if vec.size == 0:
            continue
        distance = _cosine_distance(vec, ai_vector)
        _store_ai_distance(db_path, article_id, distance)
        processed += 1
    return processed


def _load_pending_ai_distance(db_path: Path, limit: Optional[int]) -> List[tuple[int, str]]:
    query = "SELECT id, embedding_en FROM articles WHERE embedding_en IS NOT NULL AND ai_distance IS NULL"
    if limit and limit > 0:
        query += f" LIMIT {int(limit)}"
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return rows


def _store_ai_distance(db_path: Path, article_id: int, distance: float) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE articles SET ai_distance = ? WHERE id = ?",
            (float(distance), article_id),
        )
        conn.commit()


def export_concept_weights(
    db_path: Path,
    output_dir: Path,
    year: int | None = None,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        if year is not None:
            return _export_concept_weights_for_year(conn, output_dir, year)

        distinct_years = [row[0] for row in conn.execute(
            "SELECT DISTINCT year FROM articles WHERE concept_list IS NOT NULL"
        )]
        # Ensure deterministic ordering: numeric years ascending, followed by NULL if present
        distinct_years = sorted(distinct_years, key=lambda value: (value is None, value or 0))
        total_rows = 0
        for year_value in distinct_years:
            total_rows += _export_concept_weights_for_year(conn, output_dir, year_value)
        return total_rows


def export_ai_education_cluster_weights(
    db_path: Path,
    output_dir: Path,
) -> int:
    """Export wordcloud weights for articles in the 'AI in Education' cluster only.
    
    Combines all years into a single file: wordcloud_ai_education.csv
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with sqlite3.connect(db_path) as conn:
        # Find the cluster ID for "AI in Education"
        cluster_id_row = conn.execute(
            "SELECT cluster FROM cluster_labels WHERE LOWER(name) LIKE '%ai%education%' OR LOWER(name) LIKE '%ai in education%'"
        ).fetchone()
        
        if not cluster_id_row:
            print("Warning: 'AI in Education' cluster not found")
            return 0
        
        cluster_id = cluster_id_row[0]
        
        # Get all concept lists for articles in this cluster (all years)
        rows = conn.execute(
            "SELECT concept_list FROM articles WHERE concept_list IS NOT NULL AND cluster = ?",
            (cluster_id,),
        ).fetchall()
        
        if not rows:
            print(f"Warning: No articles found in cluster {cluster_id}")
            return 0
        
        word_totals: dict[str, int] = {}
        for (concept_json,) in rows:
            if not concept_json:
                continue
            entries = json.loads(concept_json)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                word = entry.get("word")
                distance = float(entry.get("distance", 1.0))
                if not word:
                    continue
                normalized_word = _normalize_concept(word)
                weight = _distance_to_weight(distance)
                word_totals[normalized_word] = word_totals.get(normalized_word, 0) + weight
        
        if not word_totals:
            return 0
        
        sorted_items = sorted(word_totals.items(), key=lambda item: item[1], reverse=True)
        out_path = output_dir / "wordcloud_ai_education.csv"
        with out_path.open("w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["word", "weight"])
            writer.writerows(sorted_items)
        
        print(f"Exported {len(rows)} articles from 'AI in Education' cluster to {out_path}")
        return len(sorted_items)


def _export_concept_weights_for_year(
    conn: sqlite3.Connection,
    output_dir: Path,
    year: int | None,
) -> int:
    if year is None:
        rows = conn.execute(
            "SELECT concept_list FROM articles WHERE concept_list IS NOT NULL AND year IS NULL"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT concept_list FROM articles WHERE concept_list IS NOT NULL AND year = ?",
            (year,),
        ).fetchall()

    word_totals: dict[str, int] = {}
    for (concept_json,) in rows:
        if not concept_json:
            continue
        entries = json.loads(concept_json)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            word = entry.get("word")
            distance = float(entry.get("distance", 1.0))
            if not word:
                continue
            normalized_word = _normalize_concept(word)
            weight = _distance_to_weight(distance)
            word_totals[normalized_word] = word_totals.get(normalized_word, 0) + weight

    if not word_totals:
        return 0

    sorted_items = sorted(word_totals.items(), key=lambda item: item[1], reverse=True)
    year_label = str(year) if year is not None else "unknown"
    out_path = output_dir / f"wordcloud_{year_label}.csv"
    with out_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["word", "weight"])
        writer.writerows(sorted_items)
    return len(sorted_items)


def _normalize_concept(word: str) -> str:
    """Normalize concept words to aggregate similar terms.
    
    Specifically handles:
    - "AI" and "Artificial Intelligence" -> "Artificial Intelligence"
    - Keeps "Artificial" and "Intelligence" separate if not together
    """
    normalized = word.strip()
    
    # Check if it's exactly "AI" (case-insensitive)
    if normalized.lower() == "ai":
        return "Artificial Intelligence"
    
    # Check if it's "Artificial Intelligence" in any case variation
    if normalized.lower() == "artificial intelligence":
        return "Artificial Intelligence"
    
    # Return the original word for all other cases (including "Artificial" or "Intelligence" alone)
    return normalized


def _distance_to_weight(distance: float) -> float:
    clamped = max(0.0, min(2.0, float(distance)))
    weight = int(round((2.0 - clamped) / 2.0 * 100.0))
    return max(0, min(100, weight))


def generate_cluster_names(
    db_path: Path,
    model_id: str = DEFAULT_MODEL_ID,
    concepts_per_cluster: int = 50,
) -> int:
    cluster_concepts = _load_clusters_without_names(db_path, concepts_per_cluster)
    if not cluster_concepts:
        return 0

    client = _get_bedrock_client()
    updated = 0
    for cluster_id, concepts in cluster_concepts.items():
        concept_lines = "\n".join(f"- {concept}" for concept in concepts)
        prompt = CLUSTER_NAME_PROMPT.format(concepts=concept_lines[:4000])
        name = _call_llm(client, model_id, prompt)
        _store_cluster_name(db_path, cluster_id, name)
        updated += 1
    return updated


def _load_clusters_without_names(db_path: Path, per_cluster_limit: int) -> Dict[str, List[str]]:
    query = """
        SELECT a.cluster, a.concept
        FROM articles a
        LEFT JOIN cluster_labels cl ON a.cluster = cl.cluster
        WHERE a.cluster IS NOT NULL
          AND a.concept IS NOT NULL
          AND a.concept <> ''
          AND cl.cluster IS NULL
        ORDER BY a.cluster, a.article_order
    """
    clusters: Dict[str, List[str]] = {}
    with sqlite3.connect(db_path) as conn:
        for cluster_value, concept in conn.execute(query):
            cluster_key = str(cluster_value)
            bucket = clusters.setdefault(cluster_key, [])
            if len(bucket) < per_cluster_limit:
                bucket.append(concept)
    return {key: value for key, value in clusters.items() if value}


def _store_cluster_name(db_path: Path, cluster_id: str, name: str) -> None:
    with sqlite3.connect(db_path) as conn:
        _ensure_cluster_label_table(conn)
        conn.execute(
            """
            INSERT INTO cluster_labels (cluster, name, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(cluster) DO UPDATE SET name = excluded.name, updated_at = CURRENT_TIMESTAMP
            """,
            (cluster_id, name.strip()),
        )
        conn.commit()


def _ensure_cluster_label_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cluster_labels (
            cluster TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()

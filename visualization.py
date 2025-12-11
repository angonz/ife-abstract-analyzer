"""Interactive visualization helpers for article embeddings."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from embedding_processor import DEFAULT_MODEL_ID as DEFAULT_EMBED_MODEL
from embedding_processor import _get_bedrock_client as _get_embed_client
from concept_processor import _call_llm  # reuse request logic


@dataclass
class EmbeddedArticle:
    label: str
    vector: np.ndarray
    cluster: Optional[int]
    cluster_name: str
    year: Optional[int]


def display_cluster_scatter(
    db_path: Path,
    method: str = "pca",
    limit: Optional[int] = None,
    output_path: Optional[Path] = None,
    show: bool = True,
    axis_terms: Tuple[str, str] | None = None,
    axis_model_id: str | None = None,
    x_min: Optional[float] = None,
    x_max: Optional[float] = None,
    y_min: Optional[float] = None,
    y_max: Optional[float] = None,
) -> int:
    """Project embeddings to 2D and plot interactive clusters grouped by year."""

    articles = _load_embedded_articles(db_path, limit)
    if not articles:
        raise ValueError("No embedded articles found. Run --embed first.")

    vectors = np.stack([article.vector for article in articles])
    if method == "semantic":
        coords = _project_semantic_axes(
            vectors,
            axis_terms or ("Artificial Intelligence", "Innovation"),
            model_id=axis_model_id or DEFAULT_EMBED_MODEL,
        )
        x_axis_title, y_axis_title = axis_terms or ("Artificial Intelligence", "Innovation")
    else:
        coords = _project_vectors(vectors, method)
        x_axis_title = "Component 1"
        y_axis_title = "Component 2"

    year_labels = [_format_year(article.year) for article in articles]
    unique_years = _unique_years(year_labels)
    cluster_ids = [_normalize_cluster(article.cluster) for article in articles]
    cluster_colors = _build_cluster_color_map(cluster_ids)

    traces = _build_year_traces(articles, coords, year_labels, unique_years, cluster_ids, cluster_colors)
    traces += _build_cluster_legend_traces(cluster_colors, articles)

    fig = go.Figure(data=traces)
    
    x_range = [x_min, x_max] if x_min is not None and x_max is not None else [-0.6, 0.6]
    y_range = [y_min, y_max] if y_min is not None and y_max is not None else [-0.6, 0.6]
    
    fig.update_layout(
        title=f"Article Embeddings ({method.upper()})",
        xaxis_title=x_axis_title,
        yaxis_title=y_axis_title,
        xaxis=dict(range=x_range),
        yaxis=dict(range=y_range),
        template="plotly_white",
        legend=dict(title="Toggle layers", itemsizing="constant"),
        updatemenus=_build_year_buttons(unique_years, len(cluster_colors)),
    )

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path), include_plotlyjs="cdn", auto_open=False)

    if show:
        fig.show()

    return len(articles)


def _load_embedded_articles(db_path: Path, limit: Optional[int]) -> List[EmbeddedArticle]:
    query = (
        "SELECT a.article_order, a.source_file, a.embedding_en, a.cluster, a.year, cl.name "
        "FROM articles a "
        "LEFT JOIN cluster_labels cl ON a.cluster = cl.cluster "
        "WHERE a.embedding_en IS NOT NULL"
    )
    if limit and limit > 0:
        query += f" LIMIT {int(limit)}"

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(query).fetchall()

    articles: List[EmbeddedArticle] = []
    for order, source_file, embedding_json, cluster_value, year_value, cluster_name in rows:
        if not embedding_json:
            continue
        vector_arr = np.array(json.loads(embedding_json), dtype=float)
        if vector_arr.size == 0:
            continue
        label = f"{source_file} #{order}"
        cluster = _normalize_cluster(cluster_value)
        year = int(year_value) if isinstance(year_value, int) else None
        articles.append(
            EmbeddedArticle(
                label=label,
                vector=vector_arr,
                cluster=cluster,
                cluster_name=cluster_name or _cluster_label(cluster),
                year=year,
            )
        )
    return articles


def _project_vectors(vectors: np.ndarray, method: str) -> np.ndarray:
    if vectors.ndim != 2:
        raise ValueError("Vectors array must be 2-dimensional")
    if method.lower() == "tsne":
        perplexity = max(5, min(30, vectors.shape[0] // 3 or 5))
        reducer = TSNE(n_components=2, perplexity=perplexity, learning_rate="auto", init="random", random_state=42)
        return reducer.fit_transform(vectors)
    reducer = PCA(n_components=2, random_state=42)
    return reducer.fit_transform(vectors)


def _project_semantic_axes(
    vectors: np.ndarray,
    axis_terms: Tuple[str, str],
    model_id: str,
) -> np.ndarray:
    client = _get_embed_client()
    axis_vectors = [_embed_term_vector(client, model_id, term) for term in axis_terms]
    normalized_axes = [_normalize_vector(vec) for vec in axis_vectors]
    coords = []
    for vector in vectors:
        norm_vec = _normalize_vector(vector)
        coords.append([float(np.dot(norm_vec, normalized_axes[0])), float(np.dot(norm_vec, normalized_axes[1]))])
    return np.array(coords)


def _embed_term_vector(client, model_id: str, term: str) -> np.ndarray:
    body = json.dumps({"inputText": term})
    response = client.invoke_model(modelId=model_id, body=body)
    payload = json.loads(response["body"].read())
    embedding = payload.get("embedding") or payload.get("vector")
    if embedding is None:
        raise ValueError("Embedding response missing vector field")
    return np.array(embedding, dtype=float)


def _normalize_vector(vector: Sequence[float]) -> np.ndarray:
    arr = np.array(vector, dtype=float)
    norm = np.linalg.norm(arr)
    if norm == 0:
        return arr
    return arr / norm


def _build_year_traces(
    articles: List[EmbeddedArticle],
    coords: np.ndarray,
    year_labels: List[str],
    unique_years: List[str],
    cluster_ids: List[int],
    cluster_colors: Dict[int, str],
) -> List[go.Scatter]:
    traces: List[go.Scatter] = []
    for year_label in unique_years:
        indices = [i for i, label in enumerate(year_labels) if label == year_label]
        if not indices:
            continue
        traces.append(
            go.Scatter(
                x=coords[indices, 0],
                y=coords[indices, 1],
                mode="markers",
                name=f"Year {year_label}",
                legendgroup="year",
                marker=dict(
                    size=9,
                    opacity=0.9,
                    color=[cluster_colors[cluster_ids[i]] for i in indices],
                    line=dict(width=0.6, color="#FFFFFF"),
                ),
                text=[articles[i].label for i in indices],
                customdata=[articles[i].cluster_name for i in indices],
                hovertemplate="Article: %{text}<br>Year: "
                + year_label
                + "<br>%{customdata}<extra></extra>",
                visible=True,
            )
        )
    return traces


def _build_cluster_legend_traces(cluster_colors: Dict[int, str], articles: List[EmbeddedArticle]) -> List[go.Scatter]:
    traces: List[go.Scatter] = []
    cluster_names = _cluster_name_map(articles)
    for cluster_value, color in cluster_colors.items():
        traces.append(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=color),
                legendgroup="cluster",
                name=cluster_names.get(cluster_value, _cluster_label(cluster_value)),
                showlegend=True,
            )
        )
    return traces


def _build_year_buttons(unique_years: List[str], cluster_trace_count: int) -> List[dict]:
    if not unique_years:
        return []
    year_count = len(unique_years)
    total_traces = year_count + cluster_trace_count
    buttons = []
    all_visible = [True] * total_traces
    buttons.append(
        dict(
            label="All years",
            method="update",
            args=[{"visible": all_visible}],
        )
    )
    for year_index, year_label in enumerate(unique_years):
        visible = [False] * year_count
        visible[year_index] = True
        visible += [True] * cluster_trace_count
        buttons.append(
            dict(
                label=year_label,
                method="update",
                args=[{"visible": visible}],
            )
        )
    return [dict(type="dropdown", x=1.05, y=0.5, showactive=True, buttons=buttons)]


def _build_cluster_color_map(clusters: List[int]) -> Dict[int, str]:
    unique_clusters = sorted(set(clusters)) or [-1]
    palette = qualitative.Safe + qualitative.Light24
    color_map: Dict[int, str] = {}
    for idx, cluster in enumerate(unique_clusters):
        color_map[cluster] = palette[idx % len(palette)]
    return color_map


def _normalize_cluster(cluster_value: Optional[int]) -> int:
    try:
        return int(cluster_value)
    except (TypeError, ValueError):
        return -1


def _cluster_label(cluster_value: int) -> str:
    return "Unclustered" if cluster_value == -1 else f"Cluster {cluster_value}"


def _cluster_name_map(articles: List[EmbeddedArticle]) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    for article in articles:
        if article.cluster is None:
            continue
        mapping.setdefault(article.cluster, article.cluster_name)
    return mapping


def _format_year(year: Optional[int]) -> str:
    return str(year) if year is not None else "Unknown"


def _unique_years(year_labels: List[str]) -> List[str]:
    return sorted(set(year_labels), key=lambda value: (value == "Unknown", value))

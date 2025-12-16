#!/usr/bin/env python
"""CLI entrypoint for extracting bilingual abstracts from LIBRO2025-3 PDF."""

from __future__ import annotations

import argparse
from pathlib import Path

INGEST_HELP = "Parse the PDF and store the abstracts into the SQLite database (optionally specify a PDF path)"

from libro_processor import ingest
from embedding_processor import process_embeddings, identify_clusters
from concept_processor import (
    generate_concepts,
    generate_concept_lists,
    compute_ai_distance,
    export_concept_weights,
    export_ai_education_cluster_weights,
    generate_cluster_names,
    generate_summaries,
)
from visualization import display_cluster_scatter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/articles.db"), help="SQLite database output path")
    
    import sys
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(0)
    parser.add_argument(
        "--ingest",
        nargs="?",
        const="LIBRO2025-3.pdf",
        default=None,
        metavar="PDF",
        help=INGEST_HELP,
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Optional publication year to store with ingested abstracts",
    )
    parser.add_argument(
        "--embed",
        action="store_true",
        help="Generate embeddings for English abstracts and store them in the database",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional AWS Bedrock model ID to override the default embedding model",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of abstracts to embed in this run",
    )
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="Cluster embeddings and store cluster labels/distances",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=10,
        help="Number of clusters to compute when --cluster is used",
    )
    parser.add_argument(
        "--concepts",
        action="store_true",
        help="Generate concept labels for abstracts via LLM and store them",
    )
    parser.add_argument(
        "--summaries",
        action="store_true",
        help="Generate 1-5 word summaries for abstracts via LLM and store them",
    )
    parser.add_argument(
        "--concept-model-id",
        type=str,
        default=None,
        help="Optional Bedrock model ID for concept generation",
    )
    parser.add_argument(
        "--concept-lists",
        action="store_true",
        help="Generate related concept lists with distances for each article",
    )
    parser.add_argument(
        "--concept-list-embed-model-id",
        type=str,
        default=None,
        help="Optional embedding model ID for concept list generation",
    )
    parser.add_argument(
        "--name-clusters",
        action="store_true",
        help="Generate descriptive names for each cluster based on article concepts",
    )
    parser.add_argument(
        "--ai-distance",
        action="store_true",
        help="Calculate distance between each article and the 'Artificial Intelligence' concept",
    )
    parser.add_argument(
        "--plot-clusters",
        action="store_true",
        help="Display a 2D scatter plot of embeddings colored by cluster",
    )
    parser.add_argument(
        "--plot-method",
        choices=["pca", "tsne", "semantic"],
        default="pca",
        help="Projection method to use when plotting clusters",
    )
    parser.add_argument(
        "--plot-limit",
        type=int,
        default=None,
        help="Optional maximum number of articles to include in the cluster plot",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional file path to save the cluster plot image",
    )
    parser.add_argument(
        "--plot-axis-x",
        type=str,
        default="Artificial Intelligence",
        help="Semantic axis term for X when --plot-method semantic",
    )
    parser.add_argument(
        "--plot-axis-y",
        type=str,
        default="Innovation",
        help="Semantic axis term for Y when --plot-method semantic",
    )
    parser.add_argument(
        "--plot-axis-model-id",
        type=str,
        default="amazon.titan-embed-text-v2:0",
        help="Embedding model to use for semantic axis projections",
    )
    parser.add_argument(
        "--plot-x-min",
        type=float,
        default=None,
        help="Minimum value for x-axis in plot",
    )
    parser.add_argument(
        "--plot-x-max",
        type=float,
        default=None,
        help="Maximum value for x-axis in plot",
    )
    parser.add_argument(
        "--plot-y-min",
        type=float,
        default=None,
        help="Minimum value for y-axis in plot",
    )
    parser.add_argument(
        "--plot-y-max",
        type=float,
        default=None,
        help="Maximum value for y-axis in plot",
    )
    parser.add_argument(
        "--export-concepts",
        nargs="?",
        type=Path,
        const=Path("data"),
        default=None,
        metavar="DIR",
        help="Optional directory to export aggregated concept weights",
    )
    parser.add_argument(
        "--export-year",
        type=int,
        default=None,
        help="When exporting concept weights, filter and name CSVs by this year",
    )
    parser.add_argument(
        "--export-ai-education",
        nargs="?",
        type=Path,
        const=Path("data"),
        default=None,
        metavar="DIR",
        help="Export concept weights for 'AI in Education' cluster only (all years combined)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.ingest:
        pdf_path = Path(args.ingest)
        article_count, row_count = ingest(pdf_path, args.db, year=args.year)
        print(f"Parsed {article_count} articles and stored {row_count} rows into {args.db}")
    if args.embed:
        processed = process_embeddings(
            args.db,
            model_id=args.model_id or "amazon.titan-embed-text-v2:0",
            limit=args.limit,
        )
        print(f"Generated embeddings for {processed} articles in {args.db}")
    if args.cluster:
        clustered = identify_clusters(args.db, n_clusters=args.clusters)
        print(f"Clustered {clustered} articles into {args.clusters} groups")
    if args.concepts:
        concept_count = generate_concepts(
            args.db,
            model_id=args.concept_model_id or "anthropic.claude-3-5-sonnet-20240620-v1:0",
            limit=args.limit,
        )
        print(f"Generated concepts for {concept_count} articles in {args.db}")
    if args.summaries:
        summary_count = generate_summaries(
            args.db,
            model_id=args.concept_model_id or "anthropic.claude-3-5-sonnet-20240620-v1:0",
            limit=args.limit,
        )
        print(f"Generated summaries for {summary_count} articles in {args.db}")
    if args.concept_lists:
        list_count = generate_concept_lists(
            args.db,
            concept_model_id=args.concept_model_id or "anthropic.claude-3-5-sonnet-20240620-v1:0",
            embedding_model_id=args.concept_list_embed_model_id or "amazon.titan-embed-text-v2:0",
            limit=args.limit,
        )
        print(f"Generated concept lists for {list_count} articles in {args.db}")
    if args.name_clusters:
        named = generate_cluster_names(
            args.db,
            model_id=args.concept_model_id or "anthropic.claude-3-5-sonnet-20240620-v1:0",
        )
        print(f"Named {named} clusters in {args.db}")
    if args.ai_distance:
        ai_count = compute_ai_distance(
            args.db,
            embedding_model_id=args.concept_list_embed_model_id or "amazon.titan-embed-text-v2:0",
            limit=args.limit,
        )
        print(f"Computed AI distances for {ai_count} articles in {args.db}")
    if args.plot_clusters:
        plotted = display_cluster_scatter(
            args.db,
            method=args.plot_method,
            limit=args.plot_limit,
            output_path=args.plot_output,
            show=True,
            axis_terms=(args.plot_axis_x, args.plot_axis_y),
            axis_model_id=args.plot_axis_model_id,
            x_min=args.plot_x_min,
            x_max=args.plot_x_max,
            y_min=args.plot_y_min,
            y_max=args.plot_y_max,
        )
        print(f"Plotted {plotted} articles from {args.db}")
    if args.export_concepts:
        rows = export_concept_weights(args.db, args.export_concepts, year=args.export_year)
        print(f"Exported {rows} concept weight rows to {args.export_concepts}")
    if args.export_ai_education:
        rows = export_ai_education_cluster_weights(args.db, args.export_ai_education)
        print(f"Exported {rows} concept weight rows for 'AI in Education' cluster to {args.export_ai_education}")
    if not any(
        [
            args.ingest,
            args.embed,
            args.cluster,
            args.concepts,
            args.summaries,
            args.concept_lists,
            args.name_clusters,
            args.ai_distance,
            args.plot_clusters,
            args.export_concepts,
            args.export_ai_education,
        ]
    ):
        print("No action taken. Use --ingest and/or --embed.")


if __name__ == "__main__":
    main()

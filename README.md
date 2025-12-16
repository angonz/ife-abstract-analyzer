# IFE Abstract Analyzer

Python CLI workflow for parsing Institute for the Future of Education conference proceedings, storing article abstracts in SQLite, generating embeddings, clustering, producing concept metadata via AWS Bedrock, and exporting wordcloud-ready CSVs.

**Author:** Andrés González (<andres@aulasneo.com>)

## Features

1. **Ingestion** (PDF or CSV)
   - Extracts English abstracts from conference PDFs using pdfplumber.
   - Imports IEEE/CSV exports containing `Abstract` and `Publication Year` columns.
   - Persists article order, start page, abstract text, source filename, and year in `data/articles.db` (SQLite).
   - UPSERTS by `(article_order, source_file)` so re-ingesting a file refreshes its rows without touching others.
2. **Embeddings**
   - Calls AWS Bedrock (default `amazon.titan-embed-text-v2:0`) to embed English abstracts.
   - Handles token limits via chunking and averages chunk embeddings.
3. **Clustering**
   - Runs KMeans on embedding vectors, storing `cluster` and `cluster_distance` fields.
4. **Concept Labels**
   - Uses an LLM (default `anthropic.claude-3-5-sonnet-20240620-v1:0`) to generate 1–3 word concepts per abstract.
5. **Summaries**
   - Generates 1–5 word summaries for each abstract via LLM and stores them in the `summary` column.
6. **Concept Lists & Weights**
   - Requests exactly 10 English keywords per article, filters stopwords, and stores distances.
   - Converts concept distances into integer weights for wordclouds.
7. **AI Distance**
   - Computes cosine distance from each embedding to the concept "Artificial Intelligence."
8. **Cluster Naming**
   - Uses an LLM to generate 1–4 word names for each cluster based on member concepts.
   - Stores names in `cluster_labels` table and uses them in visualizations.
9. **Interactive Plotting**
   - Generates interactive Plotly scatter plots with year filtering and cluster name labels.
   - Supports PCA, t‑SNE, and semantic axis projection (user‑defined axes).
10. **Wordcloud Export**
   - Aggregates concept weights per year. `--export-year` restricts to a single year; otherwise exports one CSV per year (plus `unknown` if missing).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ensure AWS credentials are configured (e.g., via `~/.aws/credentials`) with access to Bedrock models used above.

## CLI Usage

Run `./main.py` without arguments to display help. The CLI supports the following operations:

### Global Options

- `--db PATH` — SQLite database path (default: `data/articles.db`)

### 1. Ingest (PDF or CSV)

```bash
./main.py --ingest "Libro de Contribuciones CIIE 2023.pdf" --year 2023
./main.py --ingest export2025.12.01-13.15.37.csv
```

**Options:**
- `--ingest [PDF]` — Parse PDF or CSV and store abstracts (default: `LIBRO2025-3.pdf`)
- `--year YEAR` — Publication year for ingested abstracts (optional; used when source lacks per-article year)

**Notes:**
- PDF ingests extract English abstracts using pdfplumber
- CSV ingests read `Abstract`, `Start Page`, `Publication Year` columns
- Re-ingesting a file updates its rows without affecting other sources

### 2. Embed (AWS Bedrock Embeddings)

```bash
./main.py --embed --model-id amazon.titan-embed-text-v2:0 --limit 50
```

**Options:**
- `--embed` — Generate embeddings for English abstracts
- `--model-id MODEL` — AWS Bedrock model ID (default: `amazon.titan-embed-text-v2:0`)
- `--limit N` — Maximum number of abstracts to embed in this run

### 3. Cluster

```bash
./main.py --cluster --clusters 12
```

**Options:**
- `--cluster` — Cluster embeddings using KMeans
- `--clusters N` — Number of clusters (default: 10)

### 4. Concept Labels

```bash
./main.py --concepts --concept-model-id anthropic.claude-3-5-sonnet-20240620-v1:0
```

**Options:**
- `--concepts` — Generate 1–3 word concept labels via LLM
- `--concept-model-id MODEL` — Bedrock model ID (default: `anthropic.claude-3-5-sonnet-20240620-v1:0`)
- `--limit N` — Maximum number of abstracts to process

### 5. Summaries

```bash
./main.py --summaries --concept-model-id anthropic.claude-3-5-sonnet-20240620-v1:0
```

**Options:**
- `--summaries` — Generate 1–5 word summaries via LLM
- `--concept-model-id MODEL` — Bedrock model ID (default: `anthropic.claude-3-5-sonnet-20240620-v1:0`)
- `--limit N` — Maximum number of abstracts to process

### 6. Concept Lists (10 Keywords + Distances)

```bash
./main.py --concept-lists \
  --concept-model-id anthropic.claude-3-5-sonnet-20240620-v1:0 \
  --concept-list-embed-model-id amazon.titan-embed-text-v2:0
```

**Options:**
- `--concept-lists` — Generate 10 keywords per article with distance weights
- `--concept-model-id MODEL` — LLM model for keyword generation
- `--concept-list-embed-model-id MODEL` — Embedding model for distance calculation
- `--limit N` — Maximum number of abstracts to process

### 7. AI Distance

```bash
./main.py --ai-distance --concept-list-embed-model-id amazon.titan-embed-text-v2:0
```

**Options:**
- `--ai-distance` — Calculate distance to "Artificial Intelligence" concept
- `--concept-list-embed-model-id MODEL` — Embedding model (default: `amazon.titan-embed-text-v2:0`)
- `--limit N` — Maximum number of abstracts to process

### 8. Cluster Naming

```bash
./main.py --name-clusters --concept-model-id anthropic.claude-3-5-sonnet-20240620-v1:0
```

**Options:**
- `--name-clusters` — Generate 1–4 word names for each cluster
- `--concept-model-id MODEL` — LLM model (default: `anthropic.claude-3-5-sonnet-20240620-v1:0`)

### 9. Interactive Plotting

```bash
# PCA projection
./main.py --plot-clusters --plot-method pca --plot-output plots/embeddings.html

# t-SNE projection with limited articles
./main.py --plot-clusters --plot-method tsne --plot-limit 500

# Semantic axes projection with custom axis ranges
./main.py --plot-clusters --plot-method semantic \
  --plot-axis-x "Artificial Intelligence" \
  --plot-axis-y "Innovation" \
  --plot-axis-model-id amazon.titan-embed-text-v2:0 \
  --plot-x-min -0.1 --plot-x-max 0.5 \
  --plot-y-min -0.1 --plot-y-max 0.6
```

**Options:**
- `--plot-clusters` — Display interactive 2D scatter plot
- `--plot-method {pca,tsne,semantic}` — Projection method (default: `pca`)
  - `pca` — Principal Component Analysis
  - `tsne` — t-Distributed Stochastic Neighbor Embedding
  - `semantic` — Project onto user-defined semantic axes
- `--plot-limit N` — Maximum number of articles to plot
- `--plot-output FILE` — Save plot to HTML file (optional)
- `--plot-axis-x TERM` — Semantic axis term for X (default: `"Artificial Intelligence"`)
- `--plot-axis-y TERM` — Semantic axis term for Y (default: `"Innovation"`)
- `--plot-axis-model-id MODEL` — Embedding model for semantic axes (default: `amazon.titan-embed-text-v2:0`)
- `--plot-x-min VALUE` — Minimum value for x-axis
- `--plot-x-max VALUE` — Maximum value for x-axis
- `--plot-y-min VALUE` — Minimum value for y-axis
- `--plot-y-max VALUE` — Maximum value for y-axis

**Notes:**
- Axis range defaults to `[-0.6, 0.6]` if not specified
- Both min and max must be provided for an axis to override defaults
- Plots include year filtering buttons and cluster name labels
- Hover over points to see article details

### 10. Wordcloud Export

```bash
# Export single year
./main.py --export-concepts data/wordclouds --export-year 2024

# Export all years (one CSV per year)
./main.py --export-concepts data/wordclouds

# Export AI in Education cluster only (all years combined)
./main.py --export-ai-education data/wordclouds
```

**Options:**
- `--export-concepts [DIR]` — Export aggregated concept weights (default: `data`)
- `--export-year YEAR` — Filter and name CSV by specific year
- `--export-ai-education [DIR]` — Export concept weights for 'AI in Education' cluster only (default: `data`)

**Notes:**
- Outputs `wordcloud_<year>.csv` files with concept weights
- Unknown years export to `wordcloud_unknown.csv`
- AI in Education cluster exports to `wordcloud_ai_education.csv` (all years combined)
- "AI" and "Artificial Intelligence" are automatically consolidated as a single concept in all exports
- "Artificial" and "Intelligence" remain separate when not appearing together

### Chaining Operations

You can chain multiple operations in one run:

```bash
./main.py --embed --cluster --concepts --plot-clusters
```

## Database Schema

SQLite table `articles` contains:

| column          | description                                   |
|-----------------|-----------------------------------------------|
| id              | primary key                                    |
| article_order   | sequential order per source file               |
| start_page      | starting page number                           |
| abstract_en     | English abstract text                          |
| source_file     | originating PDF/CSV filename                   |
| year            | publication year                               |
| embedding_en    | JSON embedding vector                          |
| cluster         | cluster label                                  |
| cluster_distance| distance to cluster centroid                   |
| concept         | 1–3 word concept label                         |
| concept_list    | JSON list of 10 keywords + distances           |
| ai_distance     | distance to "Artificial Intelligence" concept |
| summary         | 1–5 word summary generated by LLM              |

Additional table `cluster_labels` contains:

| column          | description                                   |
|-----------------|-----------------------------------------------|
| cluster         | cluster value (matches articles.cluster)      |
| name            | 1–4 word cluster name generated by LLM        |

## Notes

- Re-ingesting a file updates its rows without deleting other sources.
- Concept, summaries, and export features require populated embeddings.
- CSV exports for wordclouds are saved as `wordcloud_<year>.csv` (or `wordcloud_unknown.csv` if year is missing).
- Interactive plots export to standalone HTML; open in a browser for year filtering and hover details.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

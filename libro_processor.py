"""Utilities to ingest article abstracts from PDF or CSV sources."""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import pdfplumber


@dataclass
class Article:
    order: int
    start_page: int
    abstract_en_lines: List[str] = field(default_factory=list)
    year: int | None = None

    @property
    def abstract_en(self) -> str:
        return _lines_to_text(self.abstract_en_lines)


def _lines_to_text(lines: Sequence[str]) -> str:
    paragraphs: List[str] = []
    current: List[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            if current:
                paragraphs.append(_merge_hyphenated(" ".join(current)))
                current = []
            continue
        if current and current[-1].endswith("-"):
            current[-1] = current[-1][:-1] + line.lstrip()
        else:
            current.append(line)
    if current:
        paragraphs.append(_merge_hyphenated(" ".join(current)))
    return "\n\n".join(paragraphs)


def _merge_hyphenated(text: str) -> str:
    return text.replace("- ", "-")


EXPECTED_COLUMNS = (
    "id",
    "article_order",
    "start_page",
    "abstract_en",
    "source_file",
    "year",
    "embedding_en",
    "cluster",
    "cluster_distance",
    "concept",
    "concept_list",
    "ai_distance",
)


END_MARKERS = {
    "resumen",
    "resumen:",
    "palabras clave",
    "palabras clave:",
    "keywords",
    "keywords:",
    "1. introduction",
    "1. introducción",
}

COPY_COLUMNS = (
    "article_order",
    "start_page",
    "abstract_en",
    "source_file",
    "year",
    "embedding_en",
    "cluster",
    "cluster_distance",
    "concept",
    "concept_list",
    "ai_distance",
    "summary",
)

CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS articles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        article_order INTEGER NOT NULL,
        start_page INTEGER NOT NULL,
        abstract_en TEXT NOT NULL,
        source_file TEXT NOT NULL,
        year INTEGER,
        embedding_en TEXT,
        cluster TEXT,
        cluster_distance REAL,
        concept TEXT,
        concept_list TEXT,
        ai_distance REAL,
        summary TEXT,
        UNIQUE(article_order, source_file)
    )
"""

RECREATE_TABLE_SQL = CREATE_TABLE_SQL.replace("IF NOT EXISTS ", "")


def parse_articles(pdf_path: Path) -> List[Article]:
    with pdfplumber.open(pdf_path) as pdf:
        page_lines = [(_clean_lines(page.extract_text()), idx + 1) for idx, page in enumerate(pdf.pages)]

    articles: List[Article] = []
    article: Article | None = None
    capturing_english = False

    def finalize_article(force: bool = False) -> None:
        nonlocal article, capturing_english
        if article and (force or article.abstract_en_lines):
            articles.append(article)
        article = None
        capturing_english = False

    for lines, page_number in page_lines:
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            lower = stripped.lower()

            if lower == "abstract" or lower.startswith("abstract:"):
                if article and article.abstract_en_lines:
                    finalize_article()
                if article is None:
                    article = Article(order=len(articles) + 1, start_page=page_number)
                capturing_english = True
                content = stripped.split(":", 1)[1].strip() if ":" in stripped else ""
                if content:
                    article.abstract_en_lines.append(content)
                continue

            if capturing_english and lower in END_MARKERS:
                finalize_article()
                continue

            if capturing_english and article:
                # Stop if a new section header pattern is detected even if not exact marker
                if any(lower.startswith(marker) for marker in END_MARKERS):
                    finalize_article()
                    continue
                article.abstract_en_lines.append(stripped)
                continue

    finalize_article(force=True)

    return articles


def parse_csv_articles(csv_path: Path) -> List[Article]:
    articles: List[Article] = []
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            abstract = (row.get("Abstract") or "").strip()
            if not abstract:
                continue
            start_page_raw = (row.get("Start Page") or "").strip()
            try:
                start_page = int(start_page_raw)
            except (TypeError, ValueError):
                start_page = len(articles) + 1
            year_raw = (row.get("Publication Year") or "").strip()
            try:
                year = int(year_raw)
            except (TypeError, ValueError):
                year = None
            article = Article(
                order=len(articles) + 1,
                start_page=start_page,
                abstract_en_lines=[abstract],
                year=year,
            )
            articles.append(article)
    return articles


def _clean_lines(text: str | None) -> List[str]:
    if not text:
        return []
    return text.splitlines()


def ensure_database(db_path: Path, articles: Iterable[Article], source_file: str, default_year: int | None) -> int:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        _ensure_table(conn)
        rows = [
            (
                article.order,
                article.start_page,
                article.abstract_en,
                source_file,
                article.year if article.year is not None else default_year,
            )
            for article in articles
        ]
        conn.executemany(
            "INSERT INTO articles (article_order, start_page, abstract_en, source_file, year) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(article_order, source_file) DO UPDATE SET "
            "start_page=excluded.start_page, "
            "abstract_en=excluded.abstract_en, "
            "source_file=excluded.source_file, "
            "year=excluded.year",
            rows,
        )
        conn.commit()
        return len(rows)


def ingest(source_path: Path, db_path: Path, year: int | None = None) -> Tuple[int, int]:
    """Parse the source file and persist results, returning (article_count, row_count)."""
    suffix = source_path.suffix.lower()
    if suffix == ".csv":
        articles = parse_csv_articles(source_path)
    else:
        articles = parse_articles(source_path)
        if year is not None:
            for article in articles:
                article.year = year
    rows = ensure_database(db_path, articles, source_file=source_path.name, default_year=year)
    return len(articles), rows


def _ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(CREATE_TABLE_SQL)
    table_sql_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='articles'"
    ).fetchone()
    if not table_sql_row:
        conn.commit()
        return
    table_sql = table_sql_row[0] or ""
    existing_columns = _get_existing_columns(conn)
    needs_rebuild = "UNIQUE(article_order, source_file)" not in table_sql
    if needs_rebuild:
        _rebuild_table(conn, existing_columns)
        existing_columns = _get_existing_columns(conn)
    if "year" not in existing_columns:
        conn.execute("ALTER TABLE articles ADD COLUMN year INTEGER")
    if "summary" not in existing_columns:
        conn.execute("ALTER TABLE articles ADD COLUMN summary TEXT")
    conn.commit()


def _get_existing_columns(conn: sqlite3.Connection) -> set[str]:
    info = conn.execute("PRAGMA table_info(articles)").fetchall()
    return {row[1] for row in info}


def _rebuild_table(conn: sqlite3.Connection, existing_columns: set[str]) -> None:
    conn.execute("ALTER TABLE articles RENAME TO articles_old")
    conn.execute(RECREATE_TABLE_SQL)
    select_columns: List[str] = []
    for column in COPY_COLUMNS:
        if column in existing_columns:
            select_columns.append(column)
        else:
            select_columns.append(f"NULL AS {column}")
    insert_columns = ", ".join(COPY_COLUMNS)
    select_clause = ", ".join(select_columns)
    conn.execute(
        f"INSERT INTO articles ({insert_columns}) SELECT {select_clause} FROM articles_old"
    )
    conn.execute("DROP TABLE articles_old")

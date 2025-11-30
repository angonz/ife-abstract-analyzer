"""Extract bilingual article metadata from the LIBRO2025-3 proceedings PDF and store in SQLite."""

from __future__ import annotations

import argparse
import sqlite3
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence

import pdfplumber

SPANISH_CHARS = set("áéíóúñÁÉÍÓÚÑ")
SPANISH_STOPWORDS = {
    "el",
    "la",
    "los",
    "las",
    "de",
    "del",
    "en",
    "para",
    "por",
    "una",
    "un",
    "que",
    "con",
    "como",
    "sobre",
    "sin",
}
ENGLISH_STOPWORDS = {
    "the",
    "and",
    "of",
    "in",
    "for",
    "to",
    "with",
    "study",
    "research",
    "learning",
    "teacher",
    "student",
    "dialogue",
    "development",
    "education",
    "analysis",
    "design",
}


@dataclass
class Article:
    title_en: str
    title_es: str
    abstract_en_lines: List[str] = field(default_factory=list)
    abstract_es_lines: List[str] = field(default_factory=list)

    @property
    def abstract_en(self) -> str:
        return _lines_to_text(self.abstract_en_lines)

    @property
    def abstract_es(self) -> str:
        return _lines_to_text(self.abstract_es_lines)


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


def parse_articles(pdf_path: Path) -> List[Article]:
    with pdfplumber.open(pdf_path) as pdf:
        pages = [(_clean_lines(page.extract_text())) for page in pdf.pages]

    flat_lines = _flatten_pages(pages)
    articles: List[Article] = []

    header_lines: deque[str] = deque(maxlen=120)
    article: Article | None = None
    current_section: str | None = None  # "en" or "es"
    english_done = False
    spanish_done = False

    def finalize_article() -> None:
        nonlocal article, current_section, english_done, spanish_done, header_lines
        if article and article.abstract_en_lines and article.abstract_es_lines:
            articles.append(article)
        article = None
        current_section = None
        english_done = False
        spanish_done = False
        header_lines.clear()

    for line in flat_lines:
        if line is None:
            if article is None:
                header_lines.clear()
            continue

        stripped = line.strip()
        if not stripped:
            continue

        lower = stripped.lower()

        if article is None:
            header_lines.append(stripped)

        if lower == "abstract":
            if article is None:
                title_en, title_es = _extract_titles(list(header_lines)[:-1])
                article = Article(title_en=title_en, title_es=title_es)
                english_done = False
                spanish_done = False
            current_section = "en"
            continue

        if lower.startswith("keywords"):
            if article:
                current_section = None
                english_done = True
                if english_done and spanish_done:
                    finalize_article()
            continue

        if lower == "resumen":
            if article is None:
                title_en, title_es = _extract_titles(list(header_lines)[:-1])
                article = Article(title_en=title_en, title_es=title_es)
                english_done = False
                spanish_done = False
            current_section = "es"
            continue

        if lower.startswith("palabras clave"):
            if article:
                current_section = None
                spanish_done = True
                if english_done and spanish_done:
                    finalize_article()
            continue

        if lower == "abstract" and article is not None:
            # Already handled earlier, but keep for safety
            current_section = "en"
            continue

        if lower == "resumen" and article is not None:
            current_section = "es"
            continue

        if current_section == "en" and article:
            article.abstract_en_lines.append(stripped)
            continue

        if current_section == "es" and article:
            article.abstract_es_lines.append(stripped)
            continue

    if article is not None and article.abstract_en_lines and article.abstract_es_lines:
        articles.append(article)

    return articles


def _clean_lines(text: str | None) -> List[str]:
    if not text:
        return []
    return text.splitlines()


def _flatten_pages(pages: Sequence[Sequence[str]]) -> List[str | None]:
    entries: List[str | None] = []
    for page_lines in pages:
        entries.extend(page_lines)
        entries.append(None)
    return entries


def _extract_titles(lines: Sequence[str]) -> tuple[str, str]:
    cleaned: List[str] = []
    for line in lines:
        if not line:
            continue
        lower = line.lower()
        if lower.startswith(("abstract", "keywords", "resumen", "palabras clave")):
            break
        if "@" in line:
            break
        cleaned.append(line)

    if not cleaned:
        raise ValueError("Unable to locate title block before Abstract")

    segments: List[tuple[str | None, str]] = []
    current_lang: str | None = None
    buffer: List[str] = []

    for line in cleaned:
        lang = _classify_lang(line)
        if lang == "unknown" and current_lang is not None:
            lang = current_lang
        if current_lang is None:
            current_lang = lang
        if lang != current_lang:
            if buffer:
                segments.append((current_lang, " ".join(buffer).strip()))
                buffer = []
            current_lang = lang
        buffer.append(line)

    if buffer:
        segments.append((current_lang, " ".join(buffer).strip()))

    title_en_parts: List[str] = [text for lang, text in segments if lang == "en" and text]
    title_es_parts: List[str] = [text for lang, text in segments if lang == "es" and text]

    if not title_en_parts and segments:
        title_en_parts = [segments[0][1]]
    if not title_es_parts and len(segments) > 1:
        title_es_parts = [segments[1][1]]

    title_en = " ".join(title_en_parts).strip()
    title_es = " ".join(title_es_parts).strip()

    if not title_en:
        raise ValueError("English title could not be determined")

    return title_en, title_es


def _looks_spanish(line: str) -> bool:
    if any(ch in SPANISH_CHARS for ch in line):
        return True
    tokens = [token.strip(" ,.;:!?()") for token in line.lower().split()]
    hits = sum(token in SPANISH_STOPWORDS for token in tokens)
    return hits >= 2


def _classify_lang(line: str) -> str:
    if _looks_spanish(line):
        return "es"
    tokens = [token.strip(" ,.;:!?()") for token in line.lower().split()]
    hits = sum(token in ENGLISH_STOPWORDS for token in tokens)
    if hits >= 2:
        return "en"
    return "unknown"


def ensure_database(db_path: Path, articles: Iterable[Article]) -> int:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title_en TEXT NOT NULL,
                title_es TEXT,
                abstract_en TEXT NOT NULL,
                abstract_es TEXT NOT NULL,
                UNIQUE(title_en)
            )
            """
        )
        conn.execute("DELETE FROM articles")
        rows = [
            (
                article.title_en,
                article.title_es,
                article.abstract_en,
                article.abstract_es,
            )
            for article in articles
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO articles (title_en, title_es, abstract_en, abstract_es) VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()
        return len(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=Path("LIBRO2025-3.pdf"), help="Path to the proceedings PDF")
    parser.add_argument("--db", type=Path, default=Path("data/articles.db"), help="SQLite database output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    articles = parse_articles(args.pdf)
    count = ensure_database(args.db, articles)
    print(f"Stored {count} articles into {args.db}")


if __name__ == "__main__":
    main()

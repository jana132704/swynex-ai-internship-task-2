"""Knowledge Base loader, validator, and TF-IDF retrieval engine.

Uses only the Python standard library so reviewers can reproduce results
offline without installing external dependencies or providing API keys.

Documented schema (from data-dictionary.csv):
- case_id          : Synthetic identifier; preserve as text
- intent           : Intent; fictional practice value
- question         : Question; fictional practice value
- reference_answer : Reference answer; fictional practice value
- expected_action  : Expected action; fictional practice value

Missing or empty values are NEVER silently replaced; they are preserved as
None/"" and flagged during schema validation.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

REQUIRED_FIELDS: tuple[str, ...] = (
    "case_id",
    "intent",
    "question",
    "reference_answer",
    "expected_action",
)

VALID_ACTIONS: frozenset[str] = frozenset(
    {"answer", "route to support", "abstain"}
)

STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
        "you",
        "your",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace while keeping alphanumeric tokens."""
    return " ".join(_TOKEN_RE.findall(text.lower()))


def tokenize_with_features(text: str) -> list[str]:
    """Extract normalized word tokens, simple stems, and word bigrams."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    filtered = [t for t in raw_tokens if t not in STOP_WORDS]
    # Keep raw tokens as fallback if all words were stop words.
    base = filtered if filtered else raw_tokens

    features: list[str] = []
    for tok in base:
        features.append(tok)
        # Lightweight deterministic suffix stripping (e.g., resetting -> reset).
        stem = _simple_stem(tok)
        if stem != tok:
            features.append(f"s:{stem}")

    # Add word bigrams for phrase precision.
    for i in range(len(raw_tokens) - 1):
        features.append(f"bg:{raw_tokens[i]}_{raw_tokens[i + 1]}")

    return features


def _simple_stem(token: str) -> str:
    """Minimal rule-based stemmer for common English inflections."""
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


@dataclass(frozen=True)
class KBRecord:
    """A single raw record matching data-dictionary.csv."""

    case_id: str
    intent: str
    question: str
    reference_answer: str
    expected_action: str


@dataclass(frozen=True)
class CanonicalEntry:
    """Deduplicated knowledge-base entry preserving all source case_ids."""

    entry_id: str
    intent: str
    question: str
    reference_answer: str
    expected_action: str
    source_case_ids: tuple[str, ...]
    search_text: str


@dataclass
class SchemaReport:
    """Validation findings for a loaded dataset without mutating values."""

    source_path: str
    total_records: int
    present_fields: list[str]
    missing_fields: list[str]
    extra_fields: list[str]
    issues: list[dict[str, str]] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.missing_fields and not self.issues


@dataclass(frozen=True)
class RetrievalHit:
    """Ranked retrieval result with transparent similarity breakdown."""

    entry: CanonicalEntry
    score: float
    cosine_score: float
    token_overlap: float


def load_records(path: str | Path) -> tuple[list[KBRecord], SchemaReport]:
    """Load KB records from CSV or JSON without silently replacing missing values."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            present_fields = list(reader.fieldnames or [])
            raw_rows = list(reader)
    elif suffix == ".json":
        with file_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array of records in {file_path}")
        raw_rows = data
        present_fields = (
            list(dict.fromkeys(k for row in raw_rows if isinstance(row, dict) for k in row))
        )
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Use .csv or .json.")

    missing_fields = [f for f in REQUIRED_FIELDS if f not in present_fields]
    extra_fields = [f for f in present_fields if f not in REQUIRED_FIELDS]
    issues: list[dict[str, str]] = []
    records: list[KBRecord] = []

    for idx, row in enumerate(raw_rows, start=1):
        if not isinstance(row, dict):
            issues.append(
                {
                    "row": str(idx),
                    "case_id": "",
                    "field": "<row>",
                    "issue": "Row is not an object/mapping",
                }
            )
            continue

        values: dict[str, str] = {}
        for field_name in REQUIRED_FIELDS:
            raw_val = row.get(field_name)
            if raw_val is None:
                issues.append(
                    {
                        "row": str(idx),
                        "case_id": str(row.get("case_id") or ""),
                        "field": field_name,
                        "issue": "Missing value (None) — not replaced",
                    }
                )
                values[field_name] = ""
            else:
                text_val = str(raw_val).strip()
                if text_val == "":
                    issues.append(
                        {
                            "row": str(idx),
                            "case_id": str(row.get("case_id") or ""),
                            "field": field_name,
                            "issue": "Empty value — not replaced",
                        }
                    )
                values[field_name] = text_val

        action_val = values["expected_action"]
        if action_val and action_val not in VALID_ACTIONS:
            issues.append(
                {
                    "row": str(idx),
                    "case_id": values["case_id"],
                    "field": "expected_action",
                    "issue": f"Unexpected action '{action_val}' (expected one of {sorted(VALID_ACTIONS)})",
                }
            )

        records.append(
            KBRecord(
                case_id=values["case_id"],
                intent=values["intent"],
                question=values["question"],
                reference_answer=values["reference_answer"],
                expected_action=values["expected_action"],
            )
        )

    report = SchemaReport(
        source_path=str(file_path),
        total_records=len(records),
        present_fields=present_fields,
        missing_fields=missing_fields,
        extra_fields=extra_fields,
        issues=issues,
    )
    return records, report


def build_canonical_entries(records: Iterable[KBRecord]) -> list[CanonicalEntry]:
    """Group identical KB content while preserving every source case_id."""
    grouped: dict[tuple[str, str, str, str], list[str]] = {}
    for rec in records:
        # Skip incomplete records so corrupted rows never pollute retrieval.
        if not (rec.case_id and rec.intent and rec.question and rec.reference_answer and rec.expected_action):
            continue
        key = (rec.intent, rec.question, rec.reference_answer, rec.expected_action)
        grouped.setdefault(key, []).append(rec.case_id)

    entries: list[CanonicalEntry] = []
    for idx, (key, case_ids) in enumerate(grouped.items(), start=1):
        intent, question, reference_answer, expected_action = key
        # Include question + intent in search text (answer stays strictly evidence).
        search_text = f"{question} {intent}"
        entries.append(
            CanonicalEntry(
                entry_id=f"KB-{idx:02d}",
                intent=intent,
                question=question,
                reference_answer=reference_answer,
                expected_action=expected_action,
                source_case_ids=tuple(case_ids),
                search_text=search_text,
            )
        )
    return entries


class KnowledgeBase:
    """In-memory TF-IDF + token-overlap knowledge base retriever."""

    def __init__(self, source_path: str | Path) -> None:
        self.source_path = Path(source_path)
        self.records, self.schema_report = load_records(self.source_path)
        self.entries = build_canonical_entries(self.records)
        self._idf: dict[str, float] = {}
        self._entry_vectors: list[dict[str, float]] = []
        self._entry_word_sets: list[set[str]] = []
        self._build_index()

    def _build_index(self) -> None:
        doc_tokens: list[list[str]] = []
        df: Counter[str] = Counter()

        for entry in self.entries:
            tokens = tokenize_with_features(entry.search_text)
            doc_tokens.append(tokens)
            for tok in set(tokens):
                df[tok] += 1
            word_tokens = {
                _simple_stem(t)
                for t in _TOKEN_RE.findall(entry.question.lower() + " " + entry.intent.lower())
                if t not in STOP_WORDS
            }
            self._entry_word_sets.append(word_tokens)

        n_docs = len(self.entries)
        self._idf = {
            tok: math.log((1 + n_docs) / (1 + freq)) + 1.0
            for tok, freq in df.items()
        }

        self._entry_vectors = [self._to_tfidf_vector(tokens) for tokens in doc_tokens]

    def _to_tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vec: dict[str, float] = {}
        for tok, count in counts.items():
            idf = self._idf.get(tok)
            if idf is not None:
                vec[tok] = (1.0 + math.log(count)) * idf
        return vec

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(val * b.get(k, 0.0) for k, val in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        """Rank canonical KB entries by hybrid TF-IDF cosine + keyword overlap."""
        normalized_query = normalize_text(query)
        if not normalized_query or not self.entries:
            return []

        q_tokens = tokenize_with_features(query)
        q_vec = self._to_tfidf_vector(q_tokens)
        q_words = {
            _simple_stem(t)
            for t in _TOKEN_RE.findall(query.lower())
            if t not in STOP_WORDS
        }

        hits: list[RetrievalHit] = []
        for entry, e_vec, e_words in zip(
            self.entries, self._entry_vectors, self._entry_word_sets
        ):
            # Exact normalized question match returns score 1.0 deterministically.
            if normalized_query == normalize_text(entry.question):
                hits.append(
                    RetrievalHit(
                        entry=entry,
                        score=1.0,
                        cosine_score=1.0,
                        token_overlap=1.0,
                    )
                )
                continue

            cos = self._cosine(q_vec, e_vec)
            if q_words and e_words:
                overlap = len(q_words & e_words) / len(q_words | e_words)
            else:
                overlap = 0.0

            # Weighted blend keeps exact/semantic matches high and off-topic low.
            score = round(0.65 * cos + 0.35 * overlap, 4)
            hits.append(
                RetrievalHit(
                    entry=entry,
                    score=score,
                    cosine_score=round(cos, 4),
                    token_overlap=round(overlap, 4),
                )
            )

        hits.sort(key=lambda h: (h.score, h.cosine_score, h.entry.entry_id), reverse=True)
        return hits[:top_k]

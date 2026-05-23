from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .schemas import NormalizedConcept, QueryAnalysisResult, QueryNormalizationResult


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parents[1]
DEFAULT_VOCAB_DIR = REPO_ROOT / "data" / "vocabulary" / "structured"

DICT_FILES: dict[str, str] = {
    "disease": "dict_Disease.jsonl",
    "gene": "dict_Gene.jsonl",
    "drug": "dict_ChemicalsDrugs.jsonl",
    "species": "dict_Species.jsonl",
    "cell_line": "dict_CellLine.jsonl",
    "cell_type": "dict_CellType.jsonl",
}

LIST_FIELDS: tuple[str, ...] = (
    "main_conditions",
    "other_conditions",
    "expanded_sentences",
    "negative_conditions",
    "histology",
    "biomarker_aliases",
    "biomarkers",
    "disease_terms",
    "clinical_flags",
)

GENE_DENYLIST = {"hrd", "hrr"}
GENE_PREFERRED_IDS = {
    "folatereceptoralpha": "EntrezGene:2348",
}
LEADING_CUE_PATTERNS = (
    r"^(prior exposure to|prior exposure|prior|post|after|seeking|considering)\s+",
    r"^(既往接受过|既往接受|既往曾行|既往|后续|考虑|寻求)\s*",
)
TRAILING_CUE_PATTERNS = (
    r"\s+(treatment|therapy|maintenance|exposure|options?|regimens?)$",
    r"\s+(mutation positive|mutation negative|mutation|wild-type|wild type|wt|positive|negative)$",
    r"(治疗|维持治疗|暴露|方案选择|方案|阳性|阴性)$",
)


def normalize_dictionary_alias(name: str) -> str:
    cleaned_name = re.sub(r"[^\w\s-]", "", name.lower())
    return re.sub(r"[\s-]", "", cleaned_name.lower())


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _expand_surface_forms(text: str) -> list[str]:
    base = normalize_space(text)
    if not base:
        return []
    candidates = [base]
    chunks = re.split(r"[，,;；/()]+", base)
    candidates.extend(normalize_space(chunk) for chunk in chunks if normalize_space(chunk))
    expanded: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        current = item
        variants = [current]
        for pattern in LEADING_CUE_PATTERNS:
            current = re.sub(pattern, "", current, flags=re.IGNORECASE).strip()
        if current:
            variants.append(current)
        stripped = current
        for pattern in TRAILING_CUE_PATTERNS:
            stripped = re.sub(pattern, "", stripped, flags=re.IGNORECASE).strip()
        if stripped:
            variants.append(stripped)
        for variant in variants:
            clean = normalize_space(variant)
            if clean and clean not in seen:
                seen.add(clean)
                expanded.append(clean)
    return expanded


@dataclass(frozen=True)
class VocabularyCandidate:
    source_dict: str
    category: str
    canonical_id: str
    matched_alias: str


def _flatten_query_mentions(query_info: QueryAnalysisResult) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for field_name in LIST_FIELDS:
        for item in getattr(query_info, field_name, []):
            text = normalize_space(item)
            if text and text not in seen:
                seen.add(text)
                ordered.append(text)
    for field_name in ("treatment_stage", "notes", "normalized_query"):
        text = normalize_space(getattr(query_info, field_name, ""))
        if text and text not in seen:
            seen.add(text)
            ordered.append(text)
    return ordered


def _category_mentions(query_info: QueryAnalysisResult) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {
        "disease": [],
        "gene": [],
        "drug": [],
        "species": [],
        "cell_line": [],
        "cell_type": [],
    }
    disease_inputs = (
        list(query_info.main_conditions)
        + list(query_info.disease_terms)
        + list(query_info.histology)
    )
    gene_inputs = list(query_info.biomarkers) + list(query_info.biomarker_aliases)
    drug_inputs = (
        list(query_info.other_conditions)
        + list(query_info.expanded_sentences)
        + [query_info.normalized_query]
    )
    species_inputs = [item for item in query_info.other_conditions if any(token in item.lower() for token in ("human", "mouse", "murine", "species", "homo sapiens"))]
    cell_line_inputs = [item for item in query_info.other_conditions if "cell line" in item.lower()]
    cell_type_inputs = [item for item in query_info.other_conditions if "cell" in item.lower()]

    for category, values in (
        ("disease", disease_inputs),
        ("gene", gene_inputs),
        ("drug", drug_inputs),
        ("species", species_inputs),
        ("cell_line", cell_line_inputs),
        ("cell_type", cell_type_inputs),
    ):
        seen: set[str] = set()
        for value in values:
            for text in _expand_surface_forms(value):
                if text and text not in seen:
                    seen.add(text)
                    buckets[category].append(text)
    return buckets


class VocabularyNormalizer:
    def __init__(self, vocab_dir: Path | None = None):
        self.vocab_dir = vocab_dir or DEFAULT_VOCAB_DIR

    @lru_cache(maxsize=None)
    def _alias_index(self, category: str) -> dict[str, list[VocabularyCandidate]]:
        file_name = DICT_FILES[category]
        path = self.vocab_dir / file_name
        if not path.exists():
            raise FileNotFoundError(f"Structured vocabulary file not found: {path}")
        index: dict[str, list[VocabularyCandidate]] = {}
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                row = json.loads(raw_line)
                for alias, normalized in zip(row.get("aliases", []), row.get("normalized_aliases", [])):
                    key = normalize_space(normalized)
                    if not key:
                        continue
                    index.setdefault(key, []).append(
                        VocabularyCandidate(
                            source_dict=row["source_dict"],
                            category=row["category"],
                            canonical_id=row["canonical_id"],
                            matched_alias=alias,
                        )
                    )
        return index

    def normalize_mentions(
        self,
        mentions: list[str],
        categories: tuple[str, ...] = ("disease", "gene", "drug", "species", "cell_line", "cell_type"),
    ) -> list[NormalizedConcept]:
        hits: list[NormalizedConcept] = []
        seen: set[tuple[str, str, str]] = set()
        for mention in mentions:
            clean_mention = normalize_space(mention)
            normalized_mention = normalize_dictionary_alias(clean_mention)
            if not normalized_mention:
                continue
            for category in categories:
                for candidate in self._alias_index(category).get(normalized_mention, []):
                    if category == "gene" and normalized_mention in GENE_DENYLIST:
                        continue
                    if category == "gene":
                        preferred_id = GENE_PREFERRED_IDS.get(normalized_mention)
                        if preferred_id and candidate.canonical_id != preferred_id:
                            continue
                    key = (category, clean_mention, candidate.canonical_id)
                    if key in seen:
                        continue
                    seen.add(key)
                    hits.append(
                        NormalizedConcept(
                            category=category,
                            mention=clean_mention,
                            normalized_mention=normalized_mention,
                            canonical_id=candidate.canonical_id,
                            matched_alias=candidate.matched_alias,
                            source_dict=candidate.source_dict,
                            score=1.0,
                        )
                    )
        return hits

    def normalize_query_analysis(
        self,
        query: str,
        query_info: QueryAnalysisResult,
        categories: tuple[str, ...] = ("disease", "gene", "drug", "species", "cell_line", "cell_type"),
    ) -> QueryNormalizationResult:
        grouped_mentions = _category_mentions(query_info)
        concepts: list[NormalizedConcept] = []
        for category in categories:
            mentions = grouped_mentions.get(category, [])
            if not mentions:
                continue
            concepts.extend(self.normalize_mentions(mentions=mentions, categories=(category,)))
        counts = Counter(item.category for item in concepts)
        return QueryNormalizationResult(
            query=query,
            source=query_info.source,
            concepts=concepts,
            per_category_counts=dict(counts),
        )

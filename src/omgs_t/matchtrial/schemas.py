from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class NormalizedConcept:
    category: str
    mention: str
    normalized_mention: str
    canonical_id: str
    matched_alias: str
    source_dict: str
    score: float = 1.0


@dataclass
class QueryNormalizationResult:
    query: str = ""
    source: str = ""
    concepts: list[NormalizedConcept] = field(default_factory=list)
    per_category_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["concepts"] = [asdict(item) for item in self.concepts]
        return payload


@dataclass
class BioSynCandidate:
    category: str
    mention: str
    canonical_id: str
    alias: str
    rank: int


@dataclass
class BioSynLinkingResult:
    query: str = ""
    source: str = ""
    candidates: list[BioSynCandidate] = field(default_factory=list)
    per_category_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["candidates"] = [asdict(item) for item in self.candidates]
        return payload


@dataclass
class QueryAnalysisResult:
    source: str = "rules"
    normalized_query: str = ""
    main_conditions: list[str] = field(default_factory=list)
    other_conditions: list[str] = field(default_factory=list)
    expanded_sentences: list[str] = field(default_factory=list)
    negative_conditions: list[str] = field(default_factory=list)
    histology: list[str] = field(default_factory=list)
    biomarker_aliases: list[str] = field(default_factory=list)
    treatment_stage: str = ""
    notes: str = ""
    linking_disease_mentions: list[str] = field(default_factory=list)
    linking_biomarker_mentions: list[str] = field(default_factory=list)
    linking_drug_mentions: list[str] = field(default_factory=list)
    biomarkers: list[str] = field(default_factory=list)
    disease_terms: list[str] = field(default_factory=list)
    clinical_flags: list[str] = field(default_factory=list)
    line_numbers: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    cjk_terms: list[str] = field(default_factory=list)
    special_terms: list[str] = field(default_factory=list)
    status: str = "ok"
    cache_status: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "QueryAnalysisResult":
        known = {field_name: payload.get(field_name) for field_name in cls.__dataclass_fields__}
        for key, value in list(known.items()):
            if value is None:
                if key in {"treatment_stage", "notes", "source", "normalized_query", "status", "cache_status"}:
                    known[key] = ""
                else:
                    known[key] = []
        return cls(**known)


@dataclass
class FirstStageQueryBundle:
    raw_query: str = ""
    condition: str = ""
    synonyms: list[str] = field(default_factory=list)
    other_conditions: list[str] = field(default_factory=list)
    negative_conditions: list[str] = field(default_factory=list)
    expanded_sentences: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CriteriaHit:
    source: str
    trial_id: str
    criteria_id: str
    eligibility_type: str
    criterion: str
    sentence: str
    lexical_score: float
    vector_score: float
    score: float
    rank: int


@dataclass
class TrialHit:
    source: str
    trial_id: str
    source_trial_id: str
    brief_title: str
    first_stage_lexical_score: float
    first_stage_vector_score: float
    first_stage_score: float
    criteria_score: float = 0.0
    inclusion_score: float = 0.0
    exclusion_score: float = 0.0
    negative_score: float = 0.0
    final_score: float = 0.0
    matched_inclusion_criteria: list[CriteriaHit] = field(default_factory=list)
    matched_exclusion_criteria: list[CriteriaHit] = field(default_factory=list)
    final_judge_decision: str = ""
    final_judge_reason: str = ""
    final_judge_matches: list[str] = field(default_factory=list)
    final_judge_conflicts: list[str] = field(default_factory=list)


@dataclass
class SourceRetrievalResult:
    source: str
    top_k_first_stage: int
    trial_hits: list[TrialHit] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["trial_hits"] = []
        for item in self.trial_hits:
            row = asdict(item)
            row["matched_inclusion_criteria"] = [asdict(x) for x in item.matched_inclusion_criteria]
            row["matched_exclusion_criteria"] = [asdict(x) for x in item.matched_exclusion_criteria]
            payload["trial_hits"].append(row)
        return payload


@dataclass
class MatchTrialRetrievalResult:
    query: str
    query_analysis: QueryAnalysisResult
    biosyn: BioSynLinkingResult
    first_stage_query_bundle: FirstStageQueryBundle
    sources: dict[str, SourceRetrievalResult] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "query_analysis": self.query_analysis.to_dict(),
            "biosyn": self.biosyn.to_dict(),
            "first_stage_query_bundle": self.first_stage_query_bundle.to_dict(),
            "sources": {key: value.to_dict() for key, value in self.sources.items()},
        }

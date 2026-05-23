#!/usr/bin/env python3
"""
Build a reproducible local_fuscc lexical lexicon.

Inputs:
- data/fuscc_local/trials_fuscc_local_standard.json

Outputs:
- data/lexicon/local_fuscc_lexicon.json
- data/lexicon/manifest_local_fuscc_lexicon.json

Pipeline:
1. Extract deterministic seed concepts from the curated local trial database.
2. Call an LLM backend to propose additional aliases.
3. Apply strict post-filters so the final lexicon stays controlled and reproducible.
4. Write a static lexicon JSON so local retrieval can be reproduced.

Default device policy:
- `auto` -> GPU if available, else CPU
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from openai import AzureOpenAI
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_JSON = REPO_ROOT / "data/fuscc_local/trials_fuscc_local_standard.json"
OUTPUT_JSON = REPO_ROOT / "data/lexicon/local_fuscc_lexicon.json"
OUTPUT_MANIFEST = REPO_ROOT / "data/lexicon/manifest_local_fuscc_lexicon.json"
DEFAULT_BACKEND = "azure_gpt51"
DEFAULT_MODEL = "gpt-5.1"

BIOMARKER_TAG_MAP: dict[str, dict[str, Any]] = {
    "her2": {
        "canonical": "HER2阳性",
        "aliases": ["HER2", "HER-2", "ERBB2", "HER2阳性", "HER2表达阳性"],
    },
    "fr_alpha": {
        "canonical": "FRα阳性",
        "aliases": ["FRα", "FRA", "FOLR1", "叶酸受体α", "叶酸受体"],
    },
    "brca": {
        "canonical": "BRCA突变",
        "aliases": ["BRCA", "BRCA1", "BRCA2", "BRCAm", "BRCA突变"],
    },
    "hrr_hrd": {
        "canonical": "HRR/HRD异常",
        "aliases": ["HRR", "HRD", "HRR缺陷", "HRD阳性", "同源重组修复缺陷"],
    },
    "cdh6": {"canonical": "CDH6", "aliases": ["CDH6"]},
    "wee1": {"canonical": "WEE1", "aliases": ["WEE1"]},
    "napi2b": {"canonical": "NaPi2b", "aliases": ["NaPi2b", "SLC34A2"]},
    "pol_theta": {"canonical": "POLθ", "aliases": ["POLθ", "POLQ", "pol theta"]},
    "egfr": {"canonical": "EGFR", "aliases": ["EGFR"]},
    "her3": {"canonical": "HER3", "aliases": ["HER3", "ERBB3"]},
    "cldn6": {"canonical": "CLDN6", "aliases": ["CLDN6", "Claudin 6"]},
    "pik3ca": {"canonical": "PIK3CA突变", "aliases": ["PIK3CA", "PIK3CA突变"]},
    "ptk7": {"canonical": "PTK7", "aliases": ["PTK7"]},
    "trop2": {"canonical": "TROP2", "aliases": ["TROP2", "TACSTD2"]},
    "parg": {"canonical": "PARG", "aliases": ["PARG"]},
    "tp53_y220c": {
        "canonical": "TP53 Y220C突变",
        "aliases": ["TP53 Y220C", "p53 Y220C", "TP53Y220C"],
    },
}

DISEASE_TAG_MAP: dict[str, dict[str, Any]] = {
    "ovarian cancer": {"category": "disease", "canonical": "卵巢癌", "aliases": ["卵巢癌", "ovarian cancer"]},
    "epithelial ovarian cancer": {
        "category": "disease",
        "canonical": "上皮性卵巢癌",
        "aliases": ["上皮性卵巢癌", "epithelial ovarian cancer"],
    },
    "primary peritoneal cancer": {
        "category": "disease",
        "canonical": "原发性腹膜癌",
        "aliases": ["原发性腹膜癌", "primary peritoneal cancer"],
    },
    "fallopian tube cancer": {
        "category": "disease",
        "canonical": "输卵管癌",
        "aliases": ["输卵管癌", "fallopian tube cancer"],
    },
    "advanced solid tumor": {
        "category": "disease",
        "canonical": "晚期实体瘤",
        "aliases": ["晚期实体瘤", "advanced solid tumor", "实体瘤"],
    },
    "gynecologic malignancy": {
        "category": "disease",
        "canonical": "妇科恶性肿瘤",
        "aliases": ["妇科恶性肿瘤", "gynecologic malignancy"],
    },
    "high-grade serous carcinoma": {
        "category": "histology",
        "canonical": "高级别浆液性癌",
        "aliases": ["高级别浆液性癌", "高级别浆液性", "HGSOC", "high-grade serous carcinoma"],
    },
    "endometrioid carcinoma": {
        "category": "histology",
        "canonical": "子宫内膜样癌",
        "aliases": ["子宫内膜样癌", "endometrioid carcinoma"],
    },
    "clear cell carcinoma": {
        "category": "histology",
        "canonical": "透明细胞癌",
        "aliases": ["透明细胞癌", "clear cell carcinoma"],
    },
    "recurrent ovarian cancer": {
        "category": "clinical_setting",
        "canonical": "复发性卵巢癌",
        "aliases": ["复发性卵巢癌", "recurrent ovarian cancer", "复发卵巢癌"],
    },
    "platinum-resistant disease": {
        "category": "clinical_setting",
        "canonical": "铂耐药/铂难治",
        "aliases": ["铂耐药", "铂难治", "platinum-resistant disease", "PROC"],
    },
    "platinum-sensitive disease": {
        "category": "clinical_setting",
        "canonical": "铂敏感复发",
        "aliases": ["铂敏感", "铂敏感复发", "platinum-sensitive disease", "PSROC"],
    },
}

LINE_PATTERNS: list[tuple[str, str, list[str]]] = [
    ("maintenance_therapy", "clinical_setting", ["维持治疗", "维持", "maintenance"]),
    ("first_line", "clinical_setting", ["1L", "一线", "初治"]),
    ("second_line", "clinical_setting", ["2L", "二线"]),
    ("third_line_plus", "clinical_setting", ["3L+", "三线及以上", "≥3线", "多线治疗"]),
]

PRIOR_THERAPY_RULES: list[tuple[str, str, list[str]]] = [
    ("prior_parpi", "既往PARP抑制剂治疗", ["PARPi", "PARP抑制剂", "奥拉帕利", "尼拉帕利", "氟唑帕利", "既往PARP"]),
    ("prior_bevacizumab", "既往贝伐珠单抗治疗", ["贝伐珠单抗", "bevacizumab"]),
    ("prior_immunotherapy", "既往免疫检查点抑制剂治疗", ["免疫检查点抑制剂", "PD-1", "PD-L1", "CTLA-4", "免疫治疗"]),
    ("platinum_exposed", "既往含铂治疗", ["含铂治疗", "铂类治疗", "platinum-based", "含铂化疗"]),
]

CANONICAL_BY_CONCEPT: dict[str, str] = {
    **{key: value["canonical"] for key, value in BIOMARKER_TAG_MAP.items()},
    **{key: value["canonical"] for key, value in DISEASE_TAG_MAP.items()},
    **{key: canonical for key, canonical, _ in PRIOR_THERAPY_RULES},
    "maintenance_therapy": "维持治疗",
    "first_line": "一线治疗",
    "second_line": "二线及以上治疗",
    "third_line_plus": "三线及以上治疗",
}

def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def load_studies(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "studies" in payload:
        return payload["studies"]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unsupported study payload at {path}")


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_alias(alias: str) -> str:
    text = alias.strip()
    text = text.replace("α", "alpha")
    text = text.replace("β", "beta")
    text = re.sub(r"[\s_\-]+", "", text.lower())
    return text


def unique_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        cleaned = normalize_space(item)
        if not cleaned:
            continue
        key = normalize_alias(cleaned)
        if key in seen:
            continue
        seen.add(key)
        output.append(cleaned)
    return output


OTHER_BIOMARKER_ALIASES: dict[str, set[str]] = {}
for biomarker_key, spec in BIOMARKER_TAG_MAP.items():
    other: set[str] = set()
    for other_key, other_spec in BIOMARKER_TAG_MAP.items():
        if other_key == biomarker_key:
            continue
        other.update(normalize_space(alias) for alias in other_spec["aliases"])
    OTHER_BIOMARKER_ALIASES[biomarker_key] = {normalize_alias(alias) for alias in other}


def study_text_blob(study: dict[str, Any]) -> str:
    parts: list[str] = []
    for field in ("brief_title", "brief_summary", "detailed_description", "eligibility_criteria"):
        value = study.get(field)
        if value:
            parts.append(str(value))
    for criterion in study.get("criteria", []):
        text = criterion.get("criterion")
        if text:
            parts.append(str(text))
    return "\n".join(parts)


def evidence_from_study(study: dict[str, Any], aliases: list[str], limit: int = 2) -> list[str]:
    blob = study_text_blob(study)
    lines = [normalize_space(line) for line in re.split(r"[\n\r]+", blob) if normalize_space(line)]
    hits: list[str] = []
    for line in lines:
        if any(alias.lower() in line.lower() for alias in aliases):
            hits.append(line)
            if len(hits) >= limit:
                break
    if not hits and lines:
        hits.append(lines[0])
    return hits


@dataclass
class SeedConcept:
    concept_id: str
    category: str
    canonical: str
    aliases: list[str]
    evidence: list[str]
    source_terms: list[str]
    study_count: int


def collect_seed_concepts(studies: list[dict[str, Any]]) -> list[SeedConcept]:
    grouped_terms: dict[str, Counter[str]] = defaultdict(Counter)
    grouped_studies: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for study in studies:
        local_meta = (study.get("extras", {}) or {}).get("local_metadata", {}) or {}
        biomarker_tags = local_meta.get("biomarker_tags") or []
        disease_tags = local_meta.get("disease_tags") or []
        line_text = normalize_space(str(local_meta.get("line_of_therapy") or ""))
        text_blob = study_text_blob(study)

        for tag in biomarker_tags:
            grouped_terms[f"biomarker::{tag}"][tag] += 1
            grouped_studies[f"biomarker::{tag}"].append(study)

        for tag in disease_tags:
            meta = DISEASE_TAG_MAP.get(tag)
            category = meta["category"] if meta else "disease"
            grouped_terms[f"{category}::{tag}"][tag] += 1
            grouped_studies[f"{category}::{tag}"].append(study)

        if line_text:
            lowered = line_text.lower()
            for concept_id, category, aliases in LINE_PATTERNS:
                if any(alias.lower() in lowered for alias in aliases):
                    grouped_terms[f"{category}::{concept_id}"][line_text] += 1
                    grouped_studies[f"{category}::{concept_id}"].append(study)

        lowered_blob = text_blob.lower()
        for concept_id, canonical, aliases in PRIOR_THERAPY_RULES:
            if any(alias.lower() in lowered_blob for alias in aliases):
                grouped_terms[f"prior_therapy::{concept_id}"][canonical] += 1
                grouped_studies[f"prior_therapy::{concept_id}"].append(study)

    seeds: list[SeedConcept] = []
    for namespaced_id, term_counter in grouped_terms.items():
        category, key = namespaced_id.split("::", 1)
        if category == "biomarker":
            spec = BIOMARKER_TAG_MAP.get(key)
            canonical = spec["canonical"] if spec else key
            aliases = list(spec["aliases"]) if spec else [key]
        elif category in {"disease", "histology", "clinical_setting"}:
            spec = DISEASE_TAG_MAP.get(key)
            canonical = spec["canonical"] if spec else key
            aliases = list(spec["aliases"]) if spec else [key]
        elif category == "prior_therapy":
            matched = next((item for item in PRIOR_THERAPY_RULES if item[0] == key), None)
            canonical = matched[1] if matched else key
            aliases = list(matched[2]) if matched else [key]
        else:
            canonical = key
            aliases = [key]

        source_terms = [term for term, _ in term_counter.most_common(8)]
        study_bucket = grouped_studies[namespaced_id]
        evidence: list[str] = []
        for study in study_bucket[:5]:
            evidence.extend(evidence_from_study(study, aliases))
            if len(evidence) >= 5:
                break

        seeds.append(
            SeedConcept(
                concept_id=key,
                category=category,
                canonical=canonical,
                aliases=unique_keep_order(aliases + source_terms),
                evidence=unique_keep_order(evidence)[:5],
                source_terms=source_terms,
                study_count=len(study_bucket),
            )
        )

    category_order = {"biomarker": 0, "disease": 1, "histology": 2, "clinical_setting": 3, "prior_therapy": 4}
    seeds.sort(key=lambda x: (category_order.get(x.category, 99), -x.study_count, x.concept_id))
    return seeds


class InstructCanonicalizer:
    def __init__(self, model_name: str, device: str = "auto"):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
        )
        if self.device == "cuda":
            self.model = self.model.to("cuda")
        if hasattr(self.model, "generation_config"):
            for key in ("temperature", "top_p", "top_k"):
                if hasattr(self.model.generation_config, key):
                    setattr(self.model.generation_config, key, None)
        self.model.eval()

    def complete_json(self, prompt: str, max_new_tokens: int = 256) -> dict[str, Any]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are building a biomedical lexical lexicon. "
                    "Return only one JSON object with keys "
                    "`canonical`, `aliases`, and `notes`. "
                    "Use only aliases supported by the evidence snippets or direct script variants."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt")
        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()
        return extract_json_object(generated)


class AzureCanonicalizer:
    def __init__(self, model_name: str):
        endpoint = normalize_endpoint(os.getenv("AZURE_OPENAI_ENDPOINT", ""))
        api_key = os.getenv("AZURE_OPENAI_API_KEY", "")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
        if not endpoint or not api_key:
            raise RuntimeError("Missing AZURE_OPENAI_ENDPOINT or AZURE_OPENAI_API_KEY.")
        self.model_name = model_name
        self.deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "").strip() or model_name
        self.client = AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
        )

    def complete_json(self, prompt: str, max_new_tokens: int = 256) -> dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are building a biomedical lexical lexicon. "
                        "Return only one JSON object with keys "
                        "`canonical`, `aliases`, and `notes`. "
                        "Use only aliases supported by the evidence snippets or direct script variants."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_completion_tokens=max_new_tokens,
        )
        text = response.choices[0].message.content or ""
        return extract_json_object(text)


def normalize_endpoint(raw_endpoint: str) -> str:
    endpoint = raw_endpoint.strip().rstrip("/")
    if endpoint.endswith("/openai/v1"):
        endpoint = endpoint[: -len("/openai/v1")]
    return endpoint.rstrip("/")


def extract_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return {}


def concept_prompt(seed: SeedConcept) -> str:
    payload = {
        "category": seed.category,
        "seed_canonical": seed.canonical,
        "seed_aliases": seed.aliases,
        "source_terms": seed.source_terms,
        "evidence_snippets": seed.evidence,
    }
    return (
        "Normalize the following local clinical-trial lexical concept.\n"
        "Keep the canonical name concise and clinician-facing Chinese if possible.\n"
        "Do not invent unrelated aliases.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def is_trial_specific_alias(alias: str) -> bool:
    text = normalize_space(alias)
    lowered = text.lower()
    if not text:
        return True
    if len(text) > 24:
        return True
    if any(token in text for token in ("：", "；", "|", "mg", "mg/m2", "Q3W", "D1", "D1-5", "注射液", "片", "队列", "研究者选择")):
        return True
    if any(token in lowered for token in ("adc", "phase", "study", "trial", "arm", "cohort")):
        return True
    return False


def filter_aliases(seed: SeedConcept, proposed_aliases: list[str]) -> list[str]:
    base_aliases = list(seed.aliases)
    allowed: list[str] = []
    for alias in base_aliases + proposed_aliases:
        alias = normalize_space(alias)
        if not alias:
            continue
        if seed.category == "biomarker":
            whitelist = {normalize_alias(x) for x in BIOMARKER_TAG_MAP.get(seed.concept_id, {}).get("aliases", [])}
            if normalize_alias(alias) in OTHER_BIOMARKER_ALIASES.get(seed.concept_id, set()):
                continue
            if normalize_alias(alias) in whitelist:
                allowed.append(alias)
            continue

        if seed.category == "clinical_setting":
            if is_trial_specific_alias(alias):
                continue
            if any(token in alias for token in ("卵巢癌、", "输卵管癌", "腹膜癌")) and seed.concept_id in {"first_line", "second_line", "maintenance_therapy"}:
                continue
            allowed.append(alias)
            continue

        if seed.category == "prior_therapy":
            if is_trial_specific_alias(alias):
                continue
            allowed.append(alias)
            continue

        if seed.category in {"disease", "histology"}:
            if is_trial_specific_alias(alias):
                continue
            allowed.append(alias)
            continue

        allowed.append(alias)
    return unique_keep_order(allowed)


def build_canonicalizer(backend: str, model_name: str, device: str):
    if backend == "local_qwen":
        return InstructCanonicalizer(model_name=model_name, device=device)
    if backend == "azure_gpt51":
        return AzureCanonicalizer(model_name=model_name)
    raise ValueError(f"Unsupported backend: {backend}")


def enhance_concepts(
    seeds: list[SeedConcept],
    backend: str,
    model_name: str,
    device: str,
    max_concepts_per_category: int | None,
) -> list[dict[str, Any]]:
    canonicalizer = build_canonicalizer(backend=backend, model_name=model_name, device=device)
    by_category_seen: Counter[str] = Counter()
    selected: list[SeedConcept] = []
    for seed in seeds:
        if max_concepts_per_category is not None and by_category_seen[seed.category] >= max_concepts_per_category:
            continue
        by_category_seen[seed.category] += 1
        selected.append(seed)

    enhanced: list[dict[str, Any]] = []
    for seed in tqdm(selected, desc="Lexicon concepts", unit="concept"):
        llm_output = canonicalizer.complete_json(concept_prompt(seed))
        aliases = filter_aliases(seed, list(llm_output.get("aliases") or []))
        enhanced.append(
            {
                "concept_id": seed.concept_id,
                "category": seed.category,
                "canonical": CANONICAL_BY_CONCEPT.get(seed.concept_id, seed.canonical),
                "aliases": aliases,
                "source_terms": seed.source_terms,
                "study_count": seed.study_count,
                "evidence_snippets": seed.evidence,
                "llm_notes": llm_output.get("notes") or "",
            }
        )
    return enhanced


def build_output_payload(
    concepts: list[dict[str, Any]],
    input_json: Path,
    backend: str,
    model_name: str,
    device: str,
) -> dict[str, Any]:
    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for concept in concepts:
        categories[concept["category"]].append(concept)
    ordered_categories = {
        key: sorted(values, key=lambda item: (-item["study_count"], item["canonical"]))
        for key, values in sorted(categories.items())
    }
    return {
        "metadata": {
            "built_at": utc_now(),
            "input_json": repo_rel(input_json),
            "builder_backend": backend,
            "builder_model": repo_rel(Path(model_name))
            if str(model_name).startswith(str(REPO_ROOT))
            else model_name,
            "device": device,
            "category_count": len(ordered_categories),
            "concept_count": sum(len(v) for v in ordered_categories.values()),
        },
        "categories": ordered_categories,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local_fuscc lexical lexicon")
    parser.add_argument("--input-json", default=str(INPUT_JSON))
    parser.add_argument("--output-json", default=str(OUTPUT_JSON))
    parser.add_argument("--backend", choices=["azure_gpt51", "local_qwen"], default=DEFAULT_BACKEND)
    parser.add_argument("--model-name", default=str(DEFAULT_MODEL))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-concepts-per-category", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    input_json = Path(args.input_json)
    output_json = Path(args.output_json)
    output_manifest = output_json.parent / f"manifest_{output_json.stem}.json"

    if output_json.exists() and output_manifest.exists() and not args.force:
        print(
            json.dumps(
                {
                    "output_json": repo_rel(output_json),
                    "manifest_path": repo_rel(output_manifest),
                    "skipped": True,
                    "reason": "outputs_exist",
                },
                ensure_ascii=False,
            )
        )
        return

    studies = load_studies(input_json)
    seeds = collect_seed_concepts(studies)
    concepts = enhance_concepts(
        seeds=seeds,
        backend=args.backend,
        model_name=args.model_name,
        device=args.device,
        max_concepts_per_category=args.max_concepts_per_category,
    )
    payload = build_output_payload(
        concepts=concepts,
        input_json=input_json,
        backend=args.backend,
        model_name=args.model_name,
        device=args.device,
    )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "built_at": utc_now(),
        "input_json": repo_rel(input_json),
        "output_json": repo_rel(output_json),
        "builder_backend": args.backend,
        "builder_model": repo_rel(Path(args.model_name))
        if str(args.model_name).startswith(str(REPO_ROOT))
        else args.model_name,
        "device": args.device,
        "seed_concepts": len(seeds),
        "final_concepts": payload["metadata"]["concept_count"],
        "categories": {key: len(values) for key, values in payload["categories"].items()},
    }
    output_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
                {
                    "output_json": repo_rel(output_json),
                    "manifest_path": repo_rel(output_manifest),
                    "builder_backend": args.backend,
                    "seed_concepts": len(seeds),
                    "final_concepts": payload["metadata"]["concept_count"],
                    "categories": manifest["categories"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

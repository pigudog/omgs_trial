#!/usr/bin/env python3
"""
Build the full public-source vocabulary pipeline.

This pipeline is the single orchestrator behind `scripts/06_build_vocabulary.sh`.
It performs three layers:

1. download official resources into `data/vocabulary/download_cache`
2. build our own `data/vocabulary/original/dict_*.txt`
3. build `data/vocabulary/structured/*`

Current official-source coverage:
    - Disease: MeSH + CTD Diseases
    - Gene: NCBI Gene / Entrez Gene
    - ChemicalsDrugs: ChEBI + CTD Chemicals
    - Species: NCBI Taxonomy
    - CellLine: Cellosaurus
    - CellType: Cell Ontology
    - Procedures: UMLS
    - SignSymptom: UMLS

Known planned gaps:
    - Disease + direct OMIM merge
    - ChemicalsDrugs + MeSH merge
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_original_cellline_dictionary import build_dictionary as build_cellline_dictionary
from build_original_cellline_dictionary import download_file as download_cellline_file
from build_original_chemical_dictionary import build_dictionary as build_chemical_dictionary
from build_original_chemical_dictionary import download_file as download_chemical_file
from build_original_celltype_dictionary import build_dictionary as build_celltype_dictionary
from build_original_celltype_dictionary import download_file as download_celltype_file
from build_original_disease_dictionary import build_dictionary as build_disease_dictionary
from build_original_disease_dictionary import download_file as download_disease_file
from build_original_gene_dictionary import build_dictionary as build_gene_dictionary
from build_original_gene_dictionary import download_file as download_gene_file
from build_original_procedure_dictionary import build_dictionary as build_procedure_dictionary
from build_original_procedure_dictionary import DEFAULT_SEMANTIC_TYPES as DEFAULT_PROCEDURE_SEMANTIC_TYPES
from build_original_signsymptom_dictionary import build_dictionary as build_signsymptom_dictionary
from build_original_signsymptom_dictionary import DEFAULT_SEMANTIC_TYPES as DEFAULT_SIGNSYMPTOM_SEMANTIC_TYPES
from build_original_species_dictionary import build_dictionary as build_species_dictionary
from build_original_species_dictionary import download_file as download_species_file
from build_biosyn_exports import build_biosyn_exports
from build_vocabulary import build_vocabulary


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = REPO_ROOT / "data/vocabulary/download_cache"
DEFAULT_ORIGINAL_DIR = REPO_ROOT / "data/vocabulary/original"
DEFAULT_STRUCTURED_DIR = REPO_ROOT / "data/vocabulary/structured"
DEFAULT_BIOSYN_DIR = REPO_ROOT / "data/vocabulary/biosyn_ready"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data/vocabulary/manifest_vocabulary_pipeline.json"
DEFAULT_UMLS_ROOT = REPO_ROOT / "data/raw/2025AB-full"
DEFAULT_UMLS_VERSION = "2025AB"

DEFAULT_GENE_URL = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
DEFAULT_DISEASE_URL = "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/mesh_browser/desc2026.xml"
DEFAULT_DISEASE_CTD_URL = "https://ctdbase.org/reports/CTD_diseases.tsv.gz"
DEFAULT_CHEMICAL_URL = "https://ftp.ebi.ac.uk/pub/databases/chebi/ontology/chebi.obo"
DEFAULT_CHEMICAL_CTD_URL = "https://ctdbase.org/reports/CTD_chemicals.tsv.gz"
DEFAULT_SPECIES_URL = "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz"
DEFAULT_CELLLINE_URL = "https://ftp.expasy.org/databases/cellosaurus/cellosaurus.txt"
DEFAULT_CELLTYPE_URL = "https://github.com/obophenotype/cell-ontology/releases/latest/download/cl.obo"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".part")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def lists_equal(left: list[str] | str | None, right: list[str] | str | None) -> bool:
    if isinstance(left, list) and isinstance(right, list):
        return left == right
    return left == right


def build_expected_original_signatures(
    *,
    gene_url: str,
    gene_tax_ids: list[str] | None,
    disease_url: str,
    disease_ctd_url: str,
    disease_tree_prefixes: tuple[str, ...],
    chemical_url: str,
    chemical_ctd_url: str,
    species_url: str,
    cellline_url: str,
    celltype_url: str,
    umls_root: Path | None,
    umls_version: str | None,
    procedure_semantic_types: tuple[str, ...] | None,
    signsymptom_semantic_types: tuple[str, ...] | None,
    enable_procedure: bool,
    enable_sign_symptom: bool,
) -> dict[str, dict[str, Any]]:
    expected = {
        "gene": {
            "source_url": gene_url,
            "tax_id_filter": gene_tax_ids if gene_tax_ids else "all",
        },
        "disease": {
            "source_url": disease_url,
            "ctd_url": disease_ctd_url,
            "tree_prefixes": list(disease_tree_prefixes),
            "ctd_merge_enabled": True,
        },
        "chemical": {
            "source_url": chemical_url,
            "ctd_url": chemical_ctd_url,
            "ctd_merge_enabled": True,
        },
        "species": {
            "source_url": species_url,
        },
        "cell_line": {
            "source_url": cellline_url,
        },
        "cell_type": {
            "source_url": celltype_url,
        },
    }
    if enable_procedure:
        expected["procedure"] = {
            "source_root": repo_rel(umls_root) if umls_root is not None else "",
            "umls_version": umls_version or "",
            "semantic_types": list(procedure_semantic_types or ()),
        }
    if enable_sign_symptom:
        expected["sign_symptom"] = {
            "source_root": repo_rel(umls_root) if umls_root is not None else "",
            "umls_version": umls_version or "",
            "semantic_types": list(signsymptom_semantic_types or ()),
        }
    return expected


def original_manifest_matches(actual: dict[str, Any] | None, expected: dict[str, Any]) -> bool:
    if actual is None:
        return False
    for key, expected_value in expected.items():
        actual_value = actual.get(key)
        if not lists_equal(actual_value, expected_value):
            return False
    return True


def structured_manifest_matches(
    actual: dict[str, Any] | None,
    *,
    original_dir: Path,
    expected_dict_files: list[str],
) -> bool:
    if actual is None:
        return False
    if actual.get("dictionary_files") != expected_dict_files:
        return False
    for name in expected_dict_files:
        if not (original_dir / name).exists():
            return False
    return True


def biosyn_manifest_matches(
    actual: dict[str, Any] | None,
    *,
    original_dir: Path,
    expected_dict_files: list[str],
) -> bool:
    if actual is None:
        return False
    if actual.get("dictionary_files") != expected_dict_files:
        return False
    for name in expected_dict_files:
        if not (original_dir / name).exists():
            return False
    return True


def validate_non_empty(path: Path, label: str) -> dict[str, int | str]:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise RuntimeError(f"{label} is empty: {path}")
    return {"path": repo_rel(path), "size_bytes": size_bytes}


def build_pipeline(
    *,
    gene_url: str,
    disease_url: str,
    disease_ctd_url: str,
    chemical_url: str,
    chemical_ctd_url: str,
    species_url: str,
    cellline_url: str,
    celltype_url: str,
    umls_root: Path,
    umls_version: str,
    cache_dir: Path,
    original_dir: Path,
    structured_dir: Path,
    biosyn_dir: Path,
    manifest_path: Path,
    force: bool,
    gene_tax_ids: list[str] | None,
    disease_tree_prefixes: tuple[str, ...],
    procedure_semantic_types: tuple[str, ...],
    signsymptom_semantic_types: tuple[str, ...],
    enable_procedure: bool,
    enable_sign_symptom: bool,
) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    original_dir.mkdir(parents=True, exist_ok=True)
    structured_dir.mkdir(parents=True, exist_ok=True)
    biosyn_dir.mkdir(parents=True, exist_ok=True)

    gene_source = cache_dir / Path(gene_url).name
    disease_source = cache_dir / Path(disease_url).name
    disease_ctd_source = cache_dir / Path(disease_ctd_url).name
    chemical_source = cache_dir / Path(chemical_url).name
    chemical_ctd_source = cache_dir / Path(chemical_ctd_url).name
    species_source = cache_dir / Path(species_url).name
    cellline_source = cache_dir / Path(cellline_url).name
    celltype_source = cache_dir / Path(celltype_url).name

    original_expected = build_expected_original_signatures(
        gene_url=gene_url,
        gene_tax_ids=gene_tax_ids,
        disease_url=disease_url,
        disease_ctd_url=disease_ctd_url,
        disease_tree_prefixes=disease_tree_prefixes,
        chemical_url=chemical_url,
        chemical_ctd_url=chemical_ctd_url,
        species_url=species_url,
        cellline_url=cellline_url,
        celltype_url=celltype_url,
        umls_root=umls_root,
        umls_version=umls_version,
        procedure_semantic_types=procedure_semantic_types,
        signsymptom_semantic_types=signsymptom_semantic_types,
        enable_procedure=enable_procedure,
        enable_sign_symptom=enable_sign_symptom,
    )
    original_manifest_paths = {
        "gene": original_dir / "manifest_dict_Gene.json",
        "disease": original_dir / "manifest_dict_Disease.json",
        "chemical": original_dir / "manifest_dict_ChemicalsDrugs.json",
        "species": original_dir / "manifest_dict_Species.json",
        "cell_line": original_dir / "manifest_dict_CellLine.json",
        "cell_type": original_dir / "manifest_dict_CellType.json",
    }
    original_output_paths = {
        "gene": original_dir / "dict_Gene.txt",
        "disease": original_dir / "dict_Disease.txt",
        "chemical": original_dir / "dict_ChemicalsDrugs.txt",
        "species": original_dir / "dict_Species.txt",
        "cell_line": original_dir / "dict_CellLine.txt",
        "cell_type": original_dir / "dict_CellType.txt",
    }
    if enable_procedure:
        original_manifest_paths["procedure"] = original_dir / "manifest_dict_Procedures.json"
        original_output_paths["procedure"] = original_dir / "dict_Procedures.txt"
    if enable_sign_symptom:
        original_manifest_paths["sign_symptom"] = original_dir / "manifest_dict_SignSymptom.json"
        original_output_paths["sign_symptom"] = original_dir / "dict_SignSymptom.txt"
    original_actual_manifests = {
        key: read_json(path) for key, path in original_manifest_paths.items()
    }
    original_actions: dict[str, str] = {}
    original_rebuilt = False

    for key, expected in original_expected.items():
        has_output = original_output_paths[key].exists()
        matches = original_manifest_matches(original_actual_manifests[key], expected)
        must_rebuild = force or not has_output or not matches
        original_actions[key] = "rebuilt" if must_rebuild else "reused"
        original_rebuilt = original_rebuilt or must_rebuild

    print("[1/7] Building original gene dictionary")
    download_gene_file(gene_url, gene_source, force=force)
    gene_manifest = build_gene_dictionary(
        source_url=gene_url,
        source_gz=gene_source,
        output_path=original_dir / "dict_Gene.txt",
        manifest_path=original_dir / "manifest_dict_Gene.json",
        force=(force or original_actions["gene"] == "rebuilt"),
        tax_ids=set(gene_tax_ids) if gene_tax_ids else None,
    )

    print("[2/7] Building original disease dictionary")
    download_disease_file(disease_url, disease_source, force=force)
    download_disease_file(disease_ctd_url, disease_ctd_source, force=force)
    disease_manifest = build_disease_dictionary(
        source_url=disease_url,
        source_xml=disease_source,
        ctd_url=disease_ctd_url,
        source_ctd_gz=disease_ctd_source,
        output_path=original_dir / "dict_Disease.txt",
        manifest_path=original_dir / "manifest_dict_Disease.json",
        force=(force or original_actions["disease"] == "rebuilt"),
        tree_prefixes=disease_tree_prefixes,
        enable_ctd_merge=True,
    )

    print("[3/7] Building original chemical dictionary")
    download_chemical_file(chemical_url, chemical_source, force=force)
    download_chemical_file(chemical_ctd_url, chemical_ctd_source, force=force)
    chemical_manifest = build_chemical_dictionary(
        source_url=chemical_url,
        source_obo=chemical_source,
        ctd_url=chemical_ctd_url,
        source_ctd_gz=chemical_ctd_source,
        output_path=original_dir / "dict_ChemicalsDrugs.txt",
        manifest_path=original_dir / "manifest_dict_ChemicalsDrugs.json",
        force=(force or original_actions["chemical"] == "rebuilt"),
        enable_ctd_merge=True,
    )

    print("[4/7] Building original species dictionary")
    download_species_file(species_url, species_source, force=force)
    species_manifest = build_species_dictionary(
        source_url=species_url,
        source_tgz=species_source,
        output_path=original_dir / "dict_Species.txt",
        manifest_path=original_dir / "manifest_dict_Species.json",
        force=(force or original_actions["species"] == "rebuilt"),
    )

    print("[5/7] Building original cell line dictionary")
    download_cellline_file(cellline_url, cellline_source, force=force)
    cellline_manifest = build_cellline_dictionary(
        source_url=cellline_url,
        source_txt=cellline_source,
        output_path=original_dir / "dict_CellLine.txt",
        manifest_path=original_dir / "manifest_dict_CellLine.json",
        force=(force or original_actions["cell_line"] == "rebuilt"),
    )

    print("[6/7] Building original cell type dictionary")
    download_celltype_file(celltype_url, celltype_source, force=force)
    celltype_manifest = build_celltype_dictionary(
        source_url=celltype_url,
        source_obo=celltype_source,
        output_path=original_dir / "dict_CellType.txt",
        manifest_path=original_dir / "manifest_dict_CellType.json",
        force=(force or original_actions["cell_type"] == "rebuilt"),
    )

    procedure_manifest = None
    if enable_procedure:
        print("[7/10] Building original procedure dictionary")
        if not umls_root.exists():
            raise FileNotFoundError(f"UMLS root not found: {umls_root}")
        procedure_manifest = build_procedure_dictionary(
            umls_root=umls_root,
            umls_version=umls_version,
            output_path=original_dir / "dict_Procedures.txt",
            manifest_path=original_dir / "manifest_dict_Procedures.json",
            force=(force or original_actions["procedure"] == "rebuilt"),
            semantic_types=procedure_semantic_types,
        )

    signsymptom_manifest = None
    if enable_sign_symptom:
        print("[8/10] Building original sign/symptom dictionary")
        if not umls_root.exists():
            raise FileNotFoundError(f"UMLS root not found: {umls_root}")
        signsymptom_manifest = build_signsymptom_dictionary(
            umls_root=umls_root,
            umls_version=umls_version,
            output_path=original_dir / "dict_SignSymptom.txt",
            manifest_path=original_dir / "manifest_dict_SignSymptom.json",
            force=(force or original_actions["sign_symptom"] == "rebuilt"),
            semantic_types=signsymptom_semantic_types,
        )

    expected_dict_files = sorted(path.name for path in original_output_paths.values())
    structured_manifest_path = structured_dir / "manifest_vocabulary.json"
    biosyn_manifest_path = biosyn_dir / "manifest_biosyn_exports.json"
    structured_matches = structured_manifest_matches(
        read_json(structured_manifest_path),
        original_dir=original_dir,
        expected_dict_files=expected_dict_files,
    )
    biosyn_matches = biosyn_manifest_matches(
        read_json(biosyn_manifest_path),
        original_dir=original_dir,
        expected_dict_files=expected_dict_files,
    )
    structured_action = "rebuilt" if force or original_rebuilt or not structured_matches else "reused"
    biosyn_action = "rebuilt" if force or original_rebuilt or not biosyn_matches else "reused"

    print("[9/10] Building structured vocabulary bundle")
    structured_manifest = build_vocabulary(
        source_dir=original_dir,
        output_dir=structured_dir,
        dictionary_files=expected_dict_files,
        force=(force or original_rebuilt or not structured_matches),
    )

    print("[10/10] Exporting BioSyn-ready dictionaries")
    biosyn_manifest = build_biosyn_exports(
        source_dir=original_dir,
        output_dir=biosyn_dir,
        dictionary_files=expected_dict_files,
        force=(force or original_rebuilt or not biosyn_matches),
    )

    checks = {
        "original_gene": validate_non_empty(original_dir / "dict_Gene.txt", "original gene dictionary"),
        "original_disease": validate_non_empty(original_dir / "dict_Disease.txt", "original disease dictionary"),
        "original_chemical": validate_non_empty(original_dir / "dict_ChemicalsDrugs.txt", "original chemical dictionary"),
        "original_species": validate_non_empty(original_dir / "dict_Species.txt", "original species dictionary"),
        "original_cellline": validate_non_empty(original_dir / "dict_CellLine.txt", "original cell line dictionary"),
        "original_celltype": validate_non_empty(original_dir / "dict_CellType.txt", "original cell type dictionary"),
        "structured_combined": validate_non_empty(structured_dir / "vocabulary_combined.jsonl", "structured combined vocabulary"),
        "structured_alias_hits": validate_non_empty(structured_dir / "alias_hits.jsonl", "structured alias hits"),
        "structured_manifest": validate_non_empty(structured_dir / "manifest_vocabulary.json", "structured manifest"),
        "biosyn_combined": validate_non_empty(biosyn_dir / "biosyn_dictionary_all.txt", "biosyn combined dictionary"),
        "biosyn_manifest": validate_non_empty(biosyn_dir / "manifest_biosyn_exports.json", "biosyn manifest"),
    }
    if enable_procedure:
        checks["original_procedure"] = validate_non_empty(
            original_dir / "dict_Procedures.txt",
            "original procedure dictionary",
        )
    if enable_sign_symptom:
        checks["original_sign_symptom"] = validate_non_empty(
            original_dir / "dict_SignSymptom.txt",
            "original sign/symptom dictionary",
        )

    manifest = {
        "built_at": utc_now(),
        "pipeline": "official-source-original-then-structured",
        "root": repo_rel(REPO_ROOT),
        "cache_dir": repo_rel(cache_dir),
        "original_dir": repo_rel(original_dir),
        "structured_dir": repo_rel(structured_dir),
        "biosyn_dir": repo_rel(biosyn_dir),
        "current_official_sources": {
            "gene": "NCBI Gene / Entrez Gene",
            "disease": "MeSH + CTD Diseases",
            "chemical": "ChEBI + CTD Chemicals",
            "species": "NCBI Taxonomy",
            "cell_line": "Cellosaurus",
            "cell_type": "Cell Ontology",
            "procedure": "UMLS",
            "sign_symptom": "UMLS",
        },
        "known_gaps": {
            "planned_source_merges": [
                "disease + direct OMIM merge",
                "chemical + MeSH merge",
            ],
        },
        "source_urls": {
            "gene": gene_url,
            "disease": disease_url,
            "disease_ctd": disease_ctd_url,
            "chemical": chemical_url,
            "chemical_ctd": chemical_ctd_url,
            "species": species_url,
            "cell_line": cellline_url,
            "cell_type": celltype_url,
            "umls_root": repo_rel(umls_root),
            "umls_version": umls_version,
        },
        "parameters": {
            "force": force,
            "gene_tax_ids": gene_tax_ids if gene_tax_ids else "all rows in source file",
            "disease_tree_prefixes": list(disease_tree_prefixes),
            "enable_procedure": enable_procedure,
            "enable_sign_symptom": enable_sign_symptom,
            "procedure_semantic_types": list(procedure_semantic_types),
            "signsymptom_semantic_types": list(signsymptom_semantic_types),
        },
        "actions": {
            "original": original_actions,
            "structured": structured_action,
            "biosyn": biosyn_action,
        },
        "original_manifests": {
            "gene": gene_manifest,
            "disease": disease_manifest,
            "chemical": chemical_manifest,
            "species": species_manifest,
            "cell_line": cellline_manifest,
            "cell_type": celltype_manifest,
            "procedure": procedure_manifest,
            "sign_symptom": signsymptom_manifest,
        },
        "structured_manifest": structured_manifest,
        "biosyn_manifest": biosyn_manifest,
        "validation": checks,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the full vocabulary pipeline from official public sources.")
    parser.add_argument("--gene-url", default=DEFAULT_GENE_URL)
    parser.add_argument("--disease-url", default=DEFAULT_DISEASE_URL)
    parser.add_argument("--disease-ctd-url", default=DEFAULT_DISEASE_CTD_URL)
    parser.add_argument("--chemical-url", default=DEFAULT_CHEMICAL_URL)
    parser.add_argument("--chemical-ctd-url", default=DEFAULT_CHEMICAL_CTD_URL)
    parser.add_argument("--species-url", default=DEFAULT_SPECIES_URL)
    parser.add_argument("--cellline-url", default=DEFAULT_CELLLINE_URL)
    parser.add_argument("--celltype-url", default=DEFAULT_CELLTYPE_URL)
    parser.add_argument("--umls-root", default=str(DEFAULT_UMLS_ROOT))
    parser.add_argument("--umls-version", default=DEFAULT_UMLS_VERSION)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--original-dir", default=str(DEFAULT_ORIGINAL_DIR))
    parser.add_argument("--structured-dir", default=str(DEFAULT_STRUCTURED_DIR))
    parser.add_argument("--biosyn-dir", default=str(DEFAULT_BIOSYN_DIR))
    parser.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--gene-tax-ids", nargs="*", default=None)
    parser.add_argument("--disease-tree-prefixes", nargs="*", default=["C"])
    parser.add_argument("--procedure-semantic-types", nargs="*", default=list(DEFAULT_PROCEDURE_SEMANTIC_TYPES))
    parser.add_argument("--signsymptom-semantic-types", nargs="*", default=list(DEFAULT_SIGNSYMPTOM_SEMANTIC_TYPES))
    parser.add_argument("--enable-procedure", dest="enable_procedure", action="store_true")
    parser.add_argument("--disable-procedure", dest="enable_procedure", action="store_false")
    parser.add_argument("--enable-sign-symptom", dest="enable_sign_symptom", action="store_true")
    parser.add_argument("--disable-sign-symptom", dest="enable_sign_symptom", action="store_false")
    parser.add_argument("--force", action="store_true")
    parser.set_defaults(enable_procedure=True, enable_sign_symptom=True)
    args = parser.parse_args()

    manifest = build_pipeline(
        gene_url=args.gene_url,
        disease_url=args.disease_url,
        disease_ctd_url=args.disease_ctd_url,
        chemical_url=args.chemical_url,
        chemical_ctd_url=args.chemical_ctd_url,
        species_url=args.species_url,
        cellline_url=args.cellline_url,
        celltype_url=args.celltype_url,
        umls_root=Path(args.umls_root),
        umls_version=args.umls_version,
        cache_dir=Path(args.cache_dir),
        original_dir=Path(args.original_dir),
        structured_dir=Path(args.structured_dir),
        biosyn_dir=Path(args.biosyn_dir),
        manifest_path=Path(args.manifest_path),
        force=args.force,
        gene_tax_ids=args.gene_tax_ids,
        disease_tree_prefixes=tuple(args.disease_tree_prefixes),
        procedure_semantic_types=tuple(args.procedure_semantic_types),
        signsymptom_semantic_types=tuple(args.signsymptom_semantic_types),
        enable_procedure=args.enable_procedure,
        enable_sign_symptom=args.enable_sign_symptom,
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()

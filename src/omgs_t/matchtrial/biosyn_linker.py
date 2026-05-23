from __future__ import annotations

import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import huggingface_hub
from sklearn.exceptions import NotFittedError

from .schemas import BioSynCandidate, BioSynLinkingResult, QueryAnalysisResult
from .vocabulary_normalizer import _category_mentions, normalize_space


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parents[1]
MODELS_DIR = REPO_ROOT / "models"
DEFAULT_BIOSYN_DICT_DIR = REPO_ROOT / "data" / "vocabulary" / "biosyn_ready"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "vocabulary" / "biosyn_cache"

def _compat_cached_download(url_or_filename: str, *args, **kwargs) -> str:
    if "://" not in str(url_or_filename):
        return huggingface_hub.hf_hub_download(url_or_filename, *args, **kwargs)
    parsed = urlparse(str(url_or_filename))
    parts = [part for part in parsed.path.split("/") if part]
    try:
        resolve_idx = parts.index("resolve")
    except ValueError as exc:
        raise ValueError(f"Unsupported Hugging Face URL for cached_download: {url_or_filename}") from exc
    repo_id = "/".join(parts[:resolve_idx])
    revision = parts[resolve_idx + 1]
    filename = "/".join(parts[resolve_idx + 2 :])
    return huggingface_hub.hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, **kwargs)


huggingface_hub.cached_download = _compat_cached_download

from biosyn import BioSyn, DictionaryDataset, TextPreprocess  # type: ignore  # noqa: E402


MODEL_BY_CATEGORY: dict[str, str] = {
    "disease": "dmis-lab/biosyn-sapbert-bc5cdr-disease",
    "gene": "dmis-lab/biosyn-sapbert-bc2gn",
    "drug": "dmis-lab/biosyn-sapbert-bc5cdr-chemical",
}

LOCAL_MODEL_DIR_BY_CATEGORY: dict[str, Path] = {
    "disease": MODELS_DIR / "biosyn-sapbert-bc5cdr-disease",
    "gene": MODELS_DIR / "biosyn-sapbert-bc2gn",
    "drug": MODELS_DIR / "biosyn-sapbert-bc5cdr-chemical",
}

DICT_BY_CATEGORY: dict[str, str] = {
    "disease": "dict_Disease.txt",
    "gene": "dict_Gene.txt",
    "drug": "dict_ChemicalsDrugs.txt",
}


@dataclass
class _BioSynAssets:
    biosyn: BioSyn
    dictionary: np.ndarray
    dict_sparse_embeds: np.ndarray
    dict_dense_embeds: np.ndarray
    preprocessor: TextPreprocess


class BioSynLinker:
    def __init__(
        self,
        dictionary_dir: Path | None = None,
        cache_dir: Path | None = None,
        use_cuda: bool = False,
        max_length: int = 25,
    ):
        self.dictionary_dir = dictionary_dir or DEFAULT_BIOSYN_DICT_DIR
        self.cache_dir = cache_dir or DEFAULT_CACHE_DIR
        self.use_cuda = use_cuda
        self.max_length = max_length
        self._assets: dict[str, _BioSynAssets] = {}
        self.dict_by_category = DICT_BY_CATEGORY

    def _is_complete_model_dir(self, path: Path) -> bool:
        if not path.exists():
            return False
        candidates = [path]
        snapshots = path / "snapshots"
        if snapshots.exists():
            candidates.extend(sorted(x for x in snapshots.iterdir() if x.is_dir()))
        required_any_weights = ("pytorch_model.bin", "model.safetensors")
        for candidate in candidates:
            has_config = (candidate / "config.json").exists()
            has_weights = any((candidate / name).exists() for name in required_any_weights)
            has_sparse = (candidate / "sparse_encoder.pk").exists()
            has_sparse_weight = (candidate / "sparse_weight.pt").exists()
            if has_config and has_weights and has_sparse and has_sparse_weight:
                return True
        return False

    def _resolve_local_model_dir(self, path: Path) -> Path | None:
        if not path.exists():
            return None
        snapshots = path / "snapshots"
        candidates = [path]
        if snapshots.exists():
            candidates.extend(sorted(x for x in snapshots.iterdir() if x.is_dir()))
        required_any_weights = ("pytorch_model.bin", "model.safetensors")
        for candidate in candidates:
            has_config = (candidate / "config.json").exists()
            has_weights = any((candidate / name).exists() for name in required_any_weights)
            has_sparse = (candidate / "sparse_encoder.pk").exists()
            has_sparse_weight = (candidate / "sparse_weight.pt").exists()
            if has_config and has_weights and has_sparse and has_sparse_weight:
                return candidate
        return None

    def resolve_model_name_or_path(self, category: str) -> str:
        local_path = LOCAL_MODEL_DIR_BY_CATEGORY[category]
        resolved_local = self._resolve_local_model_dir(local_path)
        if resolved_local is not None:
            return str(resolved_local)
        return MODEL_BY_CATEGORY[category]

    def _cache_path(self, category: str) -> Path:
        model_name = Path(self.resolve_model_name_or_path(category)).name
        dict_name = DICT_BY_CATEGORY[category].replace(".txt", "")
        return self.cache_dir / f"cached_{model_name}_{dict_name}.pk"

    def _load_assets(self, category: str) -> _BioSynAssets:
        if category in self._assets:
            return self._assets[category]

        model_name = self.resolve_model_name_or_path(category)
        dictionary_path = self.dictionary_dir / DICT_BY_CATEGORY[category]
        if not dictionary_path.exists():
            raise FileNotFoundError(f"BioSyn dictionary not found: {dictionary_path}")

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_path(category)
        biosyn = BioSyn(max_length=self.max_length, use_cuda=self.use_cuda)
        biosyn.load_model(model_name_or_path=model_name)
        preprocessor = TextPreprocess()

        if cache_path.exists():
            with cache_path.open("rb") as fin:
                cached = pickle.load(fin)
            assets = _BioSynAssets(
                biosyn=biosyn,
                dictionary=cached["dictionary"],
                dict_sparse_embeds=cached["dict_sparse_embeds"],
                dict_dense_embeds=cached["dict_dense_embeds"],
                preprocessor=preprocessor,
            )
            self._assets[category] = assets
            return assets

        dictionary = DictionaryDataset(dictionary_path=str(dictionary_path)).data
        dictionary_names = dictionary[:, 0]
        try:
            dict_sparse_embeds = biosyn.embed_sparse(names=dictionary_names, show_progress=True)
        except NotFittedError:
            biosyn.init_sparse_encoder(corpus=dictionary_names)
            dict_sparse_embeds = biosyn.embed_sparse(names=dictionary_names, show_progress=True)
        dict_dense_embeds = biosyn.embed_dense(names=dictionary_names, show_progress=True)
        with cache_path.open("wb") as fout:
            pickle.dump(
                {
                    "dictionary": dictionary,
                    "dict_sparse_embeds": dict_sparse_embeds,
                    "dict_dense_embeds": dict_dense_embeds,
                },
                fout,
            )
        assets = _BioSynAssets(
            biosyn=biosyn,
            dictionary=dictionary,
            dict_sparse_embeds=dict_sparse_embeds,
            dict_dense_embeds=dict_dense_embeds,
            preprocessor=preprocessor,
        )
        self._assets[category] = assets
        return assets

    def link_mentions(self, mentions: list[str], category: str, topk: int = 5) -> list[BioSynCandidate]:
        if category not in MODEL_BY_CATEGORY:
            return []
        assets = self._load_assets(category)
        candidates: list[BioSynCandidate] = []
        for mention in mentions:
            clean = normalize_space(mention)
            if not clean:
                continue
            processed = assets.preprocessor.run(clean)
            if not processed:
                continue
            try:
                sparse = assets.biosyn.embed_sparse(names=[processed])
            except NotFittedError:
                assets.biosyn.init_sparse_encoder(corpus=assets.dictionary[:, 0])
                sparse = assets.biosyn.embed_sparse(names=[processed])
            dense = assets.biosyn.embed_dense(names=[processed])
            sparse_score = assets.biosyn.get_score_matrix(query_embeds=sparse, dict_embeds=assets.dict_sparse_embeds)
            dense_score = assets.biosyn.get_score_matrix(query_embeds=dense, dict_embeds=assets.dict_dense_embeds)
            hybrid_score = assets.biosyn.get_sparse_weight().item() * sparse_score + dense_score
            candidate_idxs = assets.biosyn.retrieve_candidate(score_matrix=hybrid_score, topk=topk)
            predictions = assets.dictionary[candidate_idxs].squeeze(0)
            for rank, prediction in enumerate(predictions, start=1):
                alias = str(prediction[0])
                canonical_id = str(prediction[1])
                candidates.append(
                    BioSynCandidate(
                        category=category,
                        mention=clean,
                        canonical_id=canonical_id,
                        alias=alias,
                        rank=rank,
                    )
                )
        return candidates

    def link_query_analysis(
        self,
        query: str,
        query_info: QueryAnalysisResult,
        categories: tuple[str, ...] = ("disease", "gene", "drug"),
        topk: int = 5,
    ) -> BioSynLinkingResult:
        grouped_mentions = self._biosyn_mentions(query_info)
        candidates: list[BioSynCandidate] = []
        for category in categories:
            mentions = grouped_mentions.get(category, [])
            if not mentions:
                continue
            candidates.extend(self.link_mentions(mentions=mentions, category=category, topk=topk))
        counts = Counter(item.category for item in candidates)
        return BioSynLinkingResult(
            query=query,
            source=query_info.source,
            candidates=candidates,
            per_category_counts=dict(counts),
        )

    def _biosyn_mentions(self, query_info: QueryAnalysisResult) -> dict[str, list[str]]:
        fallback = _category_mentions(query_info)

        def dedupe(items: list[str]) -> list[str]:
            ordered: list[str] = []
            seen: set[str] = set()
            for item in items:
                clean = normalize_space(item)
                if not clean or clean in seen:
                    continue
                seen.add(clean)
                ordered.append(clean)
            return ordered

        disease_mentions = dedupe(list(query_info.linking_disease_mentions))
        biomarker_mentions = dedupe(list(query_info.linking_biomarker_mentions))
        drug_mentions = dedupe(list(query_info.linking_drug_mentions))

        return {
            "disease": disease_mentions or fallback.get("disease", []),
            "gene": biomarker_mentions or fallback.get("gene", []),
            "drug": drug_mentions or fallback.get("drug", []),
            "species": fallback.get("species", []),
            "cell_line": fallback.get("cell_line", []),
            "cell_type": fallback.get("cell_type", []),
        }

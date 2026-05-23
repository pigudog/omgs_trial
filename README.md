# OMGs Trial Materials Release v1

This release provides code to build retrieval-ready clinical-trial materials.
It does not include FUSCC local trial records or derived local trial artifacts.

The primary use case is institutional trial matching: users provide their own
local clinical-trial inventory in the same JSON format and build local
retrieval materials. The source label remains `local_fuscc` for compatibility.
See `examples/local_fuscc_template.deidentified.json` for the de-identified
FUSCC-like template.

The `public` ClinicalTrials.gov path is optional. It was added only for users
who cannot obtain or disclose an institutional clinical-trial inventory, so they
can still run a transparent public-data build. It is not the manuscript's main
trial corpus and is disabled by default.

## Environment

```bash
conda env create -f environment.yml
conda activate omgs_trial
pip install -r requirements.txt
pip install -e .
```

## Default Local Build

Place user-owned local trials at:

```text
data/fuscc_local/trials_fuscc_local_standard.json
```

Use `examples/local_fuscc_template.deidentified.json` as the format reference.
It is a de-identified template, not a real released FUSCC trial record.

Then run:

```bash
bash scripts/02_build_unified_trial_db.sh
bash scripts/03_build_trial_embeddings.sh
bash scripts/04_upload_embeddings.sh
bash scripts/08_build_bm25_indices.sh
```

## Optional Public Build

Public processing requires explicit opt-in:

```bash
ENABLE_PUBLIC=1 bash scripts/01_public_preprocess.sh
ENABLE_PUBLIC=1 SOURCE_FILTER=public bash scripts/02_build_unified_trial_db.sh
ENABLE_PUBLIC=1 SOURCE_FILTER=public bash scripts/03_build_trial_embeddings.sh
ENABLE_PUBLIC=1 SOURCE_FILTER=public bash scripts/04_upload_embeddings.sh
ENABLE_PUBLIC=1 SOURCE_FILTER=public bash scripts/08_build_bm25_indices.sh
```

Use `SOURCE_FILTER=all` only when intentionally combining local and public
materials. Public exports use the fixed archive date `2025-10-29`.

## Vocabulary and BioSyn Materials

```bash
bash scripts/06_build_vocabulary.sh
bash scripts/07_build_biosyn_cache.sh
```

This builds dictionaries and BioSyn-ready cache materials. Query-time retrieval
and reranking services are outside this v1 release boundary.

## External Data and Models

This release does not bundle ClinicalTrials.gov records, BioSyn/SapBERT model
weights, UMLS files, or downloaded vocabulary sources. The scripts only provide
local build steps. Users who enable these downloads are responsible for
checking and following the terms of the original sources before use.

Before enabling the optional public build, users should review the
ClinicalTrials.gov Terms and Conditions. Public builds should attribute
ClinicalTrials.gov, record the data processing date, and document any filtering
or transformation. If redistribution is planned, users should confirm that their
planned use is permitted by the source terms.

BioSyn/SapBERT models, UMLS, and third-party vocabulary resources are downloaded
from their respective providers. Users should review and comply with each
provider's license, access agreement, and redistribution restrictions. If any
source terms do not permit redistribution, do not redistribute the downloaded
materials; rebuild them locally instead.

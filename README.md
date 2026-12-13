# AI Reality Check

**Evidence-Based AI Claim Verification | Python | NLP | Machine Learning**

AI Reality Check is a Python and Streamlit application for examining claims about artificial intelligence. It retrieves passages from a user-supplied local evidence corpus, assesses their relationship to a claim with natural language inference (NLI), and presents a cautious result with source attribution.

The project combines semantic embeddings, FAISS retrieval, transformer-based NLI, conservative evidence aggregation, and a separate evaluation interface. Claim analysis requires a valid local evidence corpus and the configured open-source model weights. The repository does not distribute datasets or model weights.

## Project objectives

- Examine specific, checkable claims about artificial intelligence.
- Retrieve relevant evidence from an authorized local corpus.
- Distinguish evidence that supports, contradicts, or is neutral toward a claim.
- Preserve source attribution and evidence traceability.
- Return insufficient evidence when available material does not justify a directional conclusion.
- Provide an evaluation framework with dataset validation, split verification, prediction provenance, and evaluation safeguards.

## Implemented architecture

### Claim verification workflow

1. **User interface:** Streamlit accepts a claim and presents the verification result.
2. **Preprocessing:** `src/preprocessing.py` normalizes claim text and splits multi-sentence submissions into checkable statements.
3. **Embeddings:** Sentence Transformers creates vector representations for evidence and claims.
4. **Evidence retrieval:** FAISS searches the local evidence corpus for candidate passages.
5. **NLI classification:** A Hugging Face transformer classifies retrieved evidence relative to each claim as entailment, contradiction, or neutral.
6. **Verdict aggregation:** Conservative rules combine evidence classifications and return insufficient evidence when the result is inconclusive.
7. **Reporting:** The application displays the outcome, explanation, retrieved passages, and available source attribution.

### Main implementation modules

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit application and dashboard |
| `src/config.py` | Environment-backed verification settings |
| `src/data_loader.py` | Evidence loading, validation, and bounded corpus snapshots |
| `src/preprocessing.py` | Text normalization and claim splitting |
| `src/embeddings.py` | Sentence Transformer integration |
| `src/evidence_retrieval.py` | FAISS semantic retrieval |
| `src/nli_classifier.py` | Transformer-based NLI classification |
| `src/verdict_engine.py` | Evidence classification and verdict aggregation |
| `src/verification_engine.py` | Verification pipeline orchestration |
| `src/report_generator.py` | Sourced verification reports |
| `src/evaluation_ui.py` | Evaluation upload interface and result display |
| `evaluation/` | Dataset schemas, loading, splits, metrics, provenance, snapshots, and safeguards |
| `tests/` | Automated unit and integration tests |
| `docs/` | Architecture, evaluation, annotation, and governance documentation |

## Technology and requirements

- Python `>=3.12,<3.13`
- Streamlit
- Sentence Transformers and Hugging Face Transformers
- FAISS CPU
- Pandas, NumPy, scikit-learn, and Plotly
- Pytest
- Git

The dependency ranges are recorded in `requirements.txt`. Windows PowerShell examples below use Python 3.12.

## Installation

From the project root, open Windows PowerShell. Create and activate the virtual environment, then install the declared dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In VS Code, select the Python interpreter inside `.venv`. If the project virtual environment already exists, activate it directly rather than recreating it:

```powershell
.\.venv\Scripts\Activate.ps1
```

The first claim analysis may need to download the configured models unless their weights are already available in the local model cache. No paid API or proprietary hosted AI service is used.

## Running the application

Start the Streamlit application from the project root:

```powershell
streamlit run app.py
```

The app has two sections:

- **Dashboard:** Submit a claim and inspect retrieved evidence and the resulting assessment. The verification engine is initialized only on the Dashboard path, not when navigating to Evaluation.
- **Evaluation:** Upload a supported dataset and prediction bundle, validate them, run the existing evaluation workflow, inspect metrics, and download machine-readable results. Evaluation does not load models or perform claim-verification inference.

The uploader is configured for a 50 MiB maximum per file in `.streamlit/config.toml`; the application also checks that limit before reading or staging uploads.

## Evidence corpus configuration

The Dashboard looks by default for:

```text
data/processed/evidence.jsonl
```

Set `AI_RC_EVIDENCE_FILE` to use a different local CSV, JSONL, or NDJSON evidence file. Each record must contain non-empty `text` and `source` fields. An optional `url` field and additional metadata are preserved.

Example JSONL record:

```json
{"id":"source-record-id","text":"Evidence passage text","source":"Publisher or dataset name","url":"https://publisher.example/document"}
```

Evidence URLs containing embedded usernames or passwords are rejected. Only safe HTTP and HTTPS source URLs can become clickable links. Use only evidence you are authorized to access and retain, and preserve the original source details.

For each Dashboard analysis, the application captures the corpus into a size-bounded in-memory snapshot, calculates SHA-256 from those captured bytes, parses and validates those same bytes, and builds the engine from the resulting records. This makes the cache identity correspond to the corpus records used to create the index. A concurrent file write during capture is not prevented as an atomic filesystem operation; the digest still describes the captured byte sequence that was parsed.

## Models and verification safeguards

Default model identifiers:

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **NLI:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`

Override them with `AI_RC_EMBEDDING_MODEL` and `AI_RC_NLI_MODEL`.

The verification settings are:

| Setting | Default | Environment variable |
|---|---:|---|
| Retrieval cosine similarity cutoff | `0.35` | `AI_RC_MIN_SIMILARITY` |
| NLI minimum probability | `0.60` | `AI_RC_NLI_MIN_PROBABILITY` |
| NLI top-two probability margin | `0.15` | `AI_RC_NLI_MIN_MARGIN` |
| Maximum retrieved records per claim | `5` | `AI_RC_TOP_K` |

These are configurable engineering starting values, not scientifically validated or calibrated confidence thresholds. Low-certainty or insufficient-margin NLI outputs are treated as neutral. Mixed, neutral, missing, or inconclusive evidence does not produce a directional conclusion. NLI probabilities are model outputs, not calibrated real-world confidence estimates.

## Evaluation framework

The `evaluation/` package includes:

- Evaluation schemas, dataset validation, and CSV, JSONL, and NDJSON loading.
- Reproducible split assignment, structured leakage audits, and frozen snapshots.
- Versioned prediction bundles and evaluation runners.
- Retrieval, classification, insufficient-evidence, and evidence-attribution metric functions where the required annotations are available.
- Separate annotation-quality and adjudication reporting.
- Provenance recording and final-test authorization safeguards.

### AVeriTeC

The Evaluation page supports the original AVeriTeC `train.json` and `dev.json` partitions through a separate **classification-only** workflow. It preserves official train and dev membership, presents dev as validation, and quarantines empty claims. Retrieval, NLI, insufficient-evidence, and attribution metrics are unavailable where AVeriTeC lacks the required annotations. The official dev partition is not an independent test partition; no test split is inferred.

AVeriTeC is handled and reported separately and documented as CC BY-NC 4.0. That recorded license does not automatically grant rights to third-party source passages. Review applicable terms, attribution, and intended use before redistribution. See [the evaluation documentation](evaluation/README.md#averitec-conversion-and-classification-only-evaluation) and [the evaluation protocol](docs/evaluation_protocol.md).

### Final-test protection

Ordinary evaluation workflows reject final-test scoring. A separate authorization and provenance framework exists, but genuine production final-test evaluation is **hard-disabled** in code. Do not interpret synthetic fixtures or test-only output as genuine benchmark performance.

## Data governance

Evaluation collection and use are governed by the [data governance policy](docs/data_governance.md) and its [Source Eligibility Checklist](docs/data_governance.md#source-eligibility-checklist).

The approved purpose is personal educational and resume/portfolio use, with a preference for commercially compatible AI-specific sources because future commercial use is possible. This is not a legal determination that a particular portfolio use is noncommercial. AI-specific collection remains gated until source permissions and operational private-storage, access, synchronization, and backup controls are verified. The governance document identifies `C:\AI_Reality_Check_Private_Data` as the intended private-data location; the operational controls are still pending verification. OneDrive is for code and documentation, not private AI-specific data. Cloud backups are not approved.

No genuine AI-specific human-annotated evaluation dataset or benchmark results are claimed as completed. Dataset license entries are provenance records, not independent proof of permission.

## Testing and checks

Run the automated test suite from the project root:

```powershell
python -m pytest -p no:cacheprovider -q
```

Run compilation and patch-format checks:

```powershell
python -m compileall -q app.py src evaluation tests
git diff --check
```

The latest reported full-suite run completed with **589 passed and 1 skipped**. The skipped test requires Windows symbolic-link privileges. This is a recorded test result, not an application performance metric; rerun the commands after changes to verify the current checkout.

## Limitations and project status

- Verification depends on the coverage and quality of the supplied evidence corpus.
- Semantic similarity does not establish factual relevance, and NLI can be incorrect.
- Retrieval and NLI thresholds have not been scientifically calibrated.
- Genuine AI-specific human annotation and benchmark results remain pending governance approval and collection.
- AVeriTeC evaluation is classification-only under the current adapter and must remain separate from AI-specific results.
- Final-test evaluation remains disabled.
- Snapshot hashing binds the digest to captured and indexed records, but file writes during capture are not prevented through an atomic filesystem snapshot.

The repository contains automated tests for application, evaluation, validation, and integrity behavior. Successful tests establish the tested software behavior only; they do not establish scientific validity, benchmark accuracy, licensing permission, or production readiness.

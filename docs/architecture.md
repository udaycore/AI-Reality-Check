# AI Reality Check architecture

This document describes the implemented verification path and the local data and model requirements. A returned result is based on passages retrieved from the configured evidence collection; the app does not search the public web or invent citations.

## Data flow

**User claim → preprocessing → claim extraction → embeddings → evidence retrieval → NLI classification → verdict aggregation → report generation**

1. **User input (`app.py`, `src/ui_logic.py`)** — The Streamlit interface validates a non-empty claim with a maximum length of 2,000 characters. Invalid input is reported before analysis begins.
2. **Preprocessing and claim extraction (`src/preprocessing.py`)** — Whitespace is normalized and a multi-sentence submission is split into sentence-sized statements. The normalized claim is retained in the result.
3. **Evidence loading (`src/data_loader.py`)** — The app reads a local CSV, JSONL, or NDJSON file. Each record must include non-empty `text` and `source`; `url` and additional metadata are carried through when supplied. The default path is `data/processed/evidence.jsonl`, configurable with `AI_RC_EVIDENCE_FILE`.
4. **Embeddings (`src/embeddings.py`)** — The open-source Sentence Transformer `sentence-transformers/all-MiniLM-L6-v2` encodes evidence and claim text. The adapter loads weights lazily and reports model/network failures. `AI_RC_EMBEDDING_MODEL` can select a different compatible model.
5. **Evidence retrieval (`src/evidence_retrieval.py`)** — Normalized vectors are indexed with FAISS inner product and top-ranked passages are returned only when their cosine similarity meets the configurable cutoff (`AI_RC_MIN_SIMILARITY`, initially `0.35`). This is an uncalibrated starting value, not a validated relevance boundary. Similarity ranks retrieval candidates; it is not treated as proof or a truth score.
6. **NLI classification (`src/nli_classifier.py`)** — The Hugging Face model `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` classifies each retrieved passage as premise relative to the claim as hypothesis, yielding entailment, contradiction, and neutral scores. A directional prediction is downgraded to neutral unless its top probability reaches `AI_RC_NLI_MIN_PROBABILITY` (initially `0.60`) and its margin over the second score reaches `AI_RC_NLI_MIN_MARGIN` (initially `0.15`). These are configurable, unvalidated starting values. The model is open source and loaded lazily. `AI_RC_NLI_MODEL` can select a different compatible three-class NLI checkpoint. SentencePiece is an explicit dependency for the configured DeBERTa tokenizer.
7. **Verdict aggregation (`src/verdict_engine.py`, `src/verification_engine.py`)** — Every extracted statement has a separate retrieval and NLI pass. Evidence carries the sub-claim it was assessed against. Consistent retrieved entailment produces “Supported by retrieved evidence”; consistent contradiction produces “Contradicted by retrieved evidence.” No retrieval, neutral/uncertain evidence, or conflicting/inconclusive evidence returns “Insufficient evidence.” For multi-sentence claims, every extracted statement must have the same directional outcome for the overall result to be directional.
8. **Report generation (`src/report_generator.py`)** — The display model contains only the returned verdict, explanation, classified passages, and their original source names, URLs, and metadata. Results are grouped by sub-claim. Clickable links require absolute HTTP or HTTPS URLs with a hostname; URLs containing embedded credentials or control characters are rejected.

## Evidence file format

Accepted formats are CSV, JSONL, and NDJSON. All require `text` and `source` fields. `url` is optional; extra columns/keys are retained as metadata. Records without a source name are rejected so the app does not create an unsupported citation. An example JSONL record shape is documented in the README.

The evidence corpus is limited to 50 MiB. For each Dashboard analysis, the app captures the corpus bytes once, calculates SHA-256 from those bytes, parses and validates those same bytes, and builds the verification engine from the resulting records. The original path is not reopened to build the index.

## Evaluation architecture

The Dashboard's interactive claim-verification inference and the Evaluation page are separate workflows. The Evaluation page does not initialize verification models, create predictions, or run claim inference.

The Evaluation page accepts a supported dataset and prediction bundle. It checks upload type and size (50 MiB per file) before reading or staging content, collects the dataset manifest metadata, and reports validation or prediction-alignment errors. Uploaded files are staged under generated temporary names and cleaned up after the run. Dataset source URLs are recorded as provenance only; they are not fetched. The page calls the existing evaluation runner, which validates the dataset and prediction bundle, selects the requested split, and calculates the implemented metrics. Metric groups that lack the required annotations are reported as unavailable rather than filled with invented values.

AVeriTeC uses a separate classification-only workflow. It accepts the official train and dev inputs, preserves their partition membership (dev is presented as validation), and evaluates final-verdict classification. Retrieval, NLI, insufficient-evidence, and attribution metrics remain unavailable when their annotations are absent. The generic snapshot evaluation route rejects AVeriTeC because it does not establish official partition provenance; no test split is inferred.

The evaluation system can calculate metrics from supplied datasets and predictions, but this repository does not claim completed genuine benchmark results. Synthetic fixtures are for software tests and must not be presented as real annotations, benchmark records, or evaluation results.

Final-test scoring is rejected by ordinary evaluation APIs. A separate authorization and provenance implementation exists, but production final-test evaluation remains hard-disabled in code. Do not treat the authorization framework or synthetic test results as evidence that a genuine final test has been run.

## Runtime behavior and limits

- Model weights are not included. The first verification request needs network access unless the selected models are already cached locally.
- The app caches one verification-engine instance in its Streamlit process. Cache identity includes verification settings and the SHA-256 digest of the captured corpus content, so a changed corpus produces a different cache key.
- No public web search, dataset download, or paid API is used.
- NLI model labels are predictions, not calibrated guarantees. Evaluation capability exists, but the repository does not claim completed genuine benchmark results.
- The retrieval and NLI cutoffs are not scientifically validated. They must be tuned against a suitable labeled validation set before being treated as calibrated safeguards.
- A directional verdict is a model-supported assessment of retrieved passages, not proof of a claim's truth.
- Model load, network, malformed data, and inference failures are surfaced as errors and do not produce a verdict.
- A file write concurrent with corpus capture is not prevented by an atomic filesystem snapshot. The digest identifies the captured byte sequence that was parsed, but a concurrent writer may affect which sequence is captured.

## Data governance

AI-specific evaluation collection remains gated pending source-permission review and operational verification of private storage, access controls, synchronization, and backup controls. The approved private-data location and unresolved operational requirements are documented in the [data governance policy](data_governance.md). The OneDrive project workspace is for code and documentation, not private AI-specific data. Do not treat a recorded license or a source URL as independent proof of permission.

## Local model smoke check

On 2026-12-04, the configured embedding and NLI models were loaded in the project Python 3.12.10 environment with `sentence-transformers 5.7.0`, `transformers 4.57.6`, `torch 2.15.0+cpu`, and `sentencepiece 0.2.3`. The embedding model returned a 384-dimensional vector for the smoke-test passage.

The NLI smoke-test claim was “This is a local smoke-test claim.” and its synthetic premise was “This is a local smoke-test evidence passage.” The model returned `entailment` (raw model scores: entailment `0.911122`, contradiction `0.018205`, neutral `0.070673`; top-two margin `0.840448`). The configured provisional certainty safeguards passed for this one run. This fixture is synthetic and is not a factual source or evidence record. This smoke check demonstrates model loading and execution only; it is not an accuracy measurement, validation result, or evidence that the application verifies real-world claims correctly.

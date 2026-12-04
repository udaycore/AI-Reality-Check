# AI Reality Check architecture

This document describes the implemented verification path and the local data and model requirements. A returned result is based on passages retrieved from the configured evidence collection; the app does not search the public web or invent citations.

## Data flow

**User claim → preprocessing → claim extraction → embeddings → evidence retrieval → NLI classification → verdict aggregation → report generation**

1. **User input (`app.py`, `src/ui_logic.py`)** — The Streamlit interface validates a non-empty claim with a maximum length of 2,000 characters. Invalid input is reported before analysis begins.
2. **Preprocessing and claim extraction (`src/preprocessing.py`)** — Whitespace is normalized and a multi-sentence submission is split into sentence-sized statements. The normalized claim is retained in the result.
3. **Evidence loading (`src/data_loader.py`)** — The app reads a local CSV or JSONL file. Each record must include non-empty `text` and `source`; `url` and additional metadata are carried through when supplied. The default path is `data/processed/evidence.jsonl`, configurable with `AI_RC_EVIDENCE_FILE`.
4. **Embeddings (`src/embeddings.py`)** — The open-source Sentence Transformer `sentence-transformers/all-MiniLM-L6-v2` encodes evidence and claim text. The adapter loads weights lazily and reports model/network failures. `AI_RC_EMBEDDING_MODEL` can select a different compatible model.
5. **Evidence retrieval (`src/evidence_retrieval.py`)** — Normalized vectors are indexed with FAISS inner product and top-ranked passages are returned only when their cosine similarity meets the configurable cutoff (`AI_RC_MIN_SIMILARITY`, initially `0.35`). This is an uncalibrated starting value, not a validated relevance boundary. Similarity ranks retrieval candidates; it is not treated as proof or a truth score.
6. **NLI classification (`src/nli_classifier.py`)** — The Hugging Face model `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` classifies each retrieved passage as premise relative to the claim as hypothesis, yielding entailment, contradiction, and neutral scores. A directional prediction is downgraded to neutral unless its top probability reaches `AI_RC_NLI_MIN_PROBABILITY` (initially `0.60`) and its margin over the second score reaches `AI_RC_NLI_MIN_MARGIN` (initially `0.15`). These are configurable, unvalidated starting values. The model is open source and loaded lazily. `AI_RC_NLI_MODEL` can select a different compatible three-class NLI checkpoint. SentencePiece is an explicit dependency for the configured DeBERTa tokenizer.
7. **Verdict aggregation (`src/verdict_engine.py`, `src/verification_engine.py`)** — Every extracted statement has a separate retrieval and NLI pass. Evidence carries the sub-claim it was assessed against. Consistent retrieved entailment produces “Supported by retrieved evidence”; consistent contradiction produces “Contradicted by retrieved evidence.” No retrieval, neutral/uncertain evidence, or conflicting/inconclusive evidence returns “Insufficient evidence.” For multi-sentence claims, every extracted statement must have the same directional outcome for the overall result to be directional.
8. **Report generation (`src/report_generator.py`)** — The display model contains only the returned verdict, explanation, classified passages, and their original source names, URLs, and metadata. Results are grouped by sub-claim. The UI only creates links for absolute HTTP or HTTPS URLs with a host.

## Evidence file format

Accepted formats are CSV and JSONL. Both require `text` and `source` columns/keys. `url` is optional; extra columns/keys are retained as metadata. Records without a source name are rejected so the app does not create an unsupported citation. An example JSONL record shape is documented in the README.

## Runtime behavior and limits

- Model weights are not included. The first verification request needs network access unless the selected models are already cached locally.
- The app caches the loaded corpus index and model adapters during its Streamlit process.
- No public web search, dataset download, or paid API is used.
- NLI model labels are predictions, not calibrated guarantees. This project has no benchmark evaluation results yet.
- The retrieval and NLI cutoffs are not scientifically validated. They must be tuned against a suitable labeled validation set before being treated as calibrated safeguards.
- A directional verdict is a model-supported assessment of retrieved passages, not proof of a claim's truth.
- Model load, network, malformed data, and inference failures are surfaced as errors and do not produce a verdict.

## Local model smoke check

On 2026-12-04, the configured embedding and NLI models were loaded in the project Python 3.12.10 environment with `sentence-transformers 5.7.0`, `transformers 4.57.6`, `torch 2.15.0+cpu`, and `sentencepiece 0.2.3`. The embedding model returned a 384-dimensional vector for the smoke-test passage.

The NLI smoke-test claim was “This is a local smoke-test claim.” and its synthetic premise was “This is a local smoke-test evidence passage.” The model returned `entailment` (raw model scores: entailment `0.911122`, contradiction `0.018205`, neutral `0.070673`; top-two margin `0.840448`). The configured provisional certainty safeguards passed for this one run. This fixture is synthetic and is not a factual source or evidence record. This smoke check demonstrates model loading and execution only; it is not an accuracy measurement, validation result, or evidence that the application verifies real-world claims correctly.

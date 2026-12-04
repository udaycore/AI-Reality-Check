# Planned architecture and data flow

This document describes the intended processing path for AI Reality Check. The steps are a design plan; the pipeline has not been implemented yet.

## End-to-end flow

**User claim → preprocessing → claim extraction → embeddings → evidence retrieval → NLI classification → verdict aggregation → report generation**

1. **User claim (`app.py`)** — The Streamlit interface accepts a claim and presents the eventual analysis. Input validation should reject empty or unusable text with a clear message.
2. **Preprocessing (`src/preprocessing.py`)** — Clean and prepare text consistently while retaining the original claim for display and traceability.
3. **Claim extraction (`src/claim_extractor.py`)** — Turn the submitted text into one or more focused claims that can be checked. Preserve a link back to the user’s original wording.
4. **Embeddings (`src/embeddings.py`)** — Encode claims and evidence passages into vectors using an open-source sentence embedding model.
5. **Evidence retrieval (`src/evidence_retrieval.py`)** — Search the available evidence index with FAISS and return relevant passages together with their source metadata. Retrieval supplies candidates; similarity alone is not proof that a claim is true or false.
6. **NLI classification (`src/nli_classifier.py`)** — Assess each retrieved passage against its claim as entailment, contradiction, or neutral. Keep the passage and its source attached to each classification.
7. **Verdict aggregation (`src/verdict_engine.py`)** — Combine the classified evidence under explicit rules. Produce an insufficient-evidence result when evidence is missing, weak, or inconclusive; do not infer a verdict without retrieved support.
8. **Report generation (`src/report_generator.py`)** — Present the verdict, supporting and opposing evidence, neutral context, and available citations so a reader can inspect the basis for the result.

## Supporting areas

- `src/data_loader.py` will load and validate public evidence datasets and their metadata.
- `data/raw/` and `data/processed/` are local data locations and are ignored by Git.
- `models/cache/` is reserved for local model files and is ignored by Git.
- `evaluation/` will contain evaluation procedures and recorded results based on actual runs.
- `tests/` will cover the modules and end-to-end behavior as they are implemented.

## Design constraints

- Use open-source models and public datasets; no paid API or proprietary hosted AI service is part of the design.
- Preserve source attribution from dataset through report generation.
- Do not fabricate evidence, citations, or evaluation metrics.
- Distinguish entailment, contradiction, and neutral evidence.
- Prefer an insufficient-evidence verdict when the retrieved evidence cannot justify a conclusion.

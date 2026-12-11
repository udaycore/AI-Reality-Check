# AI Reality Check

AI Reality Check is an evidence-based application for examining claims about artificial intelligence. It retrieves passages from a user-supplied local evidence collection, classifies their relationship to the claim, and displays a cautious result with source attribution.

The application code includes the verification pipeline, but it requires a sourced evidence file and open-source model weights before it can analyze claims. The repository does not distribute datasets or model weights; local ignored data may be present in a working copy.

Evaluation data collection is subject to the [data governance policy](docs/data_governance.md) and its [Source Eligibility Checklist](docs/data_governance.md#source-eligibility-checklist). AI-specific collection remains gated until source permissions are reviewed and the approved private storage/access, synchronization, and backup controls are operationally verified.

## Principles

- Use open-source models and public datasets; do not depend on paid APIs or proprietary hosted AI services.
- Ground every verdict in retrieved evidence and preserve source information.
- Distinguish evidence that entails, contradicts, or is neutral toward a claim.
- Return an insufficient-evidence outcome when available evidence does not support a conclusion.
- Report measured evaluation results only after actually running an evaluation.

## Planned architecture

The planned modules are:

- `app.py`: Streamlit user interface.
- `src/data_loader.py`: load and validate evidence datasets.
- `src/preprocessing.py`: normalize and prepare text.
- `src/claim_extractor.py`: identify claims for analysis.
- `src/embeddings.py`: create sentence embeddings.
- `src/evidence_retrieval.py`: search indexed evidence with FAISS.
- `src/nli_classifier.py`: classify evidence as entailment, contradiction, or neutral.
- `src/verdict_engine.py`: aggregate evidence into a cautious verdict.
- `src/report_generator.py`: prepare a readable analysis report with citations.
- `evaluation/`: evaluation code and measured results.
- `tests/`: automated tests.
- `data/raw/` and `data/processed/`: local dataset locations, excluded from Git.
- `models/cache/`: local model cache, excluded from Git.
- `docs/architecture.md`: planned end-to-end data flow.

## Requirements

- Python 3.12
- Git
- A virtual environment for project dependencies

## Installation

The project targets Python 3.12. From the project root, create and activate a virtual environment in Windows PowerShell, then install the declared dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Make sure VS Code selects the interpreter at `.venv` for this workspace. If the existing `.venv` is already set up, activate it directly:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Usage

The Streamlit dashboard entry point is `app.py`. Activate the virtual environment, configure a local evidence file, then start it from the project root:

```powershell
streamlit run app.py
```

The project Streamlit configuration at `.streamlit/config.toml` limits each
uploaded file to 50 MiB. The Evaluation page also checks the 50 MiB limit before
reading or staging uploaded contents.

The Evaluation page supports the original AVeriTeC `train.json` and `dev.json`
partitions as a classification-only workflow. It preserves train and dev
membership (dev is shown as validation), quarantines empty claims, and marks
retrieval/NLI-related metric groups unavailable because the dataset does not
provide their required annotations. See [the AVeriTeC conversion and licensing
notes](evaluation/README.md#averitec-conversion-and-classification-only-evaluation).

By default, the app looks for `data/processed/evidence.jsonl`. You can set `AI_RC_EVIDENCE_FILE` to use another CSV or JSONL file. Each record must contain non-empty `text` and `source` fields. An optional `url` field and any additional fields are preserved as source metadata. For example, the JSONL record shape is:

```json
{"id": "source-record-id", "text": "Evidence passage text", "source": "Publisher or dataset name", "url": "https://publisher.example/document"}
```

Only use evidence you are authorized to use and retain its original source details. If no corpus is configured, the app explains that no analysis was performed. The first analysis may download the configured Hugging Face models into the local cache; internet access is required unless those model weights are already cached. You can override the model identifiers with `AI_RC_EMBEDDING_MODEL` and `AI_RC_NLI_MODEL`. No paid API is used.

The default open model identifiers are `sentence-transformers/all-MiniLM-L6-v2` for embeddings and `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` for NLI. See the [embedding model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [NLI model card](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) for their stated model details and licenses.

Returned outcomes are “Supported by retrieved evidence,” “Contradicted by retrieved evidence,” or “Insufficient evidence.” Mixed, neutral, missing, or inconclusive evidence does not produce a directional verdict. NLI scores are model outputs, not calibrated real-world confidence estimates.

## Verification safeguards

The initial configurable cutoffs are cosine similarity `0.35`, NLI top probability `0.60`, and NLI top-two probability margin `0.15`. These are conservative engineering starting values only; they have not been calibrated or scientifically validated. Set `AI_RC_MIN_SIMILARITY`, `AI_RC_NLI_MIN_PROBABILITY`, and `AI_RC_NLI_MIN_MARGIN` to adjust them. `AI_RC_TOP_K` sets the maximum retrieved records per extracted claim. The app requires each candidate to pass the retrieval cutoff, and it downgrades a low-certainty or small-margin NLI prediction to neutral; neutral/conflicting results yield insufficient evidence.

The configured DeBERTa-v3 tokenizer uses the DeBERTa-v2 tokenizer implementation in the installed Transformers stack, which requires SentencePiece. The `sentencepiece` package is therefore listed explicitly in `requirements.txt`.

## Development

Install dependencies in the project virtual environment. Once tests have been added, run them from the project root with:

```powershell
python -m pytest
```

Do not treat the planned modules as implemented features or report model performance until code has been run against an evaluation dataset.

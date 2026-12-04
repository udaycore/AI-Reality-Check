# AI Reality Check

AI Reality Check is a planned evidence-based application for examining claims about artificial intelligence. Its goal is to retrieve relevant evidence and classify how that evidence relates to a claim before producing a transparent, evidence-backed assessment.

The project is at its foundation stage. The directories and documentation describe the planned architecture; claim verification functionality has not yet been implemented. No model or dataset is bundled or downloaded by this setup.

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

The Streamlit dashboard entry point is `app.py`. Activate the virtual environment, then start it from the project root:

```powershell
streamlit run app.py
```

The dashboard accepts claim text and clearly reports that the verification engine is not implemented yet. It does not currently retrieve evidence, produce verdicts, or provide citations. Claim extraction and the analysis pipeline remain future work. Dataset and model setup will be documented separately when those components are implemented.

## Development

Install dependencies in the project virtual environment. Once tests have been added, run them from the project root with:

```powershell
python -m pytest
```

Do not treat the planned modules as implemented features or report model performance until code has been run against an evaluation dataset.

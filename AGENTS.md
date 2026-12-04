# AI Reality Check – Project Instructions

## Project Objective
Build an evidence-based AI claim verification application.

## Main Technologies
- Python 3.12
- Streamlit
- Pandas
- Sentence Transformers
- FAISS
- Hugging Face Transformers
- Scikit-learn
- Plotly
- Pytest

## Development Rules
1. All code must run in the VS Code Python virtual environment.
2. Keep code modular and maintainable.
3. Do not use paid APIs or proprietary hosted AI services.
4. Use open-source models and public datasets.
5. Never fabricate model performance metrics.
6. Never invent evidence or source citations.
7. Every verdict must be supported by retrieved evidence.
8. Distinguish entailment, contradiction and neutral evidence.
9. Return insufficient evidence when evidence is inadequate.
10. Include error handling and tests.
11. Explain major implementation decisions.
12. Never modify unrelated modules without permission.

## Agent Workflow
- Work on one milestone at a time.
- Inspect existing code before making changes.
- Explain the implementation plan before large modifications.
- Run relevant tests after implementation.
- Report modified files and test results.
- Never claim a feature works unless it has been executed and verified.

## Project Architecture
- `app.py`: Streamlit interface
- `src/data_loader.py`: Dataset loading
- `src/preprocessing.py`: Text preprocessing
- `src/claim_extractor.py`: Claim processing
- `src/embeddings.py`: Sentence embeddings
- `src/evidence_retrieval.py`: FAISS search
- `src/nli_classifier.py`: NLI classification
- `src/verdict_engine.py`: Evidence aggregation
- `src/report_generator.py`: Analysis report
- `evaluation/`: Evaluation metrics
- `tests/`: Automated tests

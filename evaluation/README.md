# Evaluation package

This package defines the schemas and, in later approved phases, will provide loading, split checks, metrics, execution, reports, and visualizations. It currently contains only record schemas. No evaluation dataset is present, no dataset has been downloaded, and no performance results have been generated.

## Dataset families

- **AVeriTeC:** a broader fact-verification benchmark, kept separate in all reports from the AI-specific set. Preserve its original labels and metadata and use the explicit mapping in `schema.AVERI_TEC_LABEL_MAP`. The accepted license recorded in its manifest is CC BY-NC 4.0. No data is redistributed by this repository at this phase.
- **AI-specific:** an English-only, human-annotated set about generative AI, large language models, AI capabilities, benchmarks and performance, safety and limitations, and research findings. The pilot target is 100 claims, with a later expansion goal of 300–500.

## Phase 1 status

`schema.py` defines dataset manifests, examples, sources, evidence labels, sub-claim attribution, independent annotations, and verdict/NLI labels. Schema validation is not evidence that any dataset has been collected or annotated. See [`docs/evaluation_protocol.md`](../docs/evaluation_protocol.md) and [`docs/annotation_guide.md`](../docs/annotation_guide.md).

Dataset licensing and local storage/redistribution arrangements must be reviewed and documented before data is downloaded, copied, or committed. Phase 6 model evaluation additionally requires a separately approved dataset, completed annotations, and a verified license decision.

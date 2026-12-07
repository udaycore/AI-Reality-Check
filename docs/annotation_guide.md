# AI-specific evaluation annotation guide

This guide specifies how the planned AI-specific pilot should be labeled. It does not contain claims, evidence, labels, or evaluation results. Annotators must use traceable primary sources such as research papers, official documentation, and technical reports. Never create a claim, passage, citation, or label to fill a quota.

AI-specific collection is currently gated. Before accepting a dataset or source,
complete the [data governance policy and Source Eligibility Checklist](data_governance.md#source-eligibility-checklist).
Do not begin collection while source permissions, storage/access, synchronization,
or retention decisions are pending. A dataset-level license does not establish
permission to reproduce third-party source passages.

## Scope and unit of annotation

The target language is English. In-scope topics are generative AI, large language models, AI capabilities, AI benchmark/performance claims, AI safety/limitations, and AI research findings. Each record starts with one checkable claim. If the claim contains multiple independently verifiable statements, identify sub-claims and label/evaluate each one separately before assigning the overall verdict.

For each claim and sub-claim, record:

- Exact wording and stable IDs.
- Evidence passage(s), source ID, source name, working source URL, publication date when available, and applicable license/provenance metadata.
- Whether each passage is relevant to retrieval and, separately, its entailment, contradiction, or neutral relation to that sub-claim.
- Final verdict and a concise rationale tied to the cited passages or documented search scope.
- The IDs of evidence passages assigned to each sub-claim.

Do not treat semantic similarity as evidence of support. A passage may be retrieval-relevant while neutral to the claim.

## Final verdict definitions

- **Supported:** the available cited evidence entails the material claim.
- **Refuted:** the available cited evidence contradicts the material claim.
- **Not Enough Evidence:** the inspected evidence is absent or insufficient to support or refute the claim. Record what sources/search scope were considered and why that evidence is insufficient; do not manufacture a negative citation.
- **Conflicting Evidence:** credible cited evidence materially supports and contradicts the claim, or the claim selectively presents a conflicting record. Identify both sides and explain the conflict.

For NLI pair labels, use the separate three-way labels entailment, contradiction, and neutral. Do not substitute final-verdict labels for pair labels.

## Independent annotation and adjudication

1. Two annotators independently label every AI-specific claim without seeing the other annotator’s labels or the model output.
2. Each annotation includes its own verdict, evidence IDs where applicable, sub-claim/evidence assignments, and written justification. For “Not Enough Evidence,” the justification describes the search scope and why the reviewed record does not establish a direction.
3. Compare labels after both independent annotations are complete. Record raw agreement and Cohen’s kappa for the four nominal verdicts, plus the label counts; report the sample size and treatment of missing/undefined agreement cases.
4. A disagreement is adjudicated by a third person who was not one of the two annotators. Preserve both original annotations, the adjudicator ID, the adjudicated verdict, and the rationale. Never overwrite independent labels with the adjudicated outcome.
5. Resolve source URL/date/license problems before admitting a record to the evaluation set. If the evidence or provenance cannot be verified, exclude or mark the example unresolved; do not guess.

## Pilot size and quality controls

The first AI-specific pilot target is 100 fully sourced and independently annotated claims. Expansion toward 300–500 occurs only after pilot review of label ambiguity, source coverage, missing data, class distribution, and agreement. These are collection targets, not achieved counts. Report actual counts only after the records exist and pass validation.

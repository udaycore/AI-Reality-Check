# AI-specific evaluation annotation guide

This guide specifies how the planned AI-specific pilot should be labeled. It does not contain claims, evidence, labels, or evaluation results. Annotators must use traceable primary sources such as research papers, official documentation, and technical reports. Never create a claim, passage, citation, or label to fill a quota.

AI-specific collection is currently gated. Before accepting a dataset or source,
complete the [data governance policy and Source Eligibility Checklist](data_governance.md#source-eligibility-checklist).
Collection remains gated while source permissions or storage/access and
synchronization controls are unresolved or awaiting operational verification.
The approved storage, access, backup, and retention policy is recorded in the
governance document, but the controls are not claimed to have been configured
or verified. A dataset-level license does not establish permission to
reproduce third-party source passages.

## Scope and unit of annotation

The target language is English. In-scope topics are generative AI, large language models, AI capabilities, AI benchmark/performance claims, AI safety/limitations, and AI research findings. Each record starts with one checkable claim. If the claim contains multiple independently verifiable statements, identify sub-claims and label/evaluate each one separately before assigning the overall verdict.

For each claim and sub-claim, each annotator independently records:

- Exact wording and stable IDs.
- Evidence passage(s), source ID, source name, working source URL, publication date when available, and applicable license/provenance metadata.
- For each passage and claim/sub-claim, whether it is relevant to retrieval and, separately, its entailment, contradiction, or neutral relation.
- Final verdict and a concise rationale tied to the cited passages or documented search scope.
- The IDs of evidence passages assigned to each sub-claim.

Store the two annotators' records separately. Use an explicit missing/null
judgment when an annotation has not been made; do not encode it as `false`,
`neutral`, an empty evidence selection, or an empty subclaim assignment. An
explicit empty list means the annotator completed that judgment and selected
nothing; null means the judgment is unavailable. Store adjudication as a
separate record and never replace or edit either original annotation.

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
3. Compare labels after both independent annotations are complete. For four overall verdict classes, report paired sample size, class counts by annotator, raw agreement, and Cohen’s kappa. Count missing annotation slots and missing verdicts separately and exclude them from paired calculations. If kappa is undefined, state why. For evidence selection, relevance, NLI, and subclaim/evidence assignments, report comparison counts, missing counts, disagreement counts, and disagreement rates separately; do not present these as verdict kappa.
4. Every defined disagreement in verdict, evidence selection, relevance, NLI, or subclaim/evidence assignment is adjudicated by a third person who was not one of the two annotators. Record the adjudicator ID, rationale, and decision for each disputed field in a separate adjudication record. Preserve both original annotations unchanged. If a judgment is missing from either annotator, report it as missing; do not treat it as an agreement or disagreement.
5. Resolve source URL/date/license problems before admitting a record to the evaluation set. If the evidence or provenance cannot be verified, exclude or mark the example unresolved; do not guess.

## Pilot size and quality controls

The first AI-specific pilot target is 100 fully sourced and independently annotated claims. Expansion toward 300–500 occurs only after pilot review of label ambiguity, source coverage, missing data, class distribution, and agreement. These are collection targets, not achieved counts. Report actual counts only after the records exist and pass validation.

# Milestone 3 evaluation protocol

This protocol governs evaluation runs. No model-performance metrics should be claimed before an actual, valid run on approved data and predictions.

Dataset collection is gated by the project [data governance policy](data_governance.md)
and its [Source Eligibility Checklist](data_governance.md#source-eligibility-checklist).
Policy decisions are recorded, but location/access configuration, OneDrive
synchronization scope, local/external backup setup, and deletion operations
remain pending verification. Do not begin AI-specific data collection until
the required operational controls and source permissions have been verified.

## Evaluation arms and separation

### AVeriTeC benchmark

Use the official AVeriTeC dataset as a broader fact-verification benchmark and report it separately from the AI-specific set. Preserve original claim, question/answer records, justifications, metadata, split identity, provenance, and verbatim verdict label. Both observed source spellings `Conflicting Evidence/Cherry-picking` and `Conflicting Evidence/Cherrypicking` map explicitly to `Conflicting Evidence`; retain each source value intact. Record the applicable CC BY-NC 4.0 license and dataset citation. The local adapter performs classification-only evaluation because AVeriTeC does not provide per-answer relevance or NLI labels. Retrieval, NLI, insufficient-evidence, and attribution results remain unavailable unless suitable annotations are separately supplied and validated. See the conversion and licensing instructions in [`evaluation/README.md`](../evaluation/README.md).

### AI-specific evaluation set

Create a separately versioned English-language set covering generative AI, large language models, AI capabilities, AI benchmarks/performance, AI safety/limitations, and AI research findings. Target 100 pilot claims, expanding toward 300–500 only after pilot validation. Require two independent annotations and adjudicate disagreements as detailed in [`annotation_guide.md`](annotation_guide.md). Use traceable primary sources and preserve original URLs, publication dates, source IDs, and license metadata.

### Storage and license gate

Before any download, copy, or annotation, complete the project's data governance gate and Source Eligibility Checklist. Keep AVeriTeC and AI-specific records separately identified. The recorded AVeriTeC license does not by itself resolve rights in third-party source passages; review the release terms and underlying source permissions for the intended storage and use. Approved AI-specific private-data storage is `C:\AI_Reality_Check_Private_Data`; the OneDrive workspace is for code and documentation. Access is intended for the user's Windows account and essential administrators. Cloud backups are not approved; use a separately protected local or external drive, whose actual configuration remains pending verification. Retention is 12 months after project completion, with earlier deletion if data is no longer needed or permission is withdrawn. These decisions do not open the collection gate: operational controls and source permissions must be verified before collection.

AI-specific dataset and source records use eligibility states `pending`, `approved`, and `rejected`. Missing eligibility defaults to `pending`; unknown states fail validation. The project owner is the final authority. Non-synthetic AI-specific scoring requires an explicitly approved dataset and every source to be approved, plus complete annotations. These status values record the user's decision and are not independent legal or permission verification. Synthetic test bundles remain marked `synthetic_test` and are never benchmark results.

## Label model

Project-level gold labels are `Supported`, `Refuted`, `Not Enough Evidence`, and `Conflicting Evidence`. NLI pair labels remain `entailment`, `contradiction`, and `neutral`. Retrieval relevance is an independent annotation, not derived from NLI label. Per-subclaim verdicts and evidence IDs must be preserved so a passage assigned to one sub-claim cannot silently count as evidence for another.

AVeriTeC’s source labels are retained verbatim and mapped through `evaluation.schema.AVERI_TEC_LABEL_MAP`. Do not rewrite source labels in place or merge AVeriTeC results into AI-specific results. The adapter maps official dev records to the project's `validation` enum without changing their membership and records the original partition as metadata. AI-specific split generation and leakage checks remain separate.

## Splits and leakage controls

Retain official benchmark split assignments where supplied; do not infer or silently reshuffle them. For AI-specific examples, generate reproducible train/validation/test splits grouped by claim clusters, documents, and sources so none overlap across splits. Deduplicate normalized and near-duplicate claims/evidence across splits. Use validation data only to select retrieval/NLI cutoffs; freeze settings before test scoring. Test labels remain isolated until the evaluation run is frozen.

`evaluation.splits.audit_split_leakage()` produces a deterministic structured
report under `structured-split-audit-v1`. It reports exact normalized claim
duplicates, near-duplicate claims and evidence text, shared source IDs,
document IDs, evidence IDs, normalized evidence text, and canonical source URL
matches. Findings include matching basis, stable match-key digest, affected
record IDs, split names, pair counts, and severity. Each exact finding group
represents one identity/reason; each near-duplicate finding represents a direct
record pair. Unique unordered record pairs are counted once across all reasons,
while reason-specific pair counts sum pairs separately per reason and may count
the same pair multiple times. Unique affected-record counts count each record
ID once among those unique pairs. Finding-group counts are reason-specific
groups, not unique connected components. Cross-split matches are blocking; same-split
duplicates are separate warnings. Invalid source URLs block the audit because
their canonical identity cannot be established. `validate_split_leakage()`
continues to raise on cross-split leakage and malformed source URLs while
allowing same-split duplicate findings. The 0.97 similarity threshold is
configurable, provisional, and not scientifically validated.

Canonical URL matches use `source-url-v2` and detect equivalent normalized
URLs even when the records use different source IDs. AI-specific split
assignment keeps records linked by these URLs together. AVeriTeC official
train/dev membership remains under its adapter's control and is never
reassigned.

The report includes assignment connected components, calculated by transitive
closure over direct matching edges. If A matches B and B matches C, all three
are assigned together even if A does not directly match C. Component summaries
list IDs and size but do not imply that all pairs directly match. This
conservative policy can over-group records and affect split balance; direct
matches are shown separately in the finding groups and unique-pair lists.

### Canonical source URL identity

The `evaluation.source_identity.canonical_source_url()` helper returns a
versioned comparison key (`source-url-v2`) for source leakage checks. It does
not rewrite the original citation URL in the dataset, fetch the URL, follow
redirects, or establish that two URLs serve identical content. Keep original
source URLs as provenance.

The deterministic policy accepts absolute HTTP(S) URLs only. It rejects
credentials, malformed authorities, ambiguous numeric hosts (including legacy
hexadecimal, octal, shortened, and mixed numeric IPv4 notation), invalid ports,
scoped IPv6, backslashes, whitespace/control characters, and malformed
percent escapes. It lowercases scheme and host, applies the `idna` 3.21
package's UTS #46 non-transitional processing with STD3 rules (IDNA2008-
compatible output), removes one terminal hostname dot, removes only the
scheme's default port (80 for HTTP, 443 for HTTPS), and compresses IPv6
literals. HTTP and HTTPS variants share a key. It
removes path dot segments, decodes percent-encoded unreserved characters only,
uppercases percent-escape hex digits without decoding reserved characters, and
preserves path case. Path, query, and fragment use RFC 3986 URI character
syntax; raw non-ASCII component text must be percent-encoded. Fragments are
removed. Query order and duplicate parameters are preserved. An explicitly
empty query marker is retained; a marker left only by removed tracking
parameters is not. Only `utm_*`,
`gclid`, `fbclid`, `dclid`,
`gbraid`, `wbraid`, `msclkid`, `igshid`, `mc_cid`, and `mc_eid` parameters are
removed; unknown parameters and values are retained. No `www` alias is
assumed. Redirects, mirrors, and publisher aliases remain outside this
syntactic normalization policy and require separately reviewed evidence.
`source-url-v2` changes IDNA and percent-escape behavior from `source-url-v1`;
keys from the two versions must not be compared directly. The IDNA dependency
is pinned to 3.21; upgrading it requires review of host-key behavior.

## Metric protocol

- **Retrieval:** Precision@5, Recall@5, and MRR@10. Define the relevance judgment and eligible-query denominator in each report. Queries with no relevant gold passage are reported separately; do not assign undefined Recall/MRR values a fabricated score.
- **NLI:** accuracy, per-class precision and recall, macro F1, and a confusion matrix for entailment, contradiction, and neutral. Keep gold-pair results separate from results on the system’s retrieved passages.
- **Final verdict:** accuracy, macro F1, per-class F1, and confusion matrix for the four project verdicts.
- **Insufficient-evidence detection:** report class precision/recall/F1, false directional verdict rate on gold insufficient cases, and coverage/selective error. Separate absent-relevant-evidence cases from neutral/conflicting cases.
- **Sub-claim attribution:** measure accuracy of evidence-to-subclaim assignment and report the denominator and wrong-subclaim errors. Phase 3 should also implement tuple-level precision/recall/F1 so partial attribution errors are visible.

Report class support and missing labels. For undefined metric cases, show “not defined” with a reason rather than substituting a score. The currently configured similarity/NLI cutoffs are unvalidated; tune them only on validation data.

## Reproducibility and reporting

### Frozen snapshot records

Before final evaluation, freeze the exact processed dataset files into a new
caller-selected snapshot directory with `evaluation.snapshots.create_snapshot`.
For a new AI-specific snapshot, supply a validated
`evaluation.splits.SplitConfiguration`; the snapshot creator recomputes the
assignments from the complete loaded dataset and rejects any mismatch. The
configuration schema records its version, algorithm ID/version, random seed,
requested fractions, provisional near-duplicate threshold, near-duplicate
algorithm, grouping/text-normalization/randomization/audit policy versions, and
source URL normalization version (`source-url-v2`). The
snapshot separately records actual split counts/fractions, expected and actual
record-to-split mappings, mismatch IDs, connected-group integrity, and the
input-order check. Since linked components are indivisible, realized fractions
may differ from requested fractions.

The split verifier supports AI-specific records only. It uses the existing
deterministic grouped assignment algorithm and rejects unsupported algorithm
or policy versions. It checks that recomputation is independent of input
ordering and that connected source/document/evidence/claim groups remain in a
single actual split. Caller-provided split values are compared against the
recomputed output; descriptive metadata cannot assert that those values are
correct. The 0.97 near-duplicate threshold remains provisional and has not
been empirically validated.

Format v2 is used for new verified AI-specific snapshots. Format v1 keeps its
original manifest field interpretation, snapshot-ID calculation, and loading
and verification behavior. Existing v1 `split_assignment` data is descriptive
metadata only and is not independently recomputed. AVeriTeC snapshots may
retain caller-supplied train/dev-like values on the v1 path, but these values
do not independently establish official partition provenance and generic
snapshot evaluation is disabled for AVeriTeC. No test split is inferred and
AVeriTeC is never sent through automatic AI-specific assignment. Missing
optional provenance remains explicitly null; do not infer it. Do not overwrite
a snapshot: content changes require a new destination and snapshot ID.

Snapshot identity is SHA-256 over canonical JSON of all content and provenance
fields except the snapshot ID, creation timestamp, and separate manifest
integrity hash. The timestamp therefore documents when the freeze occurred
without making unchanged content acquire a new identity. Verification must
re-hash the frozen files, reload and validate the records, compare split
membership digests, and run the existing AI-specific leakage check. For v2 it
also reruns assignment from the recorded supported configuration and compares
the complete verification result. V1 snapshots use their historical checks.
The manifest integrity hash detects accidental edits but is not a signature.
Snapshotting verifies supplied assignments; it does not approve dataset
eligibility, select models, or tune thresholds.

### Snapshot-bound predictions and evaluation

Prediction bundle v2 binds each prediction file to a frozen snapshot with the
exact `snapshot_id` and snapshot `manifest_sha256`, alongside dataset ID,
version, family, split, prediction schema version, producer metadata, and exact
prediction IDs. Both snapshot fields are mandatory. The origin declaration is
self-reported and never grants test-only access or eligibility.

Production uses `evaluation.runner.run_snapshot_evaluation(snapshot_directory,
predictions_path, split=...)`. Verification order is fixed: independently
verify the snapshot manifest, processed-file hashes, schemas, membership and
split assignment; load only hash-checked copies of those processed files;
parse the prediction bundle; compare both snapshot identifiers and all dataset
and split identity fields; reject synthetic inputs; enforce existing
AI-specific eligibility, annotation and adjudication requirements; require
exact prediction ID coverage; then call the established metric functions.
There is no raw dataset-path parameter, so callers cannot replace the frozen
records after verification. The raw-file `run_evaluation()` continues to
support v1 bundles and rejects v2 bundles, which must use the snapshot-aware
entry point.

`DatasetManifest.sha256` retains its source-dataset meaning. It is not
reinterpreted as a processed snapshot hash. Processed-file hashes are verified
from the snapshot manifest and summarized in run provenance; the prediction
file hash and snapshot ID/manifest hash are also recorded. These hashes detect
mismatch relative to the supplied snapshot but are not a digital signature or
independent proof of who created it. Preserve a trusted snapshot manifest hash
separately when chain-of-custody is required.

AVeriTeC remains a separate classification-only workflow with its official
train/dev mapping and no test partition. Generic AVeriTeC snapshots are
rejected by `run_snapshot_evaluation()` because they do not establish official
partition provenance. Use the existing v1 `run_averitec_classification()` raw
conversion workflow; its mapping and metric behavior are unchanged. Synthetic
integration fixtures use an isolated `evaluation.testing` helper and are not
genuine benchmark or human-annotation results. Deterministic metrics and stable
JSON key order do not make complete output files byte-identical because each
run records its actual UTC timestamp.

Snapshot file hashes are checked before and during copy into temporary
storage, but the local implementation resolves and reopens filesystem paths
without locking them to stable platform-specific handles. A hostile process
with write access could race path resolution and opening. This concurrent
filesystem modification scenario is outside the current security guarantee;
hash checks detect content changes but are not a complete defense against
such races. Keep snapshot directories quiescent and restrict write access
during verification and evaluation.

Snapshot infrastructure tests use only explicit synthetic fixtures in
temporary directories. Do not treat these fixtures as human annotations,
benchmark candidates, or results. No real dataset is frozen by the snapshot
infrastructure workstream. The collection gate remains closed until the
operational controls and source permissions in
[`data_governance.md`](data_governance.md) are verified. Do not create private
snapshots in the OneDrive code workspace; the storage policy and pending
operational checks continue to apply.

Each run should record the git commit, Python/dependency versions, model IDs and revisions, dataset ID/version/license/citation/hash, split manifest, all random seeds, metric configuration, threshold values, timestamp, and hardware/runtime details. Seed Python, NumPy, PyTorch CPU/GPU, and split generation. Note that seeds do not guarantee bitwise determinism across all hardware and library versions.

Reports should include dataset-family-separated result tables, class distributions, missing-data counts, confusion matrices, retrieval metric summaries, insufficient-evidence/coverage analysis, and sub-claim attribution results. Visualizations should show sample counts and split; no report should be produced from test fixtures as if they were real-world evaluation data. Store machine-readable manifests and metrics alongside human-readable summaries.

### Final-test access and provenance

The ordinary raw-file and snapshot evaluation APIs reject `test` before metric
calculation; prediction v1/v2 formats remain supported for train/validation.
Scoring internals expose no caller-settable test-split Boolean or arbitrary
pre-scoring callback. A non-synthetic test run requires the scoped attempt from
the dedicated final-test flow, which is revalidated and consumed in the fixed
ledger at the scoring boundary. Direct internal calls without that attempt fail
closed.
Final test uses a separate schema-versioned authorization bound to an
AI-specific snapshot v2, exact prediction bytes, validation selection result,
model/producer provenance, metric configuration, code/runtime fingerprints,
purpose, rationale, approver attestation, and expiry. The validation reference
must be a complete evaluation-result schema v1 document with a valid runner
run ID, complete metric groups, exact prediction/snapshot provenance, full
prediction coverage, and the same snapshot, model, producer configuration, and
metric configuration. The authorization stores the exact validation-result
byte digest and run ID. Because local result files have no signature, the
authorization separately records an explicit owner attestation and labels the
reference `schema_validated_owner_attestation`; this is not cryptographic proof
that the runner produced the file or that the attestation is truthful. A model
must have a locally rehashed artifact or an immutable
provider revision. A mutable branch or alias is not sufficient.

Preflight verifies all inputs and the existing governance, annotation,
adjudication, leakage, and prediction alignment checks before touching the run
ledger. The authorization is consumed atomically immediately before the first
metric call. Preflight failures do not consume it; scoring failures and
interruptions do, and require a new authorization. SQLite transactions and
unique authorization IDs prevent concurrent duplicate consumption. Each run
has append-only consumed and terminal events: caught scoring errors are
`failed`, caught Python interrupts are `interrupted`, and a hard process
termination may leave only the consumed event. A separately retained
ledger-head checkpoint detects tail deletion as long as the checkpoint remains
available.
The consumption event includes the authorization digest, run purpose, snapshot
and dataset identity, prediction digest, model/configuration identity,
validation reference, and metric configuration.

Production final-test evaluation remains disabled in code until operational
storage/access controls and source-permission reviews are verified. The default
future ledger and head checkpoint are under
`C:\AI_Reality_Check_Private_Data`; the disabled API does not create or access
them, and the production API does not accept ledger-path overrides. Synthetic
test ledger overrides are context-local and do not modify production paths or
affect another thread. Tests use only temporary directories. Authorization is
a local owner attestation without
a cryptographic signature. The ledger is tamper-evident,
not tamper-proof: an owner or administrator able to rewrite both the database
and checkpoint can replace the history. ACL, backup, retention, and checkpoint
protection controls remain pending. A ledger/checkpoint mismatch fails closed;
there is no automated reset or repair. Preserve both files and reconcile them
against a separately retained trusted copy before further use. Snapshot files still contain test labels,
so filesystem access can bypass the scoring gate by direct inspection. This
workflow does not make labels secret or prevent a local owner from deliberately
changing code or records.

Final-test records remain separate from annotation-quality reports. No genuine
AI-specific final evaluation is enabled or reported by this implementation.
Synthetic test helpers are limited to explicitly marked synthetic fixtures.

## Official AVeriTeC references

## Annotation-quality reporting

Annotation-quality reports are separate from system-performance metrics. For
the four overall verdict classes, report paired sample size, class counts by
annotator, raw agreement, and Cohen's kappa. If no paired verdicts exist or the
kappa denominator is zero, report an undefined value and its reason. Missing
annotations remain missing and are excluded from paired calculations. Report
evidence-selection, relevance, NLI, and subclaim-assignment comparison counts
and disagreement rates separately. A third person adjudicates all defined
disagreements while the original annotations remain preserved.

## Official AVeriTeC references

- Schlichtkrull, Guo, and Vlachos, [AVeriTeC: A Dataset for Real-world Claim Verification with Evidence from the Web](https://papers.neurips.cc/paper_files/paper/2023/hash/cd86a30526cd1aff61d6f89f107634e4-Abstract-Datasets_and_Benchmarks.html), NeurIPS 2023 Datasets and Benchmarks.
- [Official FEVER AVeriTeC dataset page](https://fever.ai/dataset/averitec.html) for the dataset description, label spellings, metadata fields, download links, and citation.

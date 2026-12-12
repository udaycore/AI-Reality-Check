# Evaluation package

This package validates local evaluation datasets, checks split leakage, computes
the documented metrics, and orchestrates scoring of caller-supplied predictions.
It does not download datasets, create model predictions, load models, or run
inference. No benchmark dataset is committed to the repository; local ignored
dataset files may be present in a working copy.

Data collection, licensing, storage, retention, attribution, and commercial-use
requirements are governed by [`docs/data_governance.md`](../docs/data_governance.md).
Approved private AI-specific storage is `C:\AI_Reality_Check_Private_Data`;
OneDrive is for code and documentation only. Access and operational storage
controls still require verification, so the collection gate remains closed.
Cloud backup is not approved; a separately protected local/external backup
drive must be configured and verified before collection.

## Dataset families

- **AVeriTeC:** a broader fact-verification benchmark, reported separately from
  the AI-specific set. The loader preserves original labels and metadata and
  applies `schema.AVERI_TEC_LABEL_MAP`. The protocol records CC BY-NC 4.0. Dataset
  licensing and local storage/redistribution arrangements must be reviewed
  before data is downloaded, copied, or committed.
- **AI-specific:** an English-language, human-annotated set about generative AI,
  large language models, AI capabilities, benchmarks and performance, safety
  and limitations, and research findings. The pilot target is 100 claims, with
  a later expansion goal of 300–500.

Schema validation does not mean a dataset has been collected or annotated. See
[`docs/evaluation_protocol.md`](../docs/evaluation_protocol.md) and
[`docs/annotation_guide.md`](../docs/annotation_guide.md).

## Structured split audit

`evaluation.splits.audit_split_leakage()` returns a deterministic report under
`structured-split-audit-v1`. It reports exact normalized claim duplicates,
near-duplicate claims and evidence text, shared source IDs, document IDs,
evidence IDs, normalized evidence text, and canonical source URLs. Findings
include their matching basis, a stable digest key, affected example IDs, split
names, pair count, and severity. Each exact finding group represents one
matched identity/reason; each near-duplicate finding represents a direct record
pair. `unique_*_record_pair_count` counts each unordered record-ID pair once
across all reasons. `reason_specific_*_pair_count` sums pairs separately for
each reason and can count the same record pair more than once.
`unique_*_affected_record_count` counts distinct record IDs among the unique
pairs. `*_finding_group_count` counts reason-specific findings (one identity
group or one near-duplicate pair), not unique connected components. Cross-split
matches are blocking; same-split duplicates are separate
warnings and do not make `validate_split_leakage()` fail. Invalid source URLs
block the audit because they cannot be compared safely. The report records the
source identity version and configurable 0.97 near-duplicate threshold; that
threshold remains provisional and unvalidated.

The report also lists connected assignment components. Components use
transitive closure over direct matching edges: if A matches B and B matches C,
A, B, and C are assigned together even when A does not directly match C. A
component summary reports membership and size; it does not claim every pair in
the component directly matches. This conservative grouping can over-group
records and affect split balance. Direct matching reasons remain in the
duplicate findings and unique-pair lists.

Canonical URL matches use `source-url-v2`, so URL variants can link records
even when their source IDs differ. AI-specific split assignment keeps those
URL-linked records together; this extends linked-record grouping without
changing the seeded assignment procedure. Preserve AVeriTeC official train/dev
membership; never pass it through automatic AI-specific split assignment.

## AVeriTeC conversion and classification-only evaluation

`evaluation.averitec.convert_averitec_dataset(train_path, dev_path,
output_directory=...)` validates the local official train and development JSON
files and writes a project-specific classification representation under the
requested processed-data directory. It never edits its inputs and refuses to
overwrite an existing output directory. The conversion writes `train.jsonl`,
`validation.jsonl`, `quarantine.jsonl`, and `conversion_manifest.json`.

The converted JSONL is intentionally not passed through the generic
`EvaluationExample` loader: that schema requires `relevant_to_claim` and an NLI
label for every evidence item, while AVeriTeC does not supply either annotation
per answer. Question/answer data, answer type, all original fields, raw source
URLs, cached URLs, and justifications are retained as source metadata. URL
validation marks invalid values and never repairs or fetches them. No relevance,
NLI, subclaim, or human annotation is inferred.

The source label `Conflicting Evidence/Cherrypicking` is preserved verbatim and
maps explicitly to `Conflicting Evidence`. The existing
`Conflicting Evidence/Cherry-picking` spelling remains a supported alias. IDs
are generated from the immutable official partition and one-based source row
number, for example `averitec-train-000001`. The official train partition stays
train; official dev is represented as project `validation` and retains
`official_partition: dev`. No random split assignment or row shuffling occurs.

Example local conversion (the source JSON files remain untouched):

```python
from evaluation.averitec import convert_averitec_dataset

conversion = convert_averitec_dataset(
    "data/raw/averitec/train.json",
    "data/raw/averitec/dev.json",
    output_directory="data/processed/averitec",
)
print(conversion.manifest_dict())
```

The empty-claim record is retained in `quarantine.jsonl` with its original row
number and exclusion reason. Conversion provenance records SHA-256 hashes for
both raw inputs, included/quarantined counts, URL audit counts, the conversion
version, license/attribution, and the official split mapping. The version
derived from local input hashes identifies the input pair; enter this exact
`dataset_version` in the Evaluation form and prediction bundle. The actual
dataset release version should be recorded separately when verified.

The Evaluation page accepts both official JSON files for AVeriTeC. Select
`train` or `validation` (the official `dev` partition) and provide a matching
prediction bundle. AVeriTeC results contain final-verdict accuracy, per-class
precision/recall/F1, macro F1, and a confusion matrix from the existing
classification metric functions. Retrieval, NLI, insufficient-evidence, and
subclaim-attribution groups are explicitly marked unavailable with reasons and
no denominators. This is classification-only evaluation; the fully annotated
AI-specific workflow continues through the general runner unchanged.

AVeriTeC is licensed CC BY-NC 4.0. Preserve the dataset attribution and
non-commercial restriction, verify the applicable terms before redistribution,
and do not commit raw or converted benchmark data. Generated conversion files
belong under `data/processed/`, which is excluded from Git. Input hashes and
metric calculations are deterministic for unchanged inputs; conversion
manifests and evaluation exports record their actual UTC timestamps, so separate
runs are not promised to be byte-identical.

The recorded dataset license does not automatically grant rights to third-party
source passages in the records. Review the source material and intended use
separately. AVeriTeC remains isolated from the commercially compatible
AI-specific collection; do not use it commercially without separately verified
permission. The project governance policy records storage, synchronization, and
retention decisions as pending until explicitly approved.

## Local evaluation runner

### Canonical source identity

`evaluation.source_identity.canonical_source_url()` computes a comparison key
for leakage detection under policy version `source-url-v2`. It never rewrites
the original URL stored in an `EvidenceSource`, follows redirects, or accesses
the network. The key is a syntactic aid and does not prove that two URLs serve
the same content.

The policy accepts only absolute HTTP(S) URLs with valid hosts and ports and
rejects user-info, malformed authorities, ambiguous IPv4 forms (including
legacy hexadecimal, octal, shortened, and mixed numeric notation), scoped IPv6,
backslashes, whitespace/control characters, and malformed percent escapes.
It lowercases scheme and host, uses the `idna` 3.21 package with UTS #46
non-transitional processing and STD3 rules (IDNA2008-compatible output),
removes one terminal DNS dot and only the scheme's default port (80 for HTTP,
443 for HTTPS), and compresses IPv6 literals.
HTTP and HTTPS use the same key. It validates path, query, and fragment against
RFC 3986 URI character syntax; raw non-ASCII text in those components must be
percent-encoded. It removes RFC dot segments, decodes percent escapes only for
unreserved characters, and uppercases escape hex digits without decoding
reserved characters. It preserves path case and removes fragments. Query
parameter order and duplicate parameters are preserved. An explicit empty `?`
is retained, while an absent query remains absent; a query removed entirely by
the tracking-parameter policy does not leave an empty marker.
Only `utm_*`, `gclid`, `fbclid`, `dclid`, `gbraid`, `wbraid`, `msclkid`,
`igshid`, `mc_cid`, and `mc_eid` are removed; unknown names and values remain.
`www` aliases are not inferred. Redirects, mirrors, publisher aliases, and
content equivalence require separate reviewed evidence and are not detected by
this normalizer. `source-url-v2` changes the IDNA and percent-escape rules from
the earlier `source-url-v1`; keys from different policy versions must not be
compared directly. The IDNA package is pinned to 3.21 for reproducible mapping;
upgrading it requires review of the policy's host-key behavior.

### Verification-result adapter

`evaluation.verification_adapter.adapt_verification_result()` converts one
application `VerificationResult` into the version 1 `PredictionRecord`. The
caller must supply the evaluation `example_id`; the adapter will not derive or
invent one. Its verdict mapping is explicit:

| Application verdict | Evaluation prediction |
| --- | --- |
| `Supported by retrieved evidence` | `Supported` |
| `Contradicted by retrieved evidence` | `Refuted` |
| `Insufficient evidence` | `Not Enough Evidence` |

The application does not have a distinct conflicting-evidence verdict, so an
inconclusive result is never converted to `Conflicting Evidence`. Unsupported
or ambiguous application verdicts raise `VerificationAdapterError`, which
retains the original application verdict for diagnosis. A directional result
without retrieved evidence, inconsistent NLI labels, missing/duplicate
evidence IDs, and unsupported NLI labels are rejected.

Retrieved evidence IDs and the application pipeline's final NLI labels are
preserved. `gold_pair_nli_predictions` stays empty because the application
result contains no gold-pair annotations. Subclaim attribution is emitted only
when the caller supplies an explicit mapping from application subclaim text to
evaluation subclaim IDs. If that mapping is unavailable, a record can be
inspected in memory with attribution marked unavailable, but the bundle builder
refuses to serialize it alongside retrieved evidence: prediction format v1
cannot distinguish unavailable attribution from an empty prediction list.
This prevents the runner from treating missing attribution information as a
measured zero. For a no-evidence result, no attribution pairs exist and the
empty list is valid.

`create_prediction_bundle_payload()` requires a validated `DatasetManifest`,
split, origin declaration, and producer name. Optional model ID, revision, and
seed remain `null` unless the caller actually knows them. The adapter has no
timestamp or dataset hash to contribute; the existing evaluation runner
records the dataset and prediction hashes and actual run timestamp. The
original application verdicts and attribution availability are preserved in
the bundle's existing producer configuration field. `synthetic_test` must be
passed explicitly for synthetic integration predictions; the adapter never
labels test data as a benchmark automatically. All origin declarations remain
self-reported under the existing bundle contract.

The adapter creates no gold labels, sources, model revisions, or dataset
metadata, and it does not run inference or calculate metrics. Prediction bundle
validation and evaluation remain the responsibility of the existing
`load_prediction_bundle()` and `run_evaluation()` APIs.

`evaluation.predictions.load_prediction_bundle(path)` validates the versioned
JSON prediction format. `evaluation.runner.run_evaluation(dataset_path, manifest,
predictions_path, *, split, metric_config=...)` loads and validates the local
dataset, checks its declared hash when present, selects exactly the requested
split, requires one prediction record per selected example, and calls the
existing metric functions. `write_evaluation_result(result, output_path)` writes
the machine-readable JSON result to a new path and refuses to overwrite an
existing file.

The bundle format is JSON with `format_version: 1` and these top-level fields:

```json
{
  "format_version": 1,
  "dataset": {
    "dataset_id": "local-dataset-id",
    "version": "version-string",
    "family": "averitec",
    "split": "test"
  },
  "origin_declaration": "synthetic_test",
  "producer": {
    "name": "fixture producer",
    "model_id": null,
    "model_revision": null,
    "seed": 17,
    "configuration": {}
  },
  "predictions": [
    {
      "example_id": "example-001",
      "verdict": "Supported",
      "retrieved_evidence_ids": ["evidence-001"],
      "gold_pair_nli_predictions": [
        {"evidence_id": "evidence-001", "label": "entailment"}
      ],
      "retrieved_nli_predictions": [
        {"evidence_id": "evidence-001", "label": "entailment"}
      ],
      "subclaim_attributions": [
        {"subclaim_id": "subclaim-001", "evidence_id": "evidence-001"}
      ]
    }
  ]
}
```

Each prediction must include all six fields shown above. An NLI label may be
`null` to state that it is unavailable; it is never inferred. The prediction
bundle is joined only to the dataset and split named by its metadata. Evidence
IDs are scoped to each example, so identical IDs on different claims are not
pooled. Retrieved evidence without a matching gold annotation remains part of
retrieval scoring but is counted separately as unannotated and unscored for NLI.
The result also distinguishes whether an unannotated item had an NLI prediction
that could not be scored. Only available NLI predictions for matching gold
evidence are passed as explicit overrides to insufficient-evidence strata.

The declarations `synthetic_test` and `benchmark_candidate` are self-reported
input metadata, not proof of provenance. The runner preserves the declaration
and marks it as self-reported in output. Synthetic test fixtures must not be
reported as benchmark results.

Both public production scoring entry points (`run_evaluation()` and
`run_averitec_classification()`) reject bundles declaring `synthetic_test`.
Automated tests that need synthetic records to exercise the scoring path use
the isolated `evaluation.testing` helpers. Those helpers are not imported by
the application or upload UI; the AVeriTeC helper additionally requires the
producer configuration to explicitly mark the bundle as a fixture. This
test-only route does not approve data or turn its results into benchmark
evidence.

The runner preserves the official split assignments for AVeriTeC. For the
AI-specific family, it validates leakage across the full loaded dataset before
selecting a split. Dataset and source eligibility use explicit `pending`,
`approved`, and `rejected` states. Missing states default to pending and unknown
states fail validation. Non-synthetic AI-specific scoring requires user-attested
approval for the dataset and every source and complete annotations; an
extra-metadata field cannot override the schema status. The project owner is
the final eligibility authority. The runner does not verify legal permission.
The `synthetic_test` origin remains explicitly self-reported and is never
benchmark evidence; it bypasses eligibility only for synthetic test execution,
not the requirement for usable gold metric labels. AVeriTeC does not receive
AI-specific eligibility approvals or inferred evidence judgments.

Annotation JSON fields preserve missing judgments as `null`, distinct from an
explicit empty list. Each `AnnotationJudgment` can retain a verdict, selected
evidence IDs, subclaim/evidence assignments, and per-evidence/per-subclaim
relevance and NLI judgments. Optional adjudication is a separate record with a
third person's decisions; original annotation objects are not modified.
Existing records without these added fields remain loadable as missing values,
but non-synthetic AI-specific scoring fails closed until required judgments
are complete.

`evaluation.annotation_quality.annotation_quality_report(examples)` returns
four-class paired verdict sample size, missing counts, class counts by
annotator, raw agreement, Cohen's kappa, and separate evidence-selection,
relevance, NLI, and subclaim-assignment comparison/disagreement counts and
rates. Undefined kappa is `null` with a reason. This is annotation-quality
reporting, not a system-performance metric; no real-world results are implied.

Results include dataset and prediction SHA-256 hashes,
manifest citation/license/source fields, software and local Git provenance,
metric configuration, the producer seed/configuration, and the actual UTC run
timestamp. Metric calculations and JSON key ordering are deterministic, but
output is not claimed to be byte-for-byte reproducible: run timestamps reflect
the actual execution time.

The runner API is currently a Python API; no command-line entry point is
provided. Example use after preparing an approved local dataset and predictions:

```python
from evaluation.runner import run_evaluation, write_evaluation_result
from evaluation.schema import DatasetFamily, DatasetManifest, EvaluationSplit

manifest = DatasetManifest(
    dataset_id="local-dataset-id",
    family=DatasetFamily.AVERITEC,
    version="version-string",
    license="CC BY-NC 4.0",
    citation="Verified dataset citation",
    source_url="https://example.org/dataset-record",
)
result = run_evaluation(
    "data/processed/evaluation.jsonl",
    manifest,
    "evaluation/predictions.json",
    split=EvaluationSplit.TEST,
)
write_evaluation_result(result, "evaluation/reports/run-001.json")
```

The sample above describes API usage only; it does not provide data, predictions,
or results. See `evaluation/metrics.py` for the metric definitions and
`evaluation/runner.py` for run validation and result fields.

## Frozen dataset snapshots

`evaluation.snapshots.create_snapshot()` creates a new, write-once directory
from caller-supplied processed CSV, JSONL, or NDJSON evaluation files. The
caller chooses the destination. The function refuses an existing destination,
copies processed files under `data/`, validates them with
`load_evaluation_dataset()`, and atomically publishes `snapshot_manifest.json`.
It does not download data, approve eligibility, perform inference, or calculate
evaluation results. For AI-specific data, it now verifies the assignments
provided by the caller; it does not assign or rewrite splits. Snapshot creation
is not a substitute for the AI-specific collection gate or production scoring
checks.

New AI-specific snapshots use format version 2 and require a typed
`SplitConfiguration`. The versioned configuration records schema version,
algorithm ID/version, seed, requested train/validation/test fractions, near-
duplicate threshold and algorithm, grouping, text normalization, randomization,
and audit policy versions, plus the `source-url-v2` identity version. Creation independently recomputes assignments
with the existing deterministic grouped algorithm and rejects mismatches. Its
JSON-compatible verification record captures expected and actual membership,
exact mismatched IDs, actual counts/fractions, connected-group integrity, and
an input-order independence check. Requested ratios and realized counts are
separate because indivisible connected groups can make exact ratios
unattainable. The 0.97 near-duplicate threshold remains provisional and
unvalidated.

Format version 1 remains supported with its existing manifest interpretation,
snapshot-ID calculation, loading, and verification behavior. AVeriTeC snapshots
may retain caller-supplied train/dev-like partition values on the v1 metadata
path; these values are not independently verified as official partitions and
must not be used by the generic snapshot evaluation runner. They are never
passed through automatic AI-specific assignment. V2 is reserved for verified
AI-specific assignments. V1's `split_assignment` remains descriptive metadata
and its historical verifier does not independently reproduce the assignment;
this behavior is preserved for compatibility. V2 derives its
verification record from loaded records and supported configuration rather
than trusting caller-supplied assignment metadata.

Both manifest versions record validated `DatasetManifest` identity and
canonical SHA-256, optional source-manifest and original-input hashes, each
copied file's relative path/size/SHA-256, total and per-split counts, per-split
membership digests, optional quarantine counts and conversion version, and
optional provenance and limitations. Unknown optional provenance is `null`; no
provenance is inferred. The creation timestamp is actual UTC by default; an
optional timestamp is available for controlled tests.
Original input and external source-manifest files are hashed in place and are
not copied into the snapshot; their hashes are provenance records and cannot
be rechecked by `verify_snapshot()` without the original files. Verification
re-hashes every file contained in the snapshot.
`DatasetManifest.sha256` remains the declared source-dataset hash and is not
reinterpreted as the hash of the converted processed file. The snapshot-aware
runner independently verifies each processed file against the frozen snapshot
manifest and records a deterministic digest of the ordered processed-file
identities. It does not accept an external dataset path as a substitute.

The stable `snapshot_id` is `sha256-` plus SHA-256 over canonical UTF-8 JSON
(sorted keys, compact separators, no non-finite numbers) of every manifest
field except `snapshot_id`, `created_at_utc`, and `manifest_sha256`. Dataset
identity, recorded input and processed-file hashes, membership digests, split
configuration, exclusions, conversion version, provenance, and limitations
participate; timestamp does not. `manifest_sha256` covers the complete
manifest except itself, including timestamp, and detects accidental edits. It
is not a digital signature or protection against deliberate hash recalculation.

`load_snapshot_manifest()` validates the format version and both manifest
hashes. `verify_snapshot()` re-hashes copied dataset files, reloads and
schema-validates records, rejects duplicate IDs, verifies record totals and
per-split membership digests, and applies the existing leakage validator to
AI-specific snapshots. For v2 it also independently reruns the configured
assignment algorithm and compares the complete verification result. A changed
seed, ratio, policy version, record membership, or split assignment therefore
fails verification. V1 snapshots retain their existing checks and are not
retroactively reinterpreted using v2 rules. `verify_membership()` compares
validated records with frozen membership independently of file hashing.
Missing, replaced, malformed, or changed files fail verification. Snapshot
directories are never updated in place; use a new destination for changed
content.

## Snapshot-bound prediction bundles and runner

Prediction bundle format v2 adds `prediction_schema_version` and a `snapshot`
object containing the exact `snapshot_id` and `manifest_sha256`. The remaining
dataset identity, split, producer metadata, and prediction records retain the
same strict structure used by v1. Both identifiers are required and validated;
they are compared with the independently verified snapshot before scoring.
Bundle `origin_declaration` is self-reported provenance, never authorization.
Production rejects `synthetic_test` bundles.

Use `evaluation.runner.run_snapshot_evaluation(snapshot_directory,
predictions_path, split=...)` for production snapshot-bound evaluation. Its
order is: verify manifest and snapshot files; copy and re-hash the processed
files; parse the prediction bundle; compare snapshot ID/hash, dataset ID,
version, family, and split; reject synthetic inputs; enforce dataset/source
eligibility and annotation/adjudication completeness for AI-specific records;
check exact prediction ID coverage; then call the existing metric functions.
Records come only from the verified snapshot loader. There is no separate raw
dataset-path argument on this API. A v2 bundle passed to raw-file
`run_evaluation()` is rejected. Existing v1 bundles and the raw-file v1 runner
remain supported.

AI-specific snapshot runs report the snapshot ID, manifest hash, processed-file
digest, and prediction file hash in JSON provenance. Generic AVeriTeC snapshot
evaluation is disabled because snapshot metadata alone does not establish
official train/dev provenance. Use the existing
`run_averitec_classification()` raw conversion workflow, which preserves the
official train/dev mapping and classification-only metrics; no test split is
available. Snapshot verification does not grant dataset/source approval. The
test-only synthetic helper lives in
`evaluation.testing`; it is not imported by the application and does not
authorize real data.

Hashes and stable IDs detect accidental mismatch or corruption relative to the
manifest being checked. They are not signatures: someone able to replace both
the snapshot and the prediction bundle can create a different internally
consistent pair. Pin or retain the trusted snapshot manifest hash separately
for stronger chain-of-custody. Snapshot-bound runs also retain an actual UTC
timestamp, so deterministic calculations and key ordering do not imply
byte-for-byte identical result files.

The snapshot verifier and loader check file hashes, including another hash
while copying files into temporary storage. They resolve and reopen paths
rather than locking each file to a stable platform-specific handle. A hostile
process that can concurrently modify the snapshot directory may race path
resolution and file opening; this is outside the current local-workflow
security guarantee. Hash checks detect changed content but are not a complete
defense against concurrent filesystem races. Keep snapshot directories
quiescent and restrict write access during verification and evaluation.

Snapshot tests use explicitly marked synthetic fixtures in pytest temporary
directories. This implementation creates no real AVeriTeC or AI-specific
snapshot, and fixtures are not benchmark data or results. Destinations are not
hard-coded. Do not place private evaluation material in the OneDrive code
workspace; storage, access, synchronization, and backup operational checks
remain pending as recorded in
[`docs/data_governance.md`](../docs/data_governance.md).

## Streamlit Evaluation page

The application provides a conditional **Dashboard / Evaluation** navigation.
The Evaluation page accepts a CSV, JSONL, or NDJSON dataset and a version 1 JSON
prediction bundle. It asks for dataset family, split, and the manifest identity,
license, citation, and source URL fields. The source URL is provenance only and
is never requested over the network. AVeriTeC manifests must declare CC BY-NC
4.0, as enforced by the dataset schema.

The Streamlit server upload limit is configured as 50 MiB per file in
`.streamlit/config.toml`; the Evaluation page independently checks each
upload's reported size before reading its bytes. It then uses generated
filenames inside a temporary directory that is removed after both successful
and failed runs. User supplied filenames are not used as filesystem paths.
Evaluation calls the existing
`run_evaluation()` implementation and does not load verification models or
perform inference. The existing claim dashboard remains a separate navigation
choice.

Prediction IDs must exactly match the selected split. If they do not, the page
reports matched/expected prediction coverage and the missing and unexpected ID
lists, and blocks scoring. This input-alignment coverage is distinct from the
insufficient-evidence coverage metric. Undefined metric values are shown with
their denominator and reason. The page offers the resulting JSON through a
download control without writing a report to a user-selected path. Synthetic
fixture results are marked as synthetic and must not be reported as benchmark
results; benchmark provenance declarations remain self-reported.

## Final-test authorization and run ledger

The ordinary `run_evaluation()` and `run_snapshot_evaluation()` APIs reject
the `test` split before any metric function runs. Prediction v1/v2 parsing and
train/validation workflows remain supported. AVeriTeC continues to use its
separate classification-only train/dev workflow.
The scoring internals accept neither a caller-settable test-split Boolean nor
an arbitrary pre-scoring callback. A non-synthetic final-test attempt must be
installed by the dedicated final-test flow; the scoring boundary revalidates
the attempt and consumes it through the fixed ledger before calling metrics.
Direct internal calls without that active, unused attempt fail closed.

The dedicated `evaluation.final_test.run_final_test_evaluation()` API is
present but **hard-disabled** by `FINAL_TEST_EVALUATION_ENABLED = False`.
There is no environment variable, upload field, or prediction metadata value
that enables it. Do not enable the gate until operational storage/access checks
and source-permission reviews have actually been completed and recorded.
The authorization artifact is schema-versioned and binds the AI-specific v2
snapshot ID and manifest hash, exact prediction bytes, dataset/split identity,
metric configuration, producer/model identity, producer configuration hash,
validation result run ID and exact-byte hash, selected model metadata, code fingerprint, runtime
environment fingerprint, purpose, rationale, approver attestation, and expiry.
It requires either a locally recomputed model artifact SHA-256 (file or
deterministic directory-tree digest) or an immutable 40/64-character model
revision. Mutable names such as `main` and `latest` are insufficient. A result
records these provenance fields and the authorization ID. Validation files
must match evaluation-result schema v1, include a valid runner run ID, complete
metric groups, snapshot/prediction provenance, and full validation coverage.
The authorization records `schema_validated_owner_attestation`, the attestor,
and their explicit attestation text. This checks structure and binds exact
bytes; it does not cryptographically prove that a local JSON file was produced
by the runner or that the attestation is truthful.

Preflight verifies the snapshot and prediction bundle, their identities and
hashes, validation result and producer/configuration match, model artifact or
immutable revision, metric configuration, runtime/code fingerprints, existing
dataset/source eligibility, annotation completeness/adjudication, leakage,
and exact prediction coverage. Invalid preflight does not consume
authorization. Once the runner reaches the scoring boundary, it atomically
consumes the authorization in SQLite before calling a metric function. A
scoring failure or process interruption remains consumed; retry requires a new
approval artifact. Caught scoring errors are recorded as `failed`; caught
Python interrupts such as `KeyboardInterrupt` are recorded as `interrupted`.
A hard process termination may leave only the durable `consumed` event, which
still prevents reuse. The ledger stores immutable `consumed`, `completed`,
`failed`, and `interrupted` events in a hash chain and uses SQLite
`BEGIN IMMEDIATE` plus uniqueness constraints to prevent two concurrent uses
of one authorization.
The consumption event records the authorization digest, purpose, dataset and
snapshot identity, prediction digest, model/configuration identity, validation
reference, and metric configuration, including for attempts that do not finish.
A separately retained head checkpoint detects a truncated tail while that
checkpoint remains intact.

Default eventual paths are under
`C:\AI_Reality_Check_Private_Data`:
`final_test_runs.sqlite3` and `final_test_runs.head.json`. The disabled API does
not create or access these paths. The production API does not accept ledger-path
overrides; only the isolated test helper accepts temporary ledger locations. Its
override is context-local and never mutates the production path constants, so a
synthetic test in another thread cannot redirect production ledger writes.
SQLite triggers reject ordinary event updates/deletes, and verification checks event
IDs, sequence, hash links, required schema protections, and the head checkpoint.
This is tamper-evident, not tamper-proof. An owner or administrator able to
rewrite the database and checkpoint can replace the whole history. The owner
name and approval fields are local attestations, not digital signatures.
If the database and checkpoint disagree (including after a crash during an
append), verification and further consumption fail closed. There is no
automatic repair or ledger reset: preserve both files and have the owner
reconcile them against a separately retained trusted copy before any future
authorized operation.
Operational ACLs, backup/retention handling, and any separate protection of
the head checkpoint remain unverified and keep the production gate closed.

Snapshot files contain test records and labels in ordinary local files. This
code gates scoring; it does not prevent a person with filesystem access from
reading those files directly. No UI authorization flow is provided yet.
Final-test execution has not been run on genuine AI-specific data and must not
be inferred from synthetic test-helper results.

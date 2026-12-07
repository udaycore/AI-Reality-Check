# Evaluation data governance policy

This policy governs datasets and source material used by AI Reality Check's
evaluation work. It records project decisions and unresolved controls; it is
not legal advice and does not establish permissions that have not been
verified.

## Purpose and use

The currently approved purpose is personal educational work and a resume or
portfolio demonstration. The project may be commercialized in the future, so
new AI-specific evaluation material should be commercially compatible from the
start. A source is not commercially permitted merely because it is publicly
available, has a URL, or is used for education today. Record explicit permission
or an authoritative license that covers the intended use before accepting it.

Whether a particular portfolio or demonstration use is noncommercial can
depend on its context. That question is **pending review**; this policy does not
make a legal determination. A future commercial product requires a separate
rights review before any dataset, evidence text, annotation, or result derived
from restricted material is used or distributed.

## Dataset and source permissions

Review permissions at both levels:

- **Dataset or collection:** identify the release, version, license, attribution
  terms, commercial-use terms, derivative-work rules, and redistribution
  restrictions.
- **Each underlying source:** assess the source passage, article, paper,
  documentation, or report independently. A dataset-level license does not
  automatically grant rights to third-party source passages contained in or
  linked by that dataset.

An original URL is provenance, not permission. Preserve the exact source URL,
access date, creator/source identity, license name and authoritative license
URL, relevant permission evidence, and any transformations. Do not copy or
store source text when its storage or reproduction permission is unknown.
Unresolved, ambiguous, or noncommercial-only permissions do not pass the
AI-specific source gate because commercial compatibility is a project
preference.

Use the [Source Eligibility Checklist](#source-eligibility-checklist) once for
each dataset and for each distinct source whose content is retained. Keep
permission evidence with the restricted governance record, not in a public
repository unless it is itself approved for publication.

## AVeriTeC separation and restrictions

AVeriTeC remains a separate benchmark track, identified as `averitec` and
reported separately from the AI-specific collection. Project records currently
record CC BY-NC 4.0 and attribute the dataset to Schlichtkrull, Guo, and
Vlachos. The [official AVeriTeC dataset page](https://fever.ai/dataset/averitec.html)
links to the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/).
The project manifest is a provenance record, not independent proof that every
third-party passage in the dataset is covered by that license.

AVeriTeC's noncommercial condition must be respected. Do not use its records,
source passages, or derivatives in a commercial product without separately
verified permission. Any public portfolio/demo use involving these materials
must be reviewed for its specific context; that status is pending, not assumed.
Preserve the required creator attribution, license link, and indication of
changes where applicable. The current application adapter supports
classification-only evaluation; it does not grant additional data rights.

Keep AVeriTeC files separate from AI-specific records. Do not commit or
redistribute raw or converted benchmark content unless the applicable rights
have been reviewed and the intended distribution is permitted. Do not repair or
replace original source URLs in a way that obscures their provenance.

## Storage, access, synchronization, and backups

The approved storage location, access list, cloud synchronization status, and
backup arrangement are **pending decisions**. The project workspace is located
under a OneDrive directory; whether its contents synchronize depends on the
user's account and client settings and has not been established by this policy.
Until an appropriate location and access arrangement are approved, do not begin
AI-specific collection or copy additional source passages into the workspace.

Before collection begins, document:

- The approved storage location and whether it is local, cloud-synchronized, or
  shared.
- Who may access raw sources, derived passages, annotations, and evaluation
  outputs, and how access is controlled.
- Whether synchronization or third-party backup is enabled and whether those
  services are permitted for each source.
- How backups are protected, reviewed, and included in retention and deletion
  handling.

Do not assume that a local path, private repository, `.gitignore`, or an
untracked ZIP archive is an access-control mechanism. Review archives before
sharing them; they can contain copies of files that Git ignores. Existing ZIP
archives are outside the scope of this policy and must remain untouched unless
separately authorized.

## Provenance and attribution

For every accepted dataset and source, retain enough provenance to identify
what was used and how it changed:

- Dataset/source name, creator or publisher, version or publication date, and
  original URL.
- Access date, license name, authoritative license URL, and evidence supporting
  the permission decision.
- Stable dataset, document, evidence, claim, and annotation identifiers where
  available; do not replace original IDs or labels without retaining them.
- Content hash for local dataset releases where practical, plus conversion or
  transformation version and a record of modifications.
- Attribution wording, license notice/link, change notice, and any citation
  requested by the source or license.

Keep original labels and provenance distinct from project mappings. A hash
supports file identity; it does not establish lawful acquisition or grant
permission.

## Annotation quality and independent judgments

Follow [`annotation_guide.md`](annotation_guide.md). Each AI-specific example
must receive two independent judgments made without seeing the other
annotator's labels or model output. Preserve both judgments, evidence IDs,
subclaim assignments, and rationales. A third, independent adjudicator resolves
disagreements without overwriting the original judgments.

Record sample size, class counts, raw agreement, Cohen's kappa, and how missing
or undefined agreement cases were handled. These are requirements for future
collection and reporting, not claims that such checks have already been
performed. Schema-valid annotator IDs do not by themselves prove independent
annotation or reviewer qualifications.

Synthetic test fixtures must remain clearly labeled `synthetic_test` and must
not be represented as human annotations, sourced claims, benchmark data, or
evaluation results.

## Retention and deletion

The retention period, deletion triggers, responsible owner, and backup deletion
procedure are **pending decisions**. Set them before collection. The decision
must cover raw source files, copied passages, converted datasets, annotations,
temporary uploads, exports, local/cloud backups, and archives. Define how to
respond to a license change, takedown request, permission withdrawal, or
discovered rights issue. Do not claim data has been deleted until applicable
copies and backups have been handled and verified.

## Git and distribution safeguards

`.gitignore` excludes `data/raw/` and `data/processed/` from ordinary Git
tracking. Keep those protections. Before any Git operation, inspect staged
paths; never use broad staging for a dataset-bearing workspace. Ignoring a path
does not prevent forced staging, copying elsewhere, committing an archive, or
uploading through cloud synchronization. Keep model caches and generated
evaluation outputs out of source control as configured, and inspect every
release archive for restricted material before distribution.

Do not publish raw datasets, source passages, derived annotation records, or
results that expose restricted text unless the rights review permits that
specific distribution. Where publication is allowed, include required
attribution, license links, and change notices.

## Commercial transition review

Before a commercial pilot, deployment, monetization, sponsorship, or other use
primarily intended for commercial advantage, pause use of all evaluation data
until a documented review covers each dataset, source passage, annotation,
model, and output. Confirm the intended use and distribution are permitted,
obtain separate permission where needed, update attribution and user notices,
and record the reviewer and decision. CC BY-NC material must not be carried into
a commercial product based only on its presence in this project.

## Source Eligibility Checklist

Complete one checklist for each dataset and each distinct source whose text or
other protected material will be retained. A blank, unknown, or ambiguous
permission field means **pending**, not approved.

### Review record

| Field | Record |
| --- | --- |
| Dataset / source record ID |  |
| Creator and source identity |  |
| Original source URL |  |
| Access date (YYYY-MM-DD) |  |
| Dataset release/version or source publication date |  |
| License name |  |
| Authoritative license URL |  |
| Evidence of permission (link/reference and location) |  |
| Explicit commercial-use permission | Pending — quote or reference the exact permission; do not infer it |
| Attribution requirements |  |
| Source-text reproduction and storage permission | Pending — specify permitted text, amount, location, and purpose |
| Derivative-work restrictions |  |
| Redistribution restrictions (data, annotations, outputs) |  |
| Personal or sensitive information concerns and handling |  |
| Approval status | Pending / Approved / Rejected |
| Reviewer ID and review date |  |
| Reviewer notes / unresolved questions |  |

### Approval rule

Approve only after identity and provenance are recorded, authoritative terms
have been reviewed, intended commercial-compatible use is explicitly supported,
source-text storage/reproduction is permitted for the planned handling, and
attribution, derivative, redistribution, privacy, storage, and retention
conditions are resolved. Record the supporting evidence and reviewer decision.
If commercial permission or source-text rights are unclear, mark **Pending** and
do not collect or admit the material. If permission is prohibited, mark
**Rejected** unless separate written permission is obtained and recorded.

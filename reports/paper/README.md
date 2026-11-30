# WP11 writing workspace

WP11.1 contains the updated two-page proposal and planning/evidence package.
The **full English IEEE two-column paper is the next phase (WP11.2)**.

- Final proposal: [`../../output/pdf/grast_proposal.pdf`](../../output/pdf/grast_proposal.pdf).
- Editable prose: [`proposal.json`](proposal.json); layout: [`build_proposal.py`](build_proposal.py).
- [`outline.md`](outline.md): 7-page working budget within the required 6-8 pages.
- [`rubric.md`](rubric.md): all nine official criteria, weights and remaining work.
- [`claims.md`](claims.md): 16 scoped claims, supporting evidence and prohibited overclaims.
- [`requirements_sources.md`](requirements_sources.md): confirmed requirements and source precedence.
- [`references.bib`](references.bib): initial primary bibliography.

## Rebuild and audit

Run from the repository root. A Python >=3.11 documentation environment can be
kept separate from the model/training environment:

```text
python -m pip install -r reports/paper/requirements-docs.txt
python reports/paper/build_proposal.py
python scripts/check_paper_evidence.py
```

The audit uses only Python's standard library; it needs no GPU, model, dataset
download, or checkpoint. It checks 55 exact JSON assertions, normalized hashes of
25 source files, the readable matrices, and the nine official rubric weights.
It does **not** rerun experiments or prove narrative conclusions automatically.
Text hashes normalize CRLF to LF; JSON hashes use sorted keys, UTF-8 and compact
separators as specified in `claims.json`.

The proposal builder uses pinned ReportLab/pypdf versions, built-in PDF fonts,
invariant metadata, A4 and two explicitly planned pages. It rejects page overflow
or displaced sections. Render both pages after prose/layout edits and inspect
them visually; text extraction alone cannot establish layout quality. Example
with Poppler installed:

```text
pdftoppm -r 120 -png output/pdf/grast_proposal.pdf artifacts/wp11-1/proposal
```

Create `artifacts/wp11-1` first for the preview PNGs. Previews are local QA output.
The proposal can rebuild with the pinned documentation dependencies; the audit
additionally requires the repository's versioned evidence files. The WP10.4
portable review archive is separate and can reproduce audited result tables/plots
without loading weights; this is not yet WP11's clean-install demo acceptance.

## Delivery state

Proposal and outline are prepared, **not submitted**. No marks are assigned from
the rubric. Author/affiliation and exact IEEE template details remain to be added
to the final paper. The 20-question confidence pilot is a diagnostic fit cohort;
real calibrated/held-out efficacy remains unestablished. Do not fill missing
measurements with predictions or with results from a different checkpoint/cohort.

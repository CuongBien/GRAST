# WP11 writing workspace

The [final eight-page report](../../output/pdf/grast_paper_final.pdf) preserves the original
seven-page IEEE report and appends the dated final development audit. Its separate
[appendix](../../output/pdf/grast_final_addendum.pdf) and
[closure notes](../defense/closure_notes.md) distinguish historical and follow-up cohorts.
Rebuild the final plot/appendix with `python scripts/build_stage1_closure_materials.py`
after installing the document requirements. No model inference is performed.

WP11.1 contains the updated two-page proposal and planning/evidence package.
WP11.2 adds the **7-page English IEEE two-column report**, including references.

- Full report: [`../../output/pdf/grast_paper.pdf`](../../output/pdf/grast_paper.pdf).
- Editable report: [`manuscript.tex`](manuscript.tex), [`paper_metadata.json`](paper_metadata.json).
- [`paper_review.md`](paper_review.md): historical WP11.2 review and all nine rubric criteria.
- [`paper_sources.json`](paper_sources.json): 30 pinned sources and the table/figure map.
- [Final WP11.4 rubric review](../defense/final_rubric.md) and [local handoff](../../docs/wp11_handoff.md).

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
python reports/paper/build_ieee_paper.py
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
without loading weights. WP11.3 subsequently verifies the checkpoint-backed
clean-install demo; see the [demo/reproduction guide](../../docs/wp11_demo.md).

## IEEE report toolchain

The report additionally requires **Tectonic** (tested `0.17.0+20260731`) and
**Poppler** (`pdfinfo`/`pdftoppm` on PATH). IEEEtran 1.8b and standard LaTeX
packages/fonts come from the TeX bundle. The default build uses cached resources;
on a new machine use `python reports/paper/build_ieee_paper.py --allow-download`
to allow missing public TeX resources to be fetched. No document is uploaded.
Matplotlib is pinned separately from the model runtime in `requirements-docs.txt`.

The build produces `output/pdf/grast_paper.pdf` and the local editable source
bundle `dist/grast-wp11-2-paper-source.zip`. Generated inputs/figures and logs go
under `artifacts/wp11-2/build`. Extract the source ZIP and compile
`grast_paper.tex` with Tectonic, or XeLaTeX/BibTeX with IEEEtran installed, to
compile the frozen exports independently of the repository or its model runtime.
The ZIP includes no weights/raw bank/dataset. Regenerating numeric exports from
receipts uses the repository builder. Compiler/font/library versions can change
pagination or PDF bytes; reproduce the recorded toolchain for byte comparisons.

WP11.4 updates the reproduction statement after the installed-wheel CPU check.
Its separate source bundle is `dist/grast-paper-source-20261201.zip`; rebuild with
`python reports/paper/build_ieee_paper.py --stage artifacts/wp11-4/paper --archive dist/grast-paper-source-20261201.zip`.
This preserves the historical WP11.2 source archive.

The builder checks 6-8 pages including references, resolved citations and no
overfull boxes. Render the report for inspection after any layout/prose change:

```text
pdftoppm -r 110 -png output/pdf/grast_paper.pdf artifacts/wp11-2/page
```

## Delivery state

Proposal and full report are prepared, **not submitted**. No marks are assigned
from the rubric. Author/affiliation are confirmed; instructor-specific IEEE
template details remain unspecified. The 20-question confidence pilot is a diagnostic fit cohort;
real calibrated/held-out efficacy remains unestablished. Do not fill missing
measurements with predictions or with results from a different checkpoint/cohort.

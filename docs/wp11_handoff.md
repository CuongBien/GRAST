# GRAST local handoff - 1 December 2026

Author: **Bien Cao Cuong**, Faculty of Information Technology,
Da Nang University of Science and Technology.

The local handoff prepares the proposal, IEEE report, editable slides, defense
answers, runnable demo and reproducible result evidence. It is **not a submission
receipt**, awarded grade, or claim that real calibrated/held-out efficacy has been
established. No new training or benchmark collection is included in this phase.

## Open the deliverables

- `output/pdf/grast_proposal.pdf`: English two-page system proposal.
- `output/pdf/grast_paper.pdf`: English seven-page IEEE two-column report,
  updated with the verified installed-wheel demo/reproduction statement.
- `output/presentations/grast_defense.pptx`: editable 16:9 deck, 12 main slides
  and four backup slides. The user confirmed a **10-minute** presentation.
- `reports/defense/speaker_notes.md`: English script and planned 600-second budget.
- `reports/defense/defense_qa.md`: 30 questions with short answers and evidence.
- `reports/defense/final_rubric.md`: all nine grading criteria, total 100%,
  with current readiness and scientific/presenter limitations.

The deck was built/rendered and structurally validated with Artifact Tool,
including native editable charts/tables and chart workbooks. It was **not opened
or rehearsed in desktop PowerPoint**. The direct live slide service was unavailable;
the local PPTX is the delivered deck. No experimental raw bank was sent to that service.

## Technical dry run

After dependencies are installed and the local kit is present:

```text
grast reproduce --kit dist/grast-wp11-3-demo-repro.zip --sha256 736fc0a0e72d29c367f53a408b6ff2b3a05bc8fbf13e0100666c9064dfa36814
```

The phase-four technical dry run uses the already verified installed CPU wheel
in Python isolated mode outside the source directory. It re-audits ten result
files and five PNGs and runs the real checkpoint twice with seed 42. It does not
perform new GPU profiling, calibrator fitting, threshold selection or held-out
scoring. A wrong demo answer is allowed and remains unscored; do not repeatedly
change prompts to find an apparently successful answer.

For the presentation, reserve the planned minute on slide 11 for showing this
command and its output. If startup is slow, show the saved technical dry-run
receipt/output and explicitly call it recorded. A timing budget is not a claim
that a human completed a timed speaking rehearsal.

## Local archive layout

The handoff builder produces `dist/grast-wp11-local-handoff-20261201.zip` and an
adjacent SHA-256 receipt. The archive includes:

```text
README.md
manifest.json
documents/grast_proposal.pdf
documents/grast_paper.pdf
presentation/grast_defense.pptx
presentation/speaker_notes.md
presentation/defense_qa.md
review/final_rubric.json
review/final_rubric.md
review/wp11_4_validation.json
source/grast-source.zip
source/grast-paper-source.zip
runtime/grast-wp11-3-demo-repro.zip
runtime/grast-wp11-3-demo-repro.receipt.json
```

`source/grast-source.zip` records a specific Git commit; its annotated local tag
is `wp11-local-freeze-20261201`. A later receipt-only commit may record the archive
hash; that does not change the frozen source contents. Inspect the archive
manifest for the exact source commit and file hashes.

The nested runtime ZIP contains **weights and the raw frozen fit-pilot bank**;
the full handoff stays local unless sharing it is explicitly authorized. Code
and the paper alone do not contain those assets. No push, merge to main, public
release, email or actual submission is performed by the freeze script.

To reproduce outside the checkout, extract the runtime kit, install its wheel
with CPU/training dependencies, then use the command above with the kit's new
path. Complete Windows and Linux/macOS command variants and dependency versions
are in `docs/wp11_demo.md` inside the source ZIP. Windows CPU installation is
verified; other host checks are not newly claimed. Dependencies may require a
public download before the offline runtime command can run.

## Before the actual presentation/submission

1. Open the delivered PPTX in the intended presentation application; run the
   speaker's own 10-minute rehearsal and check the projector/window layout.
2. Confirm any lecturer-specific IEEE template, page-count convention and
   submission portal requirements that differ from the provided instructions.
3. Keep the distinction between development gates, historical tests/GSM8K,
   the twenty-question fit pilot and four-question policy timing subset.
4. State the scientific gaps directly: no real calibrator, learned real threshold,
   controlled checkpoint/temperature result or held-out confidence efficacy.
5. Submit only the agreed payload through the instructor's chosen channel.
   The local package does not itself prove submission or grading acceptance.

## Rebuild and verify

Main experimental tables/figures: use the `grast reproduce` command above.
Paper: `python reports/paper/build_ieee_paper.py --archive dist/grast-paper-source-20261201.zip`
with the documented Tectonic/Poppler and Python documentation dependencies.
The presentation JSON and `build_slides.mjs` preserve editable source; rebuilding
requires the supplied Codex Artifact Tool runtime. The delivered PPTX can be
edited without that runtime. Chart workbooks use six decimal places for Excel
portability; full precision remains in the original experimental receipts.

`python scripts/check_handoff.py` audits the local material/evidence package.
The freeze builder requires a clean Git checkout and explicit source commit;
its archive/receipt are local outputs under `dist/`.

# WP11.4 - Defense materials and local freeze

Date: 1 December 2026. Baseline: `930e142` (WP11.3).

## Prepared materials

The English defense deck has 12 main slides, a 600-second speaking plan and four
backup slides. It includes the model/tokenizer, cache correctness, the frozen
confidence-failure pilot, five observed errors, separate online cost results,
the reproducible demo and scientific limitations. Four native charts retain
their workbooks; five slides use native tables. All slides have speaker notes
and source references. Thirty Q&A items support the defense.

The IEEE report remains seven pages. Its reproduction statement now describes
the verified installed-wheel CPU workflow. The two-page proposal is unchanged.
The final rubric maps all nine official criteria (100%) to evidence without
assigning grades. See [defense materials](../reports/defense/README.md),
[final rubric](../reports/defense/final_rubric.md) and [handoff](wp11_handoff.md).

## Verification boundary

The local deck is package/layout validated, imported and rendered. Each of the
16 slides is visually reviewed, and final-file renders are checked against the
reviewed renders. This is not a claim of desktop PowerPoint execution. The live
slide service was unavailable, so the delivered artifact is the local PPTX.

The paper build audits 55 exact evidence assertions and binds 30 source files.
Its seven rendered pages are visually checked. The exported TeX source can be
compiled independently. Paper/result generation does not load model weights.

The real checkpoint technical dry run uses the clean installed CPU wheel in
isolated Python mode. Ten result files and five PNGs match, and two seed-42 demo
runs produce exactly the same token IDs. The demo answer is illustrative and
may be wrong; correctness/confidence remain null. Historical profiling numbers
are re-audited, not remeasured. The ML package fingerprint is unchanged from
WP11.3, where 1,048 tests passed; that full suite is not claimed as newly rerun.

## Local freeze and remaining presenter actions

The reviewable source/material commit is tagged locally as
`wp11-local-freeze-20261201`. A later receipt-only commit records the local
handoff ZIP checksum. The archive includes paper, slides, notes, Q&A, rubric,
source and the existing checksum-pinned runtime kit. Its nested runtime kit
contains weights/raw fit samples and remains local.

No GitHub push, merge to main, public release or actual submission is performed.
The presenter still needs to open the deck in the intended application, rehearse
the ten-minute talk, confirm any lecturer-specific requirements, deliver the
defense and submit through the chosen channel. Real calibrated/held-out efficacy
and controlled checkpoint/temperature contrasts remain unestablished.

Detailed checks are recorded in
`experiments/wp11_4_validation_20261201.json` and the archive receipt in
`experiments/wp11_4_freeze_20261201.json`.

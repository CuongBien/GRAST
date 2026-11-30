# GRAST defense materials

English, 10 minutes confirmed by the presenter. The editable deck has 12 main
slides with a 600-second planned budget, plus four backup slides. This budget
does not assert that a human speaking rehearsal has occurred.

- [PowerPoint](../../output/presentations/grast_defense.pptx)
- [Speaker notes and timings](speaker_notes.md)
- [Thirty defense questions and answers](defense_qa.md)
- [Final official rubric review](final_rubric.md), [machine-readable rubric](final_rubric.json)
- [Slide content and pinned evidence](presentation.json)
- [Handoff guide](../../docs/wp11_handoff.md)

Four charts retain editable native data workbooks; five slides use native tables.
Chart values are rounded to six decimal places for spreadsheet portability;
full precision remains in versioned research receipts. Notes contain citations.
The deck is rendered/imported and package-validated, but has not been opened in
desktop PowerPoint or used for an observed human rehearsal.

## Rebuild

The delivered PPTX is editable without the generator. Rebuilding uses Node.js,
the supplied Codex `@oai/artifact-tool` runtime and the presentation helper tools:

```text
node reports/defense/build_slides.mjs --runtime-modules PATH_TO_NODE_MODULES --skill-dir PATH_TO_PRESENTATIONS_SKILL --python PATH_TO_DOCUMENT_PYTHON
python scripts/check_handoff.py
```

The skill directory must contain `container_tools/artifact_tool_utils.mjs` and
the package/layout validators. The generator writes staging renders and
validation receipts under `artifacts/wp11-4/slides/`, then copies the validated
file to `output/presentations/grast_defense.pptx`. Re-render the final PPTX,
inspect every slide and refresh the local render-comparison evidence after
changing content. The audit also needs the local kit and technical dry-run
evidence; a source-only checkout does not include those assets.

No new model training, calibration, held-out scoring or GPU timing occurs when
building these slides. Scientific acceptance remains partial: the real pilot
is all-wrong, and real calibrated/held-out efficacy remains unestablished.

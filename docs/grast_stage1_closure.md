# GRAST stage 1 - final closure, 7 December 2026

**Experiment collection is closed.** The final declared temperature matrix is complete.
There is no additional training, temperature sweep, benchmark collection or threshold
search required to close this bounded study. More accurate predictions are not a
completion condition. New scientific work requires a separately scoped request.

## Final result

The 46,148,096-parameter contextual selected400 model solves **45/48 (93.75%)**
metadata-selected core prompts with greedy decoding. These are 24 numeric groups with
two operations, reused observed development facts/forms. They are not a fresh held-out
benchmark. Four previously selected offset regressions are reported separately.

The table gives primary correct counts out of 48, **seed 42 / seed 43**. K=1 is a
stochastic draw, distinct from the one shared greedy baseline.

| Temperature | K=1 | K=2 | K=4 | K=8 | K=16 | Coverage@16 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.4 | 45 / 45 | 45 / 45 | 45 / 45 | 45 / 45 | 45 / 45 | 47 / 45 |
| 0.8 | 45 / 45 | 45 / 45 | 46 / 46 | 45 / 46 | 45 / 45 | 47 / 46 |
| 1.2 | 45 / 46 | 45 / 46 | 46 / 46 | 45 / 46 | 45 / 45 | 47 / 48 |

K=4 at temperatures 0.8 and 1.2 yields **46/48 (95.83%) in both seeds**: a small
observed development gain of 2.08 percentage points for roughly four times the generated
tokens. K=16 returns to 45/48 in every setting, despite increased coverage. We retain
all settings; no winning arm is promoted to a held-out result. Repeated facts, forms
and seeds are correlated. No statistical significance or generalization claim is made.

On the four outcome-conditioned regressions, greedy is 0/4. At K=16, correct counts are
0/4 at T=0.4 and 2/4 at T=0.8 or 1.2, in both seeds. Coverage is 3/4 at T=0.4 and
0.8, and 4/4 at T=1.2. These deliberately difficult cases must not be pooled with core
accuracy. For **184 - 180 = 4**, T=0.4 emits the wrong answer **96 in 16/16 draws in
each seed**. Unanimous agreement therefore does not guarantee correctness.

All 4,992 candidates have valid native format and end with EOS. Operation/operand
interpretation is correct in 4,989 draws. Most remaining errors first diverge later
in visible ordering or local subtraction. A final-correct answer can still fail
canonical trace verification; trace matching is not proof of causal reasoning.

## Seven final greedy failures

| Expression | Expected | Greedy | Panel |
| --- | --- | --- | --- |
| 46 - 42 | 4 | -1 | Metadata core |
| 42 - 5 | 37 | 38 | Metadata core |
| 21 - 100 | -79 | -89 | Metadata core |
| 136 - 173 | -37 | -38 | Targeted regression |
| 35 - 143 | -108 | -109 | Targeted regression |
| 184 - 180 | 4 | 96 | Targeted regression |
| 178 - 173 | 5 | 85 | Targeted regression |

Per-temperature/seed answer counts, visible-stage differences and verified trace counts
are in `experiments/context_temperature_analysis_20261207.json`. This is post-decision
analysis; gold answers never enter the replay policy.

## Acceptance and explicit limitations

- Complete frozen grid: **4,992 sampled candidates, 1,560 replay decisions, 52 greedy
  completions and 96 repeat probes**. The nominal full budget is 5,140 completions.
- Tesla T4, FP32, PyTorch 2.11.0+cu130 / CUDA 13.0, Python 3.13.16. One GPU is used.
- All three repeat proofs match token IDs and raw log-probabilities exactly, including
  corresponding merged-bank prefixes. Raw probabilities precede sampling filters.
- Re-scoring and replay verification on local Python 3.11 reproduce the cloud report,
  scored decisions, scored greedy and CSV **byte-for-byte**. An independent post-decision
  oracle checks reference arithmetic, plurality/ties, primary/numeric accuracy, coverage
  and token sums. No local model forward calls or new experiments were used for this audit.
- **65 focused tests pass**. The historical paper audit still passes 55 exact assertions,
  16 claims and 25 source hashes. The full repository test suite was not rerun because
  the model/library implementation is unchanged.
- No real confidence calibrator or learned stopping threshold is fitted to this model;
  calibrated/held-out confidence-stopping efficacy remains **unestablished**. Those
  empirical WP09 goals are not silently marked achieved. The agreed close accepts a
  bounded mixed/negative finding and records this scientific limitation explicitly.
- Prefix tokens are offline cost proxies. Historical online latency/VRAM results in
  the original paper belong to their original checkpoint/cohort, not this new matrix.
- Reserved confidence question/answer payloads remain unopened. The original bank,
  historical paper and WP11 tag are preserved. No grade or submission is claimed.

## Final materials and presentation

- **`output/pdf/grast_paper_final.pdf`**: eight pages; the original seven-page IEEE report
  plus one dated two-column final-results appendix. The original seven page content
  streams are unchanged. All eight pages were rendered; the final appendix was inspected.
- `output/pdf/grast_final_addendum.pdf`: the same final page alone, convenient to show
  during the defense. It includes the final table, accuracy-token plot and stop decision.
- `output/pdf/grast_proposal.pdf`: historical two-page proposal, preserved as a proposal.
- `output/presentations/grast_defense.pptx`: validated historical 12-main/4-backup deck.
  Its measurements remain scoped to the original experiment. Use the new
  `reports/defense/closure_notes.md` and final appendix to explain the follow-up; do not
  describe the entire current project as all-wrong based on that historical bank.
- `reports/defense/defense_qa.md`: historical 30-item Q&A; current-result corrections and
  additional answers are in the closure notes.
- `experiments/grast_stage1_closure_20261207.json`: rubric mapping, scope/limitations,
  verified artifact hashes and remaining human actions. It assigns no marks.

The remaining human actions are to review the final files, rehearse the 10-minute talk,
confirm lecturer-specific format/portal requirements and submit/defend. They do not
require another research run.

The complete private local packet is `dist/grast-stage1-final-20261207.zip`, with an
adjacent checksum receipt. It includes the matching runtime weights/tokenizer/wheel,
raw final banks and references, source snapshot, final documents and presentation notes.
Its local source tag is `grast-stage1-final-20261207`; the old WP11 tag stays unchanged.
The packet is not publicly uploaded and is not a submission receipt.

## Reproduce the final evidence

After installing the matching wheel/dependencies, the local research workspace can run:

```powershell
.venv/Scripts/python.exe scripts/audit_context_temperature_result.py --archive artifacts/context-temperature-pilot-v1/cloud-result-audit-20261207/incoming/grast-context-temperature-full-results.zip --kit dist/context-temperature-pilot-v1/kit --output artifacts/context-temperature-pilot-v1/repeated-final-audit
```

Use a new output directory. This loads stored banks and scoring references; it generates
no tokens. The downloaded ZIP SHA-256 is
`43638b121a4d0d9d4ed0694597e761f5d2b7660e0961d1d157864b69bcd1a983`.
Compact results/audit are in `experiments/context_temperature_completed_20261207.json`
and `experiments/context_temperature_result_audit_20261207.json`.

For the current live model demo, use its explicit assets and full trace budget:

```powershell
uv run --no-sync grast demo --assets configs/demo/context_arithmetic_400.json --prompt "R1 is the sum of 141 and 133. What is R1? Give only the numeric answer." --seed 42 --max-new-tokens 384 --device cuda
```

The prompt is fixed for the technical demonstration, not searched for accuracy. The CLI
accepts no reference answer. The current pinned library/model were exercised in the
earlier 50-completion isolated-wheel smoke and this complete cloud inference run; this
closure audit does not claim an additional live CLI generation or speaking rehearsal.

To rebuild the plot and final appendix, install `reports/paper/requirements-docs.txt`,
then run `python scripts/build_stage1_closure_materials.py`. `--pdf-python` optionally
selects a separate document environment. Outputs need visual review after a rebuild;
rebuilding documents does not reopen experiment collection.

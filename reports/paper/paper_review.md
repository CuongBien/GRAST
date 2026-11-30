# WP11.2 paper review and rubric crosswalk

Prepared 30 November 2026, English, **IEEEtran conference mode**, 10 pt,
US Letter, two columns, **7 pages including references**. Author: **Bien Cao
Cuong**; Faculty of Information Technology, Da Nang University of Science and
Technology, as supplied in chat (faculty spelling normalized). No email or
course/lecturer identity has been invented. This is a review manuscript, not a
submission receipt or instructor approval.

## Rubric coverage in the report

| Official criterion | Weight | Report location | Remaining outside this phase |
| --- | ---: | --- | --- |
| Tokenizer | 10% | III-A; IV-A: deterministic byte BPE, special tokens, artifact reuse, real round trips and token/character ratios | Checkpoint-backed demonstration in WP11.3 |
| Transformer correctness | 10% | III-B/C; Table I: equations, masks, shift, parameter formula, tests and actual training | Demo/clean-install verification |
| KV cache from scratch | 10% | III-C; IV-C; V-C: prefill/decode, offsets, equivalence tolerances, profiling | Demo and final rehearsal |
| Objective evaluation/error analysis | 10% | III-E; V-A/D: coverage/plurality distinction, raw reliability, preset stopping, undefined phi, five failures | Real calibrated efficacy and controlled CP/T contrasts remain scientifically unestablished |
| Scientific-format report | 10% | Full IEEE paper, sections I-VIII, reproducibility statement, 6 tables, 3 figures, 11 references | Confirm any instructor-specific template/reference-page convention; final proof after demo/freeze |
| Presentation | 10% | Paper supplies the technical narrative | Slides and rehearsal in WP11.4 |
| Defense | 10% | VI/VII state claims, alternatives, leakage and measurement limits | Q&A and mock defense in WP11.4 |
| Specialized research direction | 20% | I; III-D/E; V; VI: confidence failure regime and physical cost accounting | Mixed-outcome validation, controlled CP/T and held-out calibrated efficacy are future experiments, not completed results |
| Improvements | 10% | V-C; VI-B: measured cache comparison, physical-cost accounting, separately scoped recovery and stopping costs | Instructor judges credit; no novel stopping algorithm or accuracy-preserving policy benefit is claimed |

Weights total 100%. This table maps evidence; it assigns no marks. The
WP11.1 `rubric.json`/`rubric.md` remain the earlier planning snapshot.

## Numerical and scope review

- All generated tables and narrative macros read versioned JSON receipts. The
  paper builder pins **29 normalized source hashes**, rechecks the existing
  16-claim/55-assertion ledger, recomputes raw ECE from the exported ten reliability
  bins, and independently recomputes the three online savings ratios from means.
- The reliability-bin export is restricted to overall K16, mean-over-seeds scope.
  Its source CSV SHA-256 matches the WP10.4 audited receipt; it contains aggregates,
  no raw candidate text or gold answer list.
- Development 45/48, the harder twenty-question fit pilot, older GSM8K probes,
  synthetic calibration fixtures, forty system clocks, and the four-question
  online policy subset remain separate.
- The paper states that no design stratum met mixed-outcome eligibility; the
  fallback and main collection are diagnostic-only. No model calibrator, learned
  real threshold, controlled CP/T result or held-out confidence efficacy is implied.
- Earlier capability test usage is disclosed. Current confidence threshold and
  evaluation partitions remain unopened; no new label read/inference/training
  is performed by this writing phase.
- Cache is slower at L128/512 and faster at L1024/2048 in the observed workload.
  The 2.65x L2048 comparison is a ratio of medians. Stopping savings are ratios of
  means; physical batch work is charged. Peak allocated memory is not called a
  memory saving, and context capacity is not long-context quality.
- Five selected questions are output audits, not five independent causal failure
  mechanisms. References and extracted literal arithmetic belong to evaluation.

## Build and visual review

The builder rejects page counts outside 6-8, undefined citations/references, and
overfull boxes. The final PDF is rendered page by page for visual inspection;
all seven pages must be checked after the last layout edit. Standard IEEEtran
fonts, margins, two-column flow, numerical captions and bibliography are retained;
font sizes/margins are not reduced to meet the page limit. An editable LaTeX source
ZIP is generated locally for independent compilation.

See `experiments/wp11_2_validation_20261130.json` for actual validation results,
file hashes and source-archive verification. Demo/README acceptance, slides,
defense and final release are WP11.3-WP11.4, not completed by this report.

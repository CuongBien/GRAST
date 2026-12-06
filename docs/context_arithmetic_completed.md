# Contextual arithmetic v1: completed result review

Follow-up: the [development sample-bank pilot](context_sample_bank_pilot.md) preserves
this checkpoint and result, adds multi-seed sampling/replay, and separates missing
coverage from plurality-selection failures. It does not replace this audit or the
original confidence evaluation.

The selected checkpoint improves the same 576-question development panel from
**406/576 (70.49%) to 533/576 (92.53%)**, and passes the predeclared main
development screen. The five previously persistent arithmetic failures are now
correct under all 12 panel forms. Casing and right-first role interpretation also
improve substantially. However, offset arithmetic regresses from **119/128 to
115/128**, concentrated in subtraction. Passing the main screen does not remove
that regression or establish confidence-stopping efficacy.

These are explicitly **reused observed development fact groups**, with a changed
wording mixture and 384-token generation budget. Compare source and selected
within this run; do not compare overall percentages directly with the previous
864-question result. All panel forms are promoted training forms, while their
numeric groups remain excluded from optimization. The
[original handoff](context_arithmetic.md) and protocol remain unchanged.

## Training and earliest-best checkpoint

| Item | Verified result |
| --- | --- |
| Model | 46,148,096 parameters; unchanged architecture and BPE |
| Warm start | Operator-binding selected-1,600 (`e04a593f...`) |
| Runtime | Kaggle; one Tesla T4 / cuda:0; FP16 training |
| Successful updates / AMP skips | 2,000 / 0 |
| Full-run optimized target tokens | 14,379,614 |
| Addition / subtraction targets | 7,164,063 / 7,215,551 |
| Recorded run wall time | 72 min 2.71 sec, including validation and gates |
| Validation loss, step 0 -> 2,000 | 3.143377 -> 0.00013027 |
| Mean training loss, last 100 updates | 0.00004115 |
| Exported selected checkpoint | **Step 400** |
| Validation loss at selected step | 0.00017458 |
| Optimized targets through selected step 400 | 2,881,930 |

The environment lists two T4s, but the runner uses one. Cloud versions are
PyTorch 2.11.0+cu130, CUDA 13.0 and Python 3.13.16. The run reports no resume
source. All 2,000 consumed windows are available for independent reconstruction.
The exported selected weights do not include a complete optimizer checkpoint.

| Selection step | Correct / 192 | Canonical verified / 192 | Minimum accuracy across regimes/forms |
| --- | ---: | ---: | ---: |
| 0 | 146 | 133 | 25.00% |
| **400** | **192** | **192** | **100.00%** |
| 800 | 175 | 175 | 50.00% |
| 1,200 | 188 | 188 | 75.00% |
| 1,600 | 192 | 192 | 100.00% |
| 2,000 | 192 | 192 | 100.00% |

Steps 400, 1,600 and 2,000 tie on all components of the frozen rank: minimum final
accuracy, macro final and macro canonical verified accuracy. The predeclared
earliest-tie rule therefore selects **400**. Gate outcomes did not choose this
checkpoint. The selected model reflects the training prefix through 400; the
full-run token/time totals describe the entire scheduled experiment. This export
does not establish how the later tied checkpoints would perform on the gates.

Teacher-forced loss sees gold interpretation, decomposition and earlier states.
Low loss and perfect selection performance do not establish perfect free-generation
generalization. Capability evidence is the generated output on the excluded
development facts below.

## Source and selected on identical questions/settings

| Evaluation | Source | Selected step 400 |
| --- | ---: | ---: |
| Main final / 576 | 406 (70.49%) | **533 (92.53%)** |
| Main canonical verified / 576 | 332 (57.64%) | **526 (91.32%)** |
| Addition final / 288 | 223 (77.43%) | **287 (99.65%)** |
| Subtraction final / 288 | 183 (63.54%) | **246 (85.42%)** |
| Right-first hand-value sentence, final / 48 | 14 (29.17%) | **42 (87.50%)** |
| Lowercase operand fields, final / 96 | 54 (56.25%) | **90 (93.75%)** |
| Uppercase operand fields, final / 96 | 86 (89.58%) | **90 (93.75%)** |
| Offset final and verified / 128 | 119 (92.97%) | **115 (89.84%)** |
| Offset addition / 64 | 59 (92.19%) | **64 (100.00%)** |
| Offset subtraction / 64 | 60 (93.75%) | **51 (79.69%)** |

The main-panel net gain is 127 answers, or 22.05 percentage points. All 12 regimes
and all 12 main forms pass the frozen final >= 0.50 / canonical verified >= 0.40
requirements. The lowest regime final accuracy is 36/48 (75%); the lowest form
final accuracy is 42/48 (87.5%). Offset retention was not a screen condition in the
predeclared protocol, so its decline is reported separately rather than changing
the screen retrospectively.

Primary correctness and canonical verification accept both source-era correct
one-line/column bodies and the new contextual body. The source is not penalized
for lacking the new decomposition. Selected canonical traces use the new body;
old-format correctness remains a valid comparison baseline.

## Previously persistent failures and remaining scope

Each of the following five development expressions is now correct in all 12
current main forms, **60/60 context trials**. They are five expressions, not sixty
independent facts, and their numeric groups remain excluded from training.

| Expression | Reference | Former persistent final | Selected final / forms |
| --- | ---: | ---: | --- |
| 30 - 29 | 1 | -9 | 1, 12/12 |
| 83 - 180 | -97 | -107 | -97, 12/12 |
| 131 - 41 | 90 | 100 | 90, 12/12 |
| 152 + 38 | 190 | 200 | 190, 12/12 |
| 199 + 13 | 212 | 312 | 212, 12/12 |

Correct interpretation reaches **574/576** overall, including 46/48 right-first
hand-value sentences. The remaining errors are not erased by that high rate.
There are still 43 wrong main finals, plus 13 wrong offset answers, and seven
correct main finals fail strict canonical trace verification.

The result supports this combined curriculum as a development improvement. It
does not isolate digit decomposition, state order, oversampling or wording
augmentation as the sole cause: extra training and longer targets change together,
and there is no matched-compute single-factor control. Each main operand band
contains only four unordered gate facts, selection contains two, and repeated
wordings/operators/views share facts. No population-level language-generalization
or GSM8K claim follows from these percentages.

The next research step is a separately frozen feasibility/sample-bank pilot for
this checkpoint, with residual subtraction and offset errors retained in the
analysis. Confidence thresholds must still use the declared validation scope;
this main development gate does not become a threshold-selection set or a new
blind test. The reserved confidence payloads and original frozen bank are untouched.

## Error and regression analysis

On the main panel, **154 answers become correct and 27 regress**; 379 remain
correct and 16 remain wrong. All 27 regressions are subtraction. On offset probes,
eight answers become correct and 12 regress: addition contributes five gains and
no regressions; subtraction contributes three gains and 12 regressions. Thus the
net offset loss of four answers understates the number of individual regressions.

Casing consistency improves beyond matching aggregate rates. All **96/96**
uppercase/lowercase question pairs produce identical generated token sequences;
both have correct interpretation in 96/96 and correct finals in 90/96. The source
has identical outputs in only 59/96 pairs. Consistent outputs can still be wrong,
so the six shared incorrect pairs are not counted as successful arithmetic.

The 43 wrong main finals have 29 parsed equation-arithmetic errors, five changed
operand-value cases and nine unparsed R1 equations. Reference-aligned comparison
of the new contextual bodies finds first visible differences at A-digit
decomposition (4), magnitude comparison `Order` (22), sorted H/L digits (3),
units raw calculation `U0` (9) and tens raw calculation `T0` (12). Those 50 trace
differences include the seven correct-but-noncanonical finals. They locate visible
output differences, not hidden internal causal mechanisms.

Seven complete source/selected comparisons are curated in
`experiments/context_arithmetic_analysis_20261206.json`, including:

| Scope | Expression | Reference | Selected final | First visible difference |
| --- | --- | ---: | ---: | --- |
| Main | 46 - 42 | 4 | 96 | Order |
| Main | 42 - 5 | 37 | 38 | U0 |
| Main | 2 - 20 | -18 | -1 | A digits |
| Main | 21 - 100 | -79 | -89 | T0 |
| Offset regression | 36 - 54 | -18 | -19 | U0 |
| Offset regression | 136 - 173 | -37 | -38 | U0 |
| Correct final, unverified trace | 141 - 133 | 8 | 8 | Order |

The last example illustrates why final accuracy and canonical intermediate-state
verification remain separate. The offset regressions remain part of the result;
they are not removed from the panel or used to select another tied checkpoint.

## Verification, assets and reproduction

The independent audit binds the archive, selected/source weights, matching BPE,
dataset, kit, recipe and implementation fingerprint. All **2,560 archived outputs**
are rescored and their input hashes checked against native raw-question prefixes.
All 2,000 consumed windows are reconstructed for both operator target-token counts
and whole/stress/atomic/balance slot counts; totals agree with history.

The replay protocol was frozen as `a9e6252`; a prepared-path default was corrected
in `ee78cbf` before any local inference. The actual audit uses `data-frozen`
explicitly. **192/192** regenerated token sequences match across cloud T4 / PyTorch
2.11 and local RTX 4060 Laptop / PyTorch 2.9.1+cu128 under greedy FP32:
selected selection 48, gate 56 and offsets 16; source gate 56 and offsets 16.
The gate subset covers all 12 regimes and 12 forms. This is a frozen subset of
original eight-row batches, not full regeneration of every archived output.

All **49 focused audit/analysis tests pass**. Ruff and formatting pass. The training,
model and inference implementation remains unchanged; the preceding 1,204-test
handoff result is not claimed as rerun. Only selected weights were downloaded,
so complete cloud optimizer-state resume is not newly verified here.

Assets are organized under
`artifacts/checkpoints/context-arithmetic-2000-selected-400`: selected weights,
matching tokenizer, original summary and `evidence/audit/`. Selected model SHA256:
`0bbddc083d908581b1dde6034000d518c133f4a4933d4f80f008b71d877b3e29`.
The explicit demo manifest is `configs/demo/context_arithmetic_400.json`; use
a maximum of 384 new tokens for complete traces. Old demo manifests are preserved.

```text
python -u scripts/audit_context_arithmetic_result.py --archive artifacts/checkpoints/context-arithmetic-2000-selected-400/evidence/context-arithmetic-summary.zip --model artifacts/checkpoints/context-arithmetic-2000-selected-400/selected_model.pt --prepared artifacts/context-arithmetic-v1/data-frozen --output artifacts/context-arithmetic-v1/repeated-result-audit --regenerate --replay-plan experiments/context_arithmetic_replay_protocol_20261206.json
python scripts/analyze_context_arithmetic_result.py --audit-root artifacts/checkpoints/context-arithmetic-2000-selected-400/evidence/audit --prepared artifacts/context-arithmetic-v1/data-frozen --output artifacts/context-arithmetic-v1/repeated-result-analysis.json
```

Omit `--replay-plan` for full source/selected gate and selected-selection
regeneration. Omit `--regenerate` for the complete offline audit only. Use the
pinned package/kit for strict historical hashes.

Receipts: `experiments/context_arithmetic_completed_20261206.json`,
`experiments/context_arithmetic_analysis_20261206.json` and
`experiments/context_arithmetic_result_validation_20261206.json`.
No new training, threshold fitting, reserved-cohort evaluation, old-bank/paper
rewrite, cloud job, GitHub push or merge is performed in this result review.

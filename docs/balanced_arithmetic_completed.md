# Balanced Arithmetic v1: completed result review

The new stage improves its fresh development gate from **126/384 (32.81%) to
210/384 (54.69%)**, and paired arithmetic probes from **78/128 (60.94%) to
105/128 (82.03%)**. It learns the trained question forms well, including the
first-number/second-number form that previously failed. However, genuinely held-out
wording remains weak: **39/192 (20.31%)**, versus 37/192 for the source. The joint
development screen fails. The remaining problem includes binding the requested
operation to a new prompt format, rather than arithmetic alone.

This is a new cohort. Its percentages must not be compared directly with 69.17%
on the previous 480-question gate. Source and selected results below use the same
new questions and frozen settings. The
[training protocol](balanced_arithmetic.md) remains unchanged.

## Training and checkpoint selection

| Item | Verified result |
| --- | --- |
| Model | 46,148,096 parameters; unchanged architecture and BPE |
| Source | Digit-selected step 2,000 (`cce2f175...`) |
| Runtime | Kaggle; one Tesla T4 / cuda:0; FP16 training |
| Successful updates / AMP skips | 2,000 / 0 |
| Full-run optimized target tokens | 7,862,732 |
| Addition / subtraction target tokens | 4,188,425 / 3,674,307 |
| Full-run addition token share | Approximately 53.27% |
| Run wall time | 37 min 11.08 sec, including validation and final gates |
| Validation target-token loss, step 0 -> 2,000 | 1.438087 -> 0.0007364 |
| Validation loss at selected step 800 | 0.0013770 |
| Target tokens optimized through selected step 800 | 3,143,233 |
| Mean train loss, last 100 updates | 0.00001438 |
| Exported selected checkpoint | **Step 800**, chosen on selection only |

The runtime lists two available T4s; only cuda:0 is used. PyTorch is 2.11.0+cu130,
CUDA 13.0 and Python 3.13.16. The final run reports no resume source. The downloaded
export is the selected model, not the final step-2,000 optimizer checkpoint.

| Selection update | Correct / 96 | Minimum accuracy across regimes/forms |
| --- | ---: | ---: |
| 0 | 46 | 12.5% |
| 400 | 73 | 0.0% |
| **800** | **90** | **75.0%** |
| 1,200 | 89 | 37.5% |
| 1,600 | 88 | 25.0% |
| 2,000 | 91 | 62.5% |

The predeclared rank prioritizes minimum accuracy, then macro final and macro
verified accuracy, with the earliest tie. Step 800 therefore wins over step 2,000,
despite step 2,000 having one more correct selection answer. Gate outcomes did not
select step 800. The selected model reflects the training prefix through step 800;
the full-run token and wall-time totals above describe the entire scheduled run.
The exported summary does not establish how final step-2,000 weights would score
on the gates, and no alternative is chosen after seeing them.

## Capability on the new gates

| Evaluation | Source | Selected step 800 |
| --- | ---: | ---: |
| Main gate, final correct / 384 | 126 (32.81%) | **210 (54.69%)** |
| Main gate, canonical verified / 384 | 123 | **198** |
| Addition, final correct / 192 | 41 (21.35%) | **91 (47.40%)** |
| Subtraction, final correct / 192 | 85 (44.27%) | **119 (61.98%)** |
| Paired arithmetic, final correct / 128 | 78 (60.94%) | **105 (82.03%)** |
| Paired arithmetic, verified / 128 | 78 | **105** |
| Paired addition, correct / 64 | 31 | **54** |
| Paired subtraction, correct / 64 | 47 | **51** |

The main-gate gain is 84 answers (+21.875 percentage points). Paired probes improve
by 27 answers (+21.09 points). The paired prompts use the familiar R1 wording;
they demonstrate structured arithmetic transfer, not unrestricted language reasoning.

| Question form | Source correct / 96 | Selected correct / 96 | Selected verified / 96 |
| --- | ---: | ---: | ---: |
| R1, trained | 67 | **86** | 86 |
| First/second, trained | 22 | **85** | 85 |
| Ordered pair, held out | 2 | **15** | 3 |
| Left/right operands + operation name, held out | **35** | 24 | 24 |

The two trained forms improve from 89/192 (46.35%) to **171/192 (89.06%)**. The
held-out forms improve only from 37/192 (19.27%) to **39/192 (20.31%)**. First/second
is deliberately trained in this stage and cannot be called unseen generalization.
Repeated forms and operators share fact groups; these rows are not independent
replications, and only one seed is available.

| Operation and wording scope | Source correct / 96 | Selected correct / 96 |
| --- | ---: | ---: |
| Addition, trained forms | 39 | **80 (83.33%)** |
| Subtraction, trained forms | 50 | **91 (94.79%)** |
| Addition, held-out forms | 2 | 11 |
| Subtraction, held-out forms | **35** | 28 |

With R1 alone, addition improves from 22/48 to 40/48 and subtraction is retained
at 45/48 -> 46/48. The largest wording gain is trained first/second subtraction,
5/48 -> 45/48. Thus the stage learns useful arithmetic and the newly taught form,
while transfer to different layouts remains incomplete.

## What still fails

In the held-out left/right-operand form, **all 48 addition questions produce a
subtraction-style trace**. For example:

```text
Question: Left operand: 30; right operand: 3; operation: addition. What is the result?
Reference: 33
Generated: ... B1 = 1; U = 10 - 3 - 0 = 7. ... R1 = 30 - 3 = 27.
Final: 27
```

Addition accuracy for this form is 0/48 for both source and selected. Subtraction
falls from 35/48 to 24/48. The word "addition" occurs in atomic training prompts;
the finding is not that the model never encountered that word. It fails to bind
the operation cue in this new whole-question format. This is visible output
evidence, not proof of a specific attention or internal causal mechanism.

The four forms contain the same ordered expressions, allowing a paired contrast:
40 of 48 addition expressions are correct as R1 questions, but **all 40 become
wrong** in the held-out operation-name form. For subtraction, 46/48 are correct
as R1, but 42 of those become wrong in ordered-pair wording and 22 become wrong
in operation-name wording. This holds the numbers and mathematical operation
fixed; the difference is not simply a harder numerical cohort.

Some ordered-pair outputs compute useful column values but corrupt the final R1
equation. One example asks for 15 + 53, generates correct columns and final 68,
but writes `R1 = 3 + 53 = 68.` Another computes 30 - 3 = 27 in the columns but
renders `R1 = ; 30 = 27.` The primary metric credits a correct native final;
canonical verification rejects the malformed or incorrect trace. These cases explain
the 12-answer gap between 210 final-correct and 198 verified answers. Unverified
does not universally imply mathematical invalidity: canonical trace checking is
conservative, and the analysis explicitly allows commuted addition operands.

Residual arithmetic/operand errors also occur in trained forms. The full
posthoc analysis separates unparsed R1, changed operator, changed operand values,
visible arithmetic error and final/frame error. A correct equation for the wrong
operation is not counted as answering the question correctly.

Among the 174 wrong final answers, 55 have a changed R1 operator, 56 have changed
operand values and 19 have no parsable R1 equation. The remaining 44 preserve the
question's operator/values but make a visible arithmetic error. These are
mutually exclusive categories of the first inspected R1 mismatch. They describe
generated expressions, not an internal causal decomposition; an unparsed R1 alone
does not prove that earlier column computations failed.

## Frozen screen

Each regime below has 32 questions: eight fact groups x four forms.

| Regime | Selected correct / 32 | Selected verified / 32 |
| --- | ---: | ---: |
| small-small add | **15** | 14 |
| small-small sub | 23 | 22 |
| small-medium add | 18 | 15 |
| small-medium sub | 21 | 20 |
| small-three add | **15** | 13 |
| small-three sub | 17 | 17 |
| medium-medium add | 16 | 14 |
| medium-medium sub | 22 | 22 |
| medium-three add | **9** | 9 |
| medium-three sub | 16 | 16 |
| three-three add | 18 | 16 |
| three-three sub | 20 | 20 |

The frozen regime requirement is final >= 50% and verified >= 40% for every
regime. Small-small, small-three and medium-three addition miss the final criterion.
Both held-out wording forms also fail their predeclared screen. Therefore
`per_regime_screen_passed`, `heldout_wording_screen_passed` and `joint_screen_passed`
are all false. No threshold, budget or checkpoint is changed to reverse that result.

## Verification and artifacts

- Archive safety/CRC, package/data/recipe/source identities and selected weight
  SHA/digest pass. The frozen rank independently selects step 800.
- All **1,600 archived predictions** are rescored: six x 96 selection, two x 384
  main-gate and two x 128 paired-probe outputs. Counts and floating aggregates match.
- Local RTX 4060 Laptop FP32 inference reproduces **1,120/1,120 complete token
  sequences exactly**: selected 96 + 384 + 128, source 384 + 128.
- All **2,000 consumed windows** reconstruct the reported addition/subtraction
  token counts from the prepared labels and logged indices. Their totals match
  checkpoint-owned history and optimized-token counters.
- The visible-output analysis regenerates byte-for-byte and includes six curated
  cases plus matched wording contrasts for identical ordered expressions.
- **35 focused tests pass** (26 auditor and nine analysis checks). Ruff and formatting
  pass. Training/model implementation is unchanged; the earlier 1,131-test handoff
  result is not claimed as newly rerun.
- Source model, training kits and WP11 handoff retain their original hashes.

Selected model SHA256:
`89694332684f5d273e1a64346f1e732aff1554d13749b59e7731d466f96c7add`.
Model, matching tokenizer, original summary and audit are organized under
`artifacts/checkpoints/balanced-arithmetic-2000-selected-800`.
Only selected weights and summary were supplied; complete cloud optimizer-state
resume is not newly verified. The explicit demo manifest is
`configs/demo/balanced_arithmetic_800.json`; use `--max-new-tokens 256` for the traces.

Reproduce the audit into a new directory:

```text
python -u scripts/audit_balanced_arithmetic_result.py --archive artifacts/checkpoints/balanced-arithmetic-2000-selected-800/evidence/balanced-arithmetic-summary.zip --model artifacts/checkpoints/balanced-arithmetic-2000-selected-800/selected_model.pt --output artifacts/balanced-arithmetic-v1/repeated-result-audit --regenerate
```

Reproduce the posthoc visible-output analysis from the completed audit:

```text
python scripts/analyze_balanced_arithmetic_result.py --audit-root artifacts/checkpoints/balanced-arithmetic-2000-selected-800/evidence/audit --prepared artifacts/balanced-arithmetic-v1/data-final --output artifacts/balanced-arithmetic-v1/repeated-output-analysis.json --review-date 2026-12-04
```

Receipts: `experiments/balanced_arithmetic_completed_20261204.json` and
`experiments/balanced_arithmetic_analysis_20261204.json`.

The next diagnostic/training design should target operation binding and expression
rendering across prompt layouts, while retaining arithmetic. Teaching these now
observed held-out forms would make them training forms; a new claim of generalization
would need new facts/forms and a separately frozen protocol. No additional training,
confidence calibration, reserved-cohort evaluation, paper/bank rewrite, cloud job,
GitHub push or merge is performed during this review.

The subsequent [controlled prompt-binding diagnosis](prompt_binding_diagnosis.md)
tests equivalent questions on this unchanged checkpoint and prepares explicit
operator/operand-role target examples. Its development findings are separate from
the frozen gate results above.

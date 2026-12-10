# Digit subtraction v1: completed result review

This records the digit-only review of 3 December. The subsequent
[matched-control comparison](digit_subtraction_matched_control.md) now reports
both arms and their different target-token budgets; this historical review and
its original receipt are preserved.

The digit-supervised stage improves the old development gate from **278/480
(57.92%) to 332/480 (69.17%)**. The fresh structured subtraction probes improve
from **61/128 (47.66%) to 123/128 (96.09%)**. The per-regime screen still fails:
medium-three addition falls to 11/40. Unseen wording also regresses. This is useful
progress on structured subtraction, with remaining retention and wording problems.

These results belong to the new development experiment. They do not replace the
original selected900 confidence bank, its 0/960 result, or the WP11 frozen report.
The [frozen training protocol](digit_subtraction.md) and
`experiments/digit_subtraction_protocol_20261202.json` describe the design.

## Training and lineage

| Item | Verified result |
| --- | --- |
| Parameters | 46,148,096; architecture and tokenizer unchanged |
| Initialization | Arithmetic-repair selected step 2,000; fresh optimizer/RNG |
| Platform / active device | Kaggle / cuda:0, one Tesla T4 used |
| Training precision | FP16; evaluation FP32 |
| Successful updates / AMP skips | 2,000 / 0 |
| Optimized target tokens | 4,533,104 |
| Run wall time | 24 min 53.70 sec, including evaluation and final gates |
| Validation target-token loss | 6.212083 -> 0.012469 |
| Mean train loss, last 100 updates | 0.00003246 |
| Selected checkpoint | Step 2,000, chosen on selection only |
| Selection accuracy | 55/96 -> 78/96 (57.29% -> 81.25%) |

The environment lists two available T4s, but the runner/model uses only cuda:0;
this was not distributed two-GPU training. Runtime: PyTorch 2.11.0+cu130.
The final run reports no resume source. Only selected weights and summary were
downloaded; no complete optimizer checkpoint was supplied for a cloud-resume audit.

Selected model SHA256:
`cce2f17510b7712c24f69d75769c5849d91bd0c75fcb15b0eecc9dfe451d9e47`.
Weight-content digest:
`3007813edf63d6211a6228e9d9b78980b255a660f5abca3527795185a0b605b2`.

Files are organized under
`artifacts/checkpoints/digit-subtraction-2000-selected-2000`: `selected_model.pt`,
the matching `tokenizer`, and original summary plus audit outputs under `evidence`.

## Old development gate

All rows below have 40 questions. They include repeated wordings of shared facts,
so question counts must not be treated as independent experimental replicates.

| Regime | Source correct | New correct | New verified |
| --- | ---: | ---: | ---: |
| small-small add | 26 | 22 | 22 |
| small-small sub | 22 | 25 | 25 |
| small-medium add | 32 | 38 | 38 |
| small-medium sub | 19 | 32 | 32 |
| small-three add | 27 | 26 | 26 |
| small-three sub | 24 | 25 | 25 |
| medium-medium add | 39 | 38 | 38 |
| medium-medium sub | 32 | 26 | 23 |
| medium-three add | 26 | **11** | 11 |
| medium-three sub | 0 | **23** | 23 |
| three-three add | 30 | 34 | 34 |
| three-three sub | 1 | **32** | 30 |
| Total | **278/480** | **332/480** | **327/480** |

Subtraction improves from 98/240 (40.83%) to 163/240 (67.92%); addition changes
from 180/240 (75.00%) to 169/240 (70.42%). On matched question IDs, 105 become
correct and 51 regress, while 227 remain correct and 97 remain wrong.
The net gain is 54 questions, or 11.25 percentage points.

The frozen screen requires final accuracy >= 50% and verified accuracy >= 40%
in every regime. Medium-three addition reaches 27.5% for both, so the screen fails.
Selection's worst-regime score of 50% does not establish performance on the larger
gate. Neither the checkpoint nor the budget is changed after observing the gate.

## Wording and paired-offset generalization

| Gate wording | Source correct / 96 | New correct / 96 |
| --- | ---: | ---: |
| R1 | 61 | 75 |
| Symbolic | 62 | 73 |
| Compute | 58 | 76 |
| Instruction | 58 | 77 |
| Previously unseen wording | **39** | **31** |

The familiar forms improve collectively from 239/384 to 301/384. On unseen
wording, subtraction falls from 11/48 to 5/48, while addition falls from 28/48
to 26/48. Thus the new procedure does not transfer reliably to arbitrary phrasing.
This is one fixed wording condition, not a general paraphrase benchmark.

The fresh gate contains 32 base pairs, each tested in four views. All use the
familiar R1 wording; they measure structured arithmetic transfer, not GSM8K or
unrestricted language reasoning.

| View | Source correct / 32 | New correct / 32 |
| --- | ---: | ---: |
| `(a,b)` | 26 | 31 |
| `(a+100,b+100)` | 16 | 31 |
| `(a+100,b)` | 11 | 30 |
| `(a,b+100)` | 8 | 31 |

Total: 61/128 -> 123/128 correct, with 122/128 new canonical-verified responses.
Cases where the base answer is correct but adding 100 to both operands makes it
wrong decrease from 13/32 to 0/32. Equal predicted answers for those two views
increase from 15/32 to 31/32; agreement alone does not imply correctness.
The four views share a base pair and must not be treated as independent replications.

## Remaining visible errors

The full seven-case snapshot is `experiments/digit_subtraction_cases_20261203.json`.
It contains six failure examples and one improvement, all from development outputs.

| Case | Reference | Observed new output |
| --- | --- | --- |
| Addition regression | 86 + 165 = 251 | 241; the source answered 251 |
| Unseen subtraction wording | 195 - 157 = 38 | Malformed arithmetic narrative and final 0 |
| Correct columns, wrong final equation | 24 - 15 = 9 | Columns and `V=9` are right; R1/final say 8 |
| Correct final, wrong trace | 46 - 84 = -38 | Final -38, but R1 changes operands to `4 - 45` |
| Residual tens borrow failure | 166 - 76 = 90 | No tens borrow; recomposes 100 |
| Residual final rendering failure | 79 - 89 = -10 | Columns and `V=10` are right; final becomes -1 |
| Structured subtraction improvement | 197 - 45 = 152 | Correct complete column trace and final; source said 172 |

On the old gate's 240 subtraction outputs, 217 have a recognizable column header.
Reference-aligned first visible mismatches are: sign/order 25, units 6, tens 9,
final equation 19; 158 have every inspected field correct. Another 23 have no
recognizable column header. These are visible-output diagnostics and do not prove
the model's internal algorithm or a causal failure mechanism.

On the fresh 128 probes, the first mismatches are tens 3, final equation 2 and
sign/order 1; 122 match all inspected fields. A correct final can coexist with a
wrong intermediate trace, explaining 123 final-correct versus 122 verified.

Teacher-forced top-1 accuracy reaches 100% for the five inspected selection state
fields. That conditions on the correct preceding trace and covers known selection
questions; it does not override the lower free-generation accuracy. Likewise,
near-zero target-token loss is dominated by predictable trace syntax and gold
prefix conditioning. It is not a substitute for exact-answer evaluation.

## Verification and reuse

- Archive safety/CRC, source lineage, selected weight SHA/digest, data manifest,
  training counters, recipe, selection schedule and earliest winning checkpoint pass.
- All **1,792 archived predictions** are independently rescored: six x 96
  selection outputs, two x 480 old-gate outputs and two x 128 offset outputs.
- Local FP32 inference on an RTX 4060 Laptop reproduces **1,312/1,312 complete
  token sequences exactly**: selected 96 + 480 + 128, source 480 + 128.
- One floating macro aggregate differs by about 1.1e-16; tolerance is 1e-12
  only for floating aggregation. All counts, flags and generated token sequences match.
- Source weights, both training kits and the WP11 handoff retain their original hashes.
- Aggregate receipt: `experiments/digit_subtraction_completed_20261203.json`.

Full cloud optimizer/scheduler/scaler/RNG/cursor continuation is not verified
from a selected-model export. No new model training took place during this review.

The unchanged package fingerprint is
`b52e3cea9629525a7914f6bcac07a5d4131a2470e7f9e4bb195c34267ed61b54`.
The received loss plot was visually inspected. Nineteen focused tests passed
(10 new auditor checks plus nine existing auditor checks); the earlier 1,094-test
training-handoff result is not claimed as rerun during this artifact review.

Use the new explicit demo manifest with enough output budget for column traces:

```text
uv run --no-sync grast demo --assets configs/demo/digit_subtraction_2000.json --device cuda --max-new-tokens 256 --prompt "R1 is the difference of 197 and 45. What is R1? Give only the numeric answer."
```

The original demo default is unchanged; its 64-token budget can truncate the new
longer trace. The new manifest is opt-in and does not replace the frozen demo.

Repeat the complete audit into a new output directory:

```text
python -u scripts/audit_digit_subtraction_result.py --archive artifacts/checkpoints/digit-subtraction-2000-selected-2000/evidence/digit-digit-summary.zip --model artifacts/checkpoints/digit-subtraction-2000-selected-2000/selected_model.pt --output artifacts/digit-subtraction-v1/repeated-audit --regenerate
```

The next useful comparison is the already prepared matched `control` arm with
the same source, questions, atomic cells and fixed 2,000 updates. That distinguishes
column supervision from additional SFT plus shared atomic training, although equal
updates still do not imply equal token/compute budgets. No control result has been
supplied, so that attribution remains unresolved.

Any further curriculum change should be a separately frozen retention/wording
experiment with new evaluation facts. The now-observed gates remain development
data. No training extension, confidence fitting, reserved-cohort evaluation,
paper rewrite, cloud job, GitHub push or merge is performed in this review.

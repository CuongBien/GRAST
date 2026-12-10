# Matched control: completed comparison

The column-supervised digit arm outperforms the one-line control on the shared
development arithmetic tasks. Both run 2,000 updates from the same source, with
the same whole questions and atomic cells. However, the digit arm learns **2.65x
as many target tokens**, so this establishes an update-matched comparison rather
than an equal-token or equal-compute advantage. Addition retention and unseen
wording remain weaker for the digit arm. Neither arm passes the full regime screen.

## Main results

Final correctness requires a correct normalized answer and valid native output
format. Verified correctness additionally requires a canonical correct trace.

| Development evaluation | Source | Control | Digit |
| --- | ---: | ---: | ---: |
| Old gate, correct / 480 | 278 (57.92%) | 278 (57.92%) | **332 (69.17%)** |
| Old gate, verified / 480 | 277 | 276 | **327** |
| Fresh offset gate, correct / 128 | 61 (47.66%) | 59 (46.09%) | **123 (96.09%)** |
| Fresh offset gate, verified / 128 | 61 | 59 | **122** |
| Addition, correct / 240 | 180 (75.00%) | **179 (74.58%)** | 169 (70.42%) |
| Subtraction, correct / 240 | 98 (40.83%) | 99 (41.25%) | **163 (67.92%)** |
| Unseen wording, correct / 96 | 39 (40.63%) | **42 (43.75%)** | 31 (32.29%) |

Digit exceeds control by 54/480 questions (+11.25 percentage points) on the old
gate and 64/128 (+50.00 points) on the offset gate. It gains 64 subtraction answers
but loses ten addition answers relative to control on the old gate.

Control's unchanged aggregate score does not mean unchanged predictions: relative
to the source, 34 old-gate questions become correct and 34 regress. Relative to
control, digit has 109 uniquely correct old-gate answers, while control has 55;
223 are correct for both and 93 wrong for both. On the offset gate, digit alone
is correct on 66, control alone on two, both on 57 and neither on three.

## Per-regime and wording results

Each regime below has 40 questions, including repeated wordings of shared facts.

| Regime | Source | Control | Digit |
| --- | ---: | ---: | ---: |
| small-small add | 26 | 29 | 22 |
| small-small sub | 22 | 21 | 25 |
| small-medium add | 32 | 32 | 38 |
| small-medium sub | 19 | 19 | 32 |
| small-three add | 27 | 26 | 26 |
| small-three sub | 24 | 20 | 25 |
| medium-medium add | 39 | 40 | 38 |
| medium-medium sub | 32 | 23 | 26 |
| medium-three add | 26 | **23** | **11** |
| medium-three sub | 0 | **5** | **23** |
| three-three add | 30 | 29 | 34 |
| three-three sub | 1 | **11** | **32** |

The frozen screen requires final accuracy >= 50% and verified accuracy >= 40%
in every regime. Digit fails medium-three addition (11/40). Control fails
small-medium subtraction (19/40), medium-three subtraction (5/40) and
three-three subtraction (11/40). No criterion, checkpoint or budget is changed
after observing these outcomes.

| Wording, correct / 96 | Source | Control | Digit |
| --- | ---: | ---: | ---: |
| R1 | 61 | 61 | 75 |
| Symbolic | 62 | 59 | 73 |
| Compute | 58 | 57 | 76 |
| Instruction | 58 | 59 | 77 |
| Previously unseen wording | 39 | **42** | **31** |

The familiar four forms total 239/384 for source, 236/384 for control and 301/384
for digit. The unseen condition is a fixed wording probe, not a general language
benchmark. The fresh offset questions all use the familiar R1 form.

| Offset view, correct / 32 | Source | Control | Digit |
| --- | ---: | ---: | ---: |
| `(a,b)` | 26 | 25 | 31 |
| `(a+100,b+100)` | 16 | 14 | 31 |
| `(a+100,b)` | 11 | 13 | 30 |
| `(a,b+100)` | 8 | 7 | 31 |

Correct base answers that turn wrong after adding 100 to both operands number
13 for source, 13 for control and zero for digit. The offset views share base
pairs, and old-gate wordings share facts; rows are not independent replications.
These cohorts remain development data with the originally documented primitive
overlap. They do not measure GSM8K, unrestricted reasoning or confidence efficacy.

## Training and fairness checks

| Item | Control | Digit |
| --- | ---: | ---: |
| Successful updates / AMP skips | 2,000 / 0 | 2,000 / 0 |
| Selected update | 2,000 | 2,000 |
| Optimized target tokens | 1,708,235 | 4,533,104 |
| Run wall time | 18 min 26.59 sec | 24 min 53.70 sec |
| Initial -> selected free selection accuracy | 55/96 -> 57/96 | 55/96 -> 78/96 |
| Initial -> final validation target loss | 0.086293 -> 0.095692 | 6.212083 -> 0.012469 |

The wall times include validation, checkpoint work and final-gate generation;
they are not pure optimizer-throughput measurements. The target sequences differ,
so the two losses are not comparable as identical prediction tasks. Low
teacher-forced token loss is not exact-answer accuracy.

Both use the identical repaired-2000 source (`821e4547...`), BPE tokenizer,
prepared data fingerprint, package fingerprint, seed 42, model, optimizer schedule,
FP16 training and FP32 greedy generation. The comparison checks all shared config
and contract sections, kit identity and 608/608 source generation sequences across
the two runs. Both use one Tesla T4 / cuda:0, Python 3.13.16, PyTorch 2.11.0+cu130,
CUDA 13.0 and loaded NumPy 2.1.3; no compared runtime fields differ.

Both arms receive the same atomic digit/borrow examples. Their intended difference
is whole-problem subtraction supervision: digit emits the signed column trace;
control retains the one-line equation. This changes information and sequence
length as well as style. The observations support the column-supervised curriculum
under the fixed-update protocol; they do not separate algorithmic structure from
the extra supervised tokens or establish a causal gain at equal compute. Only
one seed was run. Control was specified before the digit results but executed later.

## Concrete output differences

Full native outputs and question IDs are recorded in
`experiments/digit_subtraction_comparison_cases_20261204.json`.

| Question / reference | Control | Digit |
| --- | --- | --- |
| 197 - 45 = 152, R1 wording | 142 | **152**, correct columns |
| 180 - 159 = 21, R1 wording | 31 | **21**, correct columns |
| 75 + 168 = 243, R1 wording | **243** | 233 |
| Find the sum, first 30 and second 30: 60 | **60** | Changes operands to `3 + 30`, final 43 |

Control produces one-line traces as trained. Its lack of column headers is not
counted as an arithmetic failure. Canonical one-line responses earn verified credit.

## Verification, artifacts and next step

The control archive passes source/weight identities, package/data/recipe checks,
training counters and earliest selection. All **1,792 archived predictions** are
independently rescored. Local RTX 4060 Laptop FP32 inference reproduces all
**1,312/1,312 complete token sequences**: control selection 96, old gate 480,
offset 128; source old gate 480 and offset 128. The digit model's previous audit
also reproduced its 704 selected-model sequences exactly; that audit is preserved.

Twenty-one auditor tests and 15 comparison tests pass. No training implementation
changes or new model training occur in this review, and the prior full regression
suite is not claimed as rerun. Source weights, kits, old receipts, the WP11 freeze,
paper and original selected900 bank are preserved. No threshold fitting, reserved
confidence evaluation, cloud job, remote push or merge is performed.

Control selected model SHA256:
`c3a8036ad4601bb65cea48ef1850214dbdb53ed4e5be116b3b7d3200c09151eb`.
Model, tokenizer, original summary and audit are organized under
`artifacts/checkpoints/digit-subtraction-control-2000-selected-2000`.
Only selected weights and summary were supplied, so cloud optimizer-state resume
is not newly verified. The optional explicit demo manifest is
`configs/demo/digit_subtraction_control_2000.json`.

Reproduce the control audit with a new output directory:

```text
python -u scripts/audit_digit_subtraction_result.py --arm control --review-date 2026-12-04 --archive artifacts/checkpoints/digit-subtraction-control-2000-selected-2000/evidence/digit-control-summary.zip --model artifacts/checkpoints/digit-subtraction-control-2000-selected-2000/selected_model.pt --output artifacts/digit-subtraction-v1/control-repeat-audit --regenerate
```

Reproduce the comparison from the audited evidence directories:

```text
python scripts/compare_digit_subtraction_arms.py --digit-audit artifacts/checkpoints/digit-subtraction-2000-selected-2000/evidence/audit --control-audit artifacts/checkpoints/digit-subtraction-control-2000-selected-2000/evidence/audit --prepared artifacts/digit-subtraction-v1/data --output artifacts/digit-subtraction-v1/repeated-comparison.json --review-date 2026-12-04
```

Receipts: `experiments/digit_subtraction_control_completed_20261204.json` and
`experiments/digit_subtraction_matched_comparison_20261204.json`.

The next useful design targets addition retention and wording transfer, with a
separately frozen protocol and new evaluation facts. An equal-token/compute arm
would be needed for a stronger efficiency attribution. Do not extend this control
run after seeing the gates. Confidence calibration remains a separate, unmet phase.

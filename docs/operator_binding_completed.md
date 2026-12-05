# Operator/role binding v1: completed result review

The selected model improves the same fresh development gate from **226/864
(26.16%) to 733/864 (84.84%)**. On trained wording forms, every interpretation
prefix and R1 expression preserves the requested operation and operands. That
repairs the observed role-binding problem within those forms. However, the new
right-hand-value-first sentence family still fails, and five numeric expressions
remain wrong across all 16 trained forms. The joint development screen is **not met**.

This is a new cohort and wording mixture. Do not compare its overall percentage
directly with the preceding 384- or 480-question gates. Source and selected below
use identical questions and frozen settings. The original
[training handoff](operator_binding.md) and protocol remain unchanged.

## Training and frozen checkpoint selection

| Item | Verified result |
| --- | --- |
| Model | 46,148,096 parameters; unchanged architecture and BPE |
| Warm start | Balanced-selected step 800 (`89694332...`) |
| Runtime | Kaggle; one Tesla T4, cuda:0; FP16 training |
| Successful updates / AMP skips | 2,000 / 0 |
| Optimized target tokens, full run | 9,056,449 |
| Addition / subtraction targets | 4,765,986 / 4,290,463; 52.63% addition |
| Recorded run wall time | 59 min 54.83 sec, including validation and gates |
| Validation loss, step 0 -> 2,000 | 1.076996 -> 0.0008442 |
| Mean training loss, final 100 updates | 0.00002557 |
| Selected checkpoint | **Step 1,600**, chosen on selection only |
| Validation loss at selected step | 0.00101245 |
| Optimized targets through selected step | 7,254,239 |

Two T4s are listed as available, but the runner uses one GPU. Cloud versions are
PyTorch 2.11.0+cu130, CUDA 13.0 and Python 3.13.16. The completed run has no resume
source; all 2,000 consumed windows are present and independently reconstructed.
The downloaded weights are the selected model, not a complete optimizer checkpoint.

| Selection step | Correct / 144 | Minimum accuracy across regimes/forms |
| --- | ---: | ---: |
| 0 | 50 | 0.00% |
| 400 | 117 | 33.33% |
| 800 | 134 | 50.00% |
| 1,200 | 131 | 50.00% |
| **1,600** | **129** | **58.33%** |
| 2,000 | 133 | 50.00% |

The predeclared rank prioritizes minimum final accuracy, then macro final and
arithmetic verification, earliest tie. Step 1,600 wins despite the higher overall
selection count at step 800. Gates did not choose the checkpoint. The selected
weights represent only the prefix through update 1,600; full-run tokens and wall
time describe the entire scheduled experiment. Final-step gate performance is
not established by this selected-model export.

Teacher-forced loss conditions on gold interpretation and preceding column
states. A very small loss therefore does not establish correct free interpretation
or arithmetic. Free-generated results below are the capability evidence.

## Capability on the same new questions

| Evaluation | Source | Selected step 1,600 |
| --- | ---: | ---: |
| Main gate, final / 864 | 226 (26.16%) | **733 (84.84%)** |
| Main gate, canonical arithmetic verified / 864 | 163 | **710** |
| Addition, final / 432 | 136 (31.48%) | **383 (88.66%)** |
| Subtraction, final / 432 | 90 (20.83%) | **350 (81.02%)** |
| Trained wording forms, final / 768 | 203 (26.43%) | **686 (89.32%)** |
| New role forms, final / 96 | 23 (23.96%) | **47 (48.96%)** |
| New role sentence, left first / 48 | 14 (29.17%) | **33 (68.75%)** |
| New role sentence, right first / 48 | 9 (18.75%) | **14 (29.17%)** |
| Paired arithmetic, final and verified / 128 | 103 (80.47%) | **119 (92.97%)** |
| Paired addition, final / 64 | 45 | **59** |
| Paired subtraction, final / 64 | 58 | **60** |

Across the main gate, 528 answers become correct and 21 regress; 205 remain
correct and 110 remain wrong. Net gain is 507 answers, or 58.68 percentage points.
This is a combined repair with additional training and changed supervision/data;
there is no single-factor or equal-compute control establishing attribution to
the interpretation prefix alone.

The main gate weights 16 trained forms and only two new forms equally, making
trained forms 768 of its 864 questions. Its overall 84.84% is not a general
language or GSM8K result. Each operand band has only four fresh unordered gate
facts, selection has two, and forms/operators/views share facts. These context
trials are correlated and do not constitute independent replications.

## What the repair learns and what remains

On all **768 trained-form questions**, the selected model generates the correct
`Op/A/B`, preserves the requested operation and operand values in R1, and avoids
reversed subtraction. This is learned-form transfer: all observed diagnostic
layouts were deliberately promoted to training. The source does not use the new
prefix; its absence alone never penalizes source final or arithmetic verification.

For the 288 paired left/right-field permutations, interpretation is correct in
both contexts for all 288 pairs. Extracted finals match in **286/288** pairs;
the remaining two disagreements are subtraction arithmetic errors. Consistency
does not guarantee correctness: the model can make the same numerical error
under multiple equivalent questions.

The new sentence family remains substantially weaker:

- Left-hand value first: correct interpretation **28/48**; final **33/48**.
- Right-hand value first: correct interpretation **0/48**, although a prefix is
  parsed in 36/48. Addition finals are **13/24**, subtraction finals **1/24**.
  No subtraction R1 in that form preserves the correct ordered operands.

Addition commutativity can conceal a role reversal. Its correct final does not
by itself prove the model understood which value was left/right. Incorrect or
missing prefixes, changed numeric values and reordered operands are observable
output failures, not proof of a particular internal attention mechanism.

There are 131 wrong main-gate finals: **89 equation arithmetic errors, 38 operand
changes, two operation changes and two unparsed R1s**. Within trained forms, all
82 wrong finals are equation arithmetic errors. Five persistent expressions
account for 80 of those 82 failures, each repeated across all 16 trained forms:

| Logical expression | Reference | Generated final in every trained form | Visible issue in R1 example |
| --- | ---: | ---: | --- |
| 30 - 29 | 1 | -9 | Magnitude ordering/sign is wrong after correct `Op/A/B` |
| 83 - 180 | -97 | -107 | Incoming borrow is not propagated through the tens column |
| 131 - 41 | 90 | 100 | Tens subtraction requiring borrow emits zero without borrowing |
| 152 + 38 | 190 | 200 | Tens cell incorrectly computes 5 + 3 + 1 as 10 |
| 199 + 13 | 212 | 312 | Hundreds column uses 1 for the hundreds digit of 13 |

These are visible trace observations on development examples. They motivate a
separate check of magnitude comparison, column-state propagation and place-value
extraction. They do not establish that an internal symbolic algorithm is present
or absent. Any future curriculum must use separate training facts and freeze new
evaluation scope; teaching these observed gate answers would change their status.

Of 733 correct finals, 23 fail strict canonical verification: 21 still have the
correct R1 expression/result, and two change the operands. Malformed interpretation
syntax or column details can reject otherwise correct R1/final outputs. Thus the
84.84% final score and 82.18% canonical score answer different questions.
Six complete curated comparisons, including a successful trained-field repair,
are saved in `experiments/operator_binding_analysis_20261205.json`.

## Screen decision

The per-regime screen fails: **medium-three subtraction is 34/72 (47.22%)**, below
the predeclared 50% final requirement. The new right-first form is **14/48** final
and **0/48** canonical verified, below both requirements. The left-first form
passes its aggregate screen, but the joint screen remains false.

Keep this as a development capability result. The next bounded diagnosis should
separate the five recurring arithmetic patterns from novel role-language transfer.
No automatic training extension, confidence threshold fitting or reserved-cohort
evaluation is triggered. The frozen confidence sample bank and paper remain unchanged.

## Verification, local assets and reproduction

The independent audit verifies the archive/model/tokenizer hashes, pinned kit,
recipe, dataset isolation, implementation fingerprint and checkpoint rank. All
**2,848 archived outputs** are rescored and their input hashes checked against raw
questions with only the native inference prefix. Per-operator target counts are
reconstructed from all **2,000 consumed batch windows** and agree with history.

A replay subset was frozen in commit `970de24` before local generation. Its
original eight-row batches cover all 12 gate regimes and 18 gate forms. All
**208/208 regenerated token sequences** match the cloud outputs exactly:
selected selection 48, main gate 64 and offsets 16; source main gate 64 and offsets
16. This is a bounded original-batch replay, **not full regeneration** of every
archived output. Local generation uses an RTX 4060 Laptop GPU, PyTorch 2.9.1+cu128
and greedy FP32. Exact agreement is observed for this subset across those environments.

All **33 focused audit/analysis tests pass**. Ruff and formatting pass. Training,
model and inference package code is unchanged; the preceding 1,173-test training
handoff is not claimed as rerun here. Only selected weights were downloaded, so
complete cloud optimizer-state resume is not newly verified.

Assets are organized under
`artifacts/checkpoints/operator-binding-2000-selected-1600`:
`selected_model.pt`, matching `tokenizer/`, original summary and `evidence/audit/`.
Selected model SHA256:
`e04a593ff4091bff2e5f4e5bc135916c99936179d848d7449e784166ecdc1a7b`.
Explicit demo manifest: `configs/demo/operator_binding_1600.json`; use a maximum
of 256 new tokens for full traces. Older demo manifests remain unchanged.

Reproduce the bounded audit into a new output directory:

```text
python -u scripts/audit_operator_binding_result.py --archive artifacts/checkpoints/operator-binding-2000-selected-1600/evidence/operator-binding-summary.zip --model artifacts/checkpoints/operator-binding-2000-selected-1600/selected_model.pt --output artifacts/operator-binding-v1/repeated-result-audit --regenerate --replay-plan experiments/operator_binding_replay_protocol_20261205.json
```

Omit `--replay-plan` to regenerate all source/selected gates plus the selected
selection set. Omitting `--regenerate` performs only the complete offline audit.
Use the pinned training implementation/kit; historical strict package hashes are
not rewritten to accept later training code changes.

```text
python scripts/analyze_operator_binding_result.py --audit-root artifacts/checkpoints/operator-binding-2000-selected-1600/evidence/audit --prepared artifacts/operator-binding-v1/data-paired-final --output artifacts/operator-binding-v1/repeated-analysis.json
```

Receipts: `experiments/operator_binding_completed_20261205.json`,
`experiments/operator_binding_analysis_20261205.json` and
`experiments/operator_binding_result_validation_20261205.json`.
No new training, old-bank rewrite, reserved payload, cloud job, GitHub push or merge
is performed during this review.

The subsequent [bounded mechanism diagnosis](binding_mechanism_diagnosis.md) tests
standalone primitives and controlled role-language changes on this unchanged
checkpoint, with oracle-conditioned measurements reported separately.

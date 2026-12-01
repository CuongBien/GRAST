# Arithmetic repair v1 - completed result review, 1 December 2026

The downloaded repair run completed its fixed 2,000-update budget. On the same
480-example development gate, final accuracy rises from 25/480 (5.21%) for
selected900 to 278/480 (57.92%) for the repaired model. The all-regime capability
screen still fails: medium/three-digit subtraction scores 0/40 and three/three-digit
subtraction 1/40. This is a substantial development improvement, not held-out
confidence efficacy or a completed real calibration study.

## Received artifacts and provenance

- Selected model: `artifacts/checkpoints/arithmetic-repair-2000-selected-2000/selected_model.pt`.
- SHA-256: `821e454769d90653106ada723c2fee8ef28bfd414216421a105e6f20c1d7c657`.
- Original downloaded summary is retained unchanged under the checkpoint's `evidence/`.
- Summary SHA-256: `b0d14625d26fb402ebd4a2e7ff91a342a4b0eac199ace2f5aaa2c9c221778930`.
- Source remains selected900 SHA `6b24c29a7be8b4700bbd92b6e1d87e88e64e670fe2378437b18dc97abd8d4a97`.
- Dataset remains `b25275c7c03410e5470ae8eb65e9dcba43ef6a5342ba07c5a5ea5620027f7f97`.
- Package fingerprint matches the training kit exactly:
  `16b8abe55baca928e66789349ad353cd0fd5702061a8ed6d2619ae4ca86ca99c`.

The source weights, recipe, dataset/tokenizer identity, package file hashes and
all selection records match the pinned kit. The only training precision override
is recorded as BF16. The cloud metadata has no Git checkout; source-commit and
package identity come from the pinned kit and hashes, not a fabricated Git SHA.

## Training

| Measurement | Result |
| --- | ---: |
| Parameters | 46,148,096 |
| GPU used | One Tesla T4, cuda:0; two GPUs visible |
| Training precision | BF16, as recorded in the received config |
| Cloud runtime | Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0 |
| Updates / attempts / AMP skips | 2,000 / 2,000 / 0 |
| Run duration | 1,347.45 s, about 22 min 27 s |
| Optimized target tokens | 1,629,327 |
| Selection validation loss | 2.609859 -> 0.089104 |
| Last 100 updates mean train loss | 0.00014607 |
| Conditional first-result NLL | 6.936417 -> 0.905016 |
| First-result token top-1 accuracy | 25.00% -> 81.875% |
| Selected checkpoint | Step 2,000 |

There is no resume source in this received run. The history contains all 2,000
updates. Selection follows macro canonical-verified accuracy, worst regime and
macro final accuracy, with earliest ties. Step 2,000 wins on the selection set;
the gate is not used to choose it. Selection final/verified accuracy rises from
12/192 to 110/192 (57.29%). Low teacher-forced loss is still not a substitute for
free-generation accuracy, particularly for the remaining subtraction failures.

## Paired development gate

The same 480 examples represent 92 unordered operand groups, with repeated
templates and some repeated groups across operators. They are not 480 independent
facts. All new-run train groups and all old recovery-train groups are excluded
from selection/gate. Earlier curriculum/intermediate and pretraining exposure
remain uncertified, as declared before training.

| Regime, 40 examples each | Baseline correct | Repaired correct |
| --- | ---: | ---: |
| 1-30 + 1-30 | 4 | 26 |
| 1-30 minus 1-30 | 6 | 22 |
| 1-30 + 31-99 | 0 | 32 |
| 1-30 / 31-99 subtraction | 0 | 19 |
| 1-30 + 100-199 | 0 | 27 |
| 1-30 / 100-199 subtraction | 0 | 24 |
| 31-99 + 31-99 | 8 | 39 |
| 31-99 minus 31-99 | 7 | 32 |
| 31-99 + 100-199 | 0 | 26 |
| 31-99 / 100-199 subtraction | 0 | 0 |
| 100-199 + 100-199 | 0 | 30 |
| 100-199 minus 100-199 | 0 | 1 |
| **Total** | **25/480** | **278/480** |

Mixed-band subtraction includes both operand directions. Final accuracy improves
by 52.71 percentage points. Canonical-verified accuracy is 277/480 (57.71%): one
correct final does not have a matching correct canonical trace. Repaired native
format is valid on all 480 examples.

| Gate instruction, 96 examples each | Baseline correct | Repaired correct |
| --- | ---: | ---: |
| Familiar R1 wording | 24 | 61 |
| Symbolic | 0 | 62 |
| Compute | 0 | 58 |
| Step instruction | 1 | 58 |
| Wording excluded from training/selection | 0 | 39 |

The new wording reaches 40.63% final accuracy, with 38/96 canonical-verified
answers. This is one reserved wording family on development facts, not proof of
robustness to arbitrary paraphrases.

## Remaining error structure

Addition reaches 180/240 (75.00%); subtraction reaches 98/240 (40.83%). The generated
equation preserves the reference operands/operator in 459/480 cases. Earliest
observed trace categories are 277 fully correct, 182 arithmetic-result errors
and 21 operand/operator changes. These categories include the one lucky correct
final with an unverified trace, so they are not a partition of final-answer errors.

Examples with the familiar R1 wording:

| Reference equation | Generated equation |
| --- | --- |
| 197 - 45 = 152 | `R1 = 197 - 45 = 172.` |
| 116 - 65 = 51 | `R1 = 116 - 65 = 61.` |
| 195 - 157 = 38 | `R1 = 195 - 157 = 28.` |
| 183 - 181 = 2 | `R1 = 183 - 181 = -9.` |

Reference-magnitude subtraction with a decimal borrow scores 42/130; without a
borrow, 56/110. Regime and repeated-template differences confound this descriptive
comparison. Even the no-borrow example 183-181 fails; these observations do not
identify the model's internal subtraction algorithm or prove a single carry/borrow
mechanism. The next diagnostic priority is three-digit subtraction and place value.

That follow-up has now been measured in the [subtraction diagnosis](subtraction_diagnosis.md).
It preserves the gate above and uses separate paired facts to isolate the remaining
generalization and tens-position failures.

## Independent verification

- ZIP safety/CRC, source model SHA, selected model SHA and weight-content digest pass.
- All 3,072 archived predictions are independently rescored: 11 x 192 selection
  outputs plus 2 x 480 baseline/selected gate outputs. Discrete decisions/counts match.
- Two macro floating aggregates differ by at most about 1.1e-16 across runtimes;
  only floating aggregation permits 1e-12 tolerance. Counts/flags remain exact.
- Counters, target-token accumulation, validation schedule, earliest winner and
  the failed per-regime screen are independently checked.
- Reload on RTX 4060 Laptop, FP32, PyTorch 2.9.1+cu128/CUDA 12.8 reproduces **192/192
  selection and 480/480 gate token sequences exactly** compared with cloud generation.
- Local conditional result NLL is 0.905016066 versus archived 0.905016189.
- Nine focused auditor tests pass. No training/model implementation changes are
  made during this review; the prior 1,066-test training-kit result is not claimed
  as newly rerun. The received loss PNG has been visually inspected.

Only inference-selected weights and the summary were supplied; full optimizer,
scheduler/scaler/cursor checkpoint and exact cloud-training resume are not newly
verified. The optional control arm has not been supplied, so the before/after
comparison does not isolate range balancing from additional SFT and wording changes.

## Reuse and boundaries

The new explicit demo asset is `configs/demo/arithmetic_repair_2000.json`:

```text
uv run --no-sync grast demo --assets configs/demo/arithmetic_repair_2000.json --prompt "What is 57 + 16?"
```

No original selected900 bank, paper, freeze tag or archived handoff is rewritten.
No confidence threshold/calibrator is fitted, no old reserved confidence payloads
are opened, and no extra training or remote push is launched. The frozen 0/960
confidence result still refers to selected900 and its old cohort, not this new model.

Repeat the audit into a new output directory with:

```text
python -u scripts/audit_arithmetic_repair_result.py --archive artifacts/checkpoints/arithmetic-repair-2000-selected-2000/evidence/arithmetic-repair-summary.zip --model artifacts/checkpoints/arithmetic-repair-2000-selected-2000/selected_model.pt --output artifacts/arithmetic-repair-audit/repeat --regenerate
```

Aggregate receipt: `experiments/arithmetic_repair_completed_20261201.json`.

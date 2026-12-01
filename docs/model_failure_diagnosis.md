# Model failure diagnosis - 1 December 2026

The selected900 checkpoint has a demonstrated arithmetic generalization failure.
The strongest localized bottleneck is producing the result of the first equation.
Copying three-digit operands is an additional failure; the final-answer framing
and extraction path are mostly functional on the observed workload.

This is a post-hoc development diagnosis, not a new held-out benchmark or proof
of the model's internal algorithm. No weights, training recipe, reserved
threshold/evaluation partition, paper or frozen WP11 handoff is changed.

## Checkpoint and bounded protocol

- Model: 46,148,096 parameters; selected recovery step 900.
- Checkpoint SHA-256: `6b24c29a7be8b4700bbd92b6e1d87e88e64e670fe2378437b18dc97abd8d4a97`.
- Tokenizer fingerprint: `49187f5c5a806801ae6fc86cce7a9e6ca26d54d81cc989b361bbc76724abada3`.
- RTX 4060 Laptop, PyTorch 2.9.1+cu128, CUDA 12.8, FP32,
  deterministic algorithms, TF32 off, one CPU thread, greedy, batch eight,
  at most 64 new tokens. Initial RNG seed is 20261201; greedy generation API seed is 42.
- 164 ordinary questions: 32 existing train controls, all 48 existing development
  gate questions, the already-scored 20-question fit pilot and 64 authored probes.
- 396 total predictions across ordinary generation and three diagnostic interventions.
  A teacher-forced token-scope audit covers the 164 ordinary questions.
- The local plan was written before inference. Source hashes and the full fixed
  row list are in `artifacts/model-failure-diagnosis/v1/plan.json`.

Eight authored strata have eight questions each, selected deterministically by
hash with no selection on model outputs. Their unordered operand pairs exclude
recovery train, selection and gate pairs. This does not certify absence from
all earlier training, intermediate arithmetic, language pretraining or reserved
benchmark groups. Questions/seeds are not independent evidence for a broad
population estimate. Diagnostic exposure is retained in the local plan/results.

## 1. A concrete gap in training coverage

The full easy-recovery training set has 6,196 examples:

| Origin | Examples | Prompt operands |
| --- | ---: | --- |
| Authored | 5,696 | Both in 31-99 |
| WP03 | 500 | Both in 1-30 |
| Mixed small/large | 0 | One in 1-30, the other in 31-99 |
| Three-digit prompt operand | 0 | At least one operand >=100 |

The earlier curriculum train file has the same separation of prompt operands:
6,196 single-step, 4,000 multi-step and 3,780 copy examples; no prompt mixes the
two bands. Copy examples use 31-99 only. This follows from building authored
examples with `operand_min=31`, `operand_max=99`, then appending the WP03 bridge.
See `curriculum/data.py::authored`, `::bridge` and
`easy_recovery/data.py::prepare`.

The current confidence pilot was deliberately designed to probe boundary-100
and cross-medium cases after the mixed-outcome screen found no eligible stratum.
It therefore falls into these coverage gaps. The data design is appropriate for
a failure diagnostic; its result cannot be read as the accuracy on the familiar
recovery distribution.

Important limits: some training answers have three digits, and intermediate
results can cross ranges. This audit concerns the original operands in prompts,
not a claim that the model has never seen a three-digit number anywhere.

## 2. Inference reproduces the old success and isolates the new failures

The old gate is reproduced exactly at 45/48 final answers: authored 43/44,
WP03 2/4. The small train-control sample scores 31/32. The new authored probes use
the familiar R1 wording for every range, so these comparisons do not require an
unseen instruction format.

| Authored diagnostic stratum | Correct final | Correct operands/operator in generated equation |
| --- | ---: | ---: |
| Both 1-30, addition | 6/8 | 8/8 |
| Both 1-30, subtraction | 5/8 | 8/8 |
| Both 31-99, addition | 6/8 | 8/8 |
| Both 31-99, subtraction | 8/8 | 8/8 |
| 31-99 plus 1-30 | 0/8 | 8/8 |
| 31-99 minus 1-30 | 0/8 | 8/8 |
| 1-30 minus 31-99 | 1/8 | 8/8 |
| 100-120 minus 1-30 | 0/8 | 4/8 |

Thus same-band probes score 25/32, mixed-band probes 1/24 and three-digit probes
0/8. These small descriptive counts support a distribution/generalization
problem. They do not prove memorization or isolate the exact learned mechanism.

## 3. The first arithmetic result is the primary bottleneck

On the existing twenty pilot questions, the earliest observed trace failure is:

- 17/20: operands/operator are correct, but the equation result is wrong.
- 3/20: the generated equation changes an operand first.
- 20/20: final is wrong, although all native final formats are valid and no
  generation reaches the token budget.

Two interventions localize the failure:

| Pilot intervention | Correct final |
| --- | ---: |
| Ordinary generation | 0/20 |
| Supply only `R1 = a op b = `, then let the model calculate | 0/20 |
| Supply the full correct equation and open the final marker | 19/20 |

Across the 64 authored probes, supplying operands also leaves final accuracy
unchanged at 26/64. Supplying the solved equation gives 64/64. Supplied prefixes
are oracle assistance and are explicitly excluded from unassisted model accuracy.
The full-trace intervention provides the answer itself; it tests final copying,
not a reasoning improvement.

For example, the ordinary model produces:

| Question | Generated equation | Correct result |
| --- | --- | ---: |
| 57 + 16 | `R1 = 57 + 16 = 33.` | 73 |
| 29 - 46 | `R1 = 29 - 46 = 33.` | -17 |
| 105 - 29 | `R1 = 105 - 29 = -4.` | 76 |
| 113 - 11 | `R1 = 13 - 11 = 2.` | 102 |

The first three isolate calculation errors even when operand text is preserved.
The fourth shows the additional three-digit operand-copy failure. No causal
claim about attention heads, memorization or an internal arithmetic algorithm
follows from these traces alone.

## 4. Teacher-forced token loss hides the distinction between calculation and copying

The gold target is split into syntax, control markers, copied operands, first
equation result and repeated final answer. On the twenty pilot questions:

| Gold-conditioned token scope | Top-1 token accuracy | Mean NLL |
| --- | ---: | ---: |
| Syntax | 100% | 0.000325 |
| Control tokens | 100% | 0.000014 |
| Operand text | 91.25% | 1.2658 |
| First equation result | 18.75% | 7.8765 |
| Final after the gold equation | 97.92% | 0.1112 |

These are token-weighted conditional metrics, not question accuracy. Final
tokens see the correct equation result during teacher forcing. The result
supports the observed computation bottleneck and explains why a low aggregate
loss or correct markup can coexist with poor free generation. The historical
recovery validation loss was measured on a different, familiar selection set;
these newly measured losses must not be substituted for it.

## 5. Prompt-template dependence is another observed weakness

On the exact same 64 authored arithmetic facts, replacing familiar R1 wording
with `What is a op b?` changes final accuracy from 26/64 to 0/64. All 64 alternate
responses fail to produce a parseable R1 equation; 60/64 still retain valid native
final framing. No output is truncated. This demonstrates sensitivity to this
specific instruction change, not universal failure on every paraphrase.

## 6. Checks against pipeline and data errors

- All 6,196 recovery training labels and canonical equations match exact integer arithmetic.
- Re-encoding every training row reproduces its input IDs, labels and attention
  mask exactly; no framing/mask inconsistency is found.
- All 361 numeral strings from -120 to 240 round-trip exactly, with zero unknown tokens.
- Cached/uncached generated IDs match on 12 representative train/gate/pilot/probe rows.
- Rebatching those 12 rows matches their original generated IDs; four single-row
  requests also match the corresponding batch outputs.
- All 396 stored predictions are rescored with zero mismatches.
- Nine focused tests protect error classification, correct-final/wrong-trace
  separation, JSON reload and numeric token scopes. Ruff lint/format pass.
- No ML package code is changed; its fingerprint remains the verified WP11.3 value.

An initial rescore check exposed an in-memory tuple versus JSON-list comparison
in the new diagnostic checker. Normalizing equation values to lists fixes that
checker issue; no prediction, checkpoint or numeric result changes. The originally
executed generation script is archived locally with its recorded checksum.

These bounded checks do not prove that every possible architecture/training
implementation bug has been excluded. They provide no evidence that the current
accuracy collapse is caused by cache, padding, tokenizer loss or final extraction
on the representative cases checked.

## What the evidence supports changing next

1. Address the measured coverage gaps in a new development training design:
   mixed operand bands and three-digit inputs, with grouped fact-level splits.
2. Include multiple instruction forms for the same task and separate fact
   generalization from wording generalization in validation.
3. Track free-generation arithmetic accuracy, operand preservation and the first
   equation-result token loss separately from total loss and format accuracy.
4. Verify carry/borrow and negative-result strata explicitly; this diagnosis
   does not yet isolate a carry/borrow-specific mechanism or prescribe a proven
   architecture/size change.
5. Establish a fresh capability gate before real calibration. Preserve the
   diagnostic exposure ledger and the original reserved confidence partitions;
   never select a threshold from these diagnosis results or held-out test data.

These are priorities for a subsequent experiment, not an already validated fix.
No additional training has been launched.

## Reproduce locally

The real checkpoint, tokenizer, recovery data, curriculum train file and already
opened pilot questions must be available at the pinned paths. Raw outputs remain
local under `artifacts/model-failure-diagnosis/`; no weights/raw bank are pushed.

```text
python -u scripts/diagnose_model_failure.py prepare --output artifacts/model-failure-diagnosis/repeat
python -u scripts/diagnose_model_failure.py run --output artifacts/model-failure-diagnosis/repeat --device cuda
python -u scripts/diagnose_model_failure.py audit-data --output artifacts/model-failure-diagnosis/repeat
python -u scripts/diagnose_model_failure.py verify --output artifacts/model-failure-diagnosis/repeat --device cuda
```

Versioned aggregate evidence: `experiments/model_failure_diagnosis_20261201.json`.
The original plan/results/checks retain their hashes. This follow-up does not
replace historical benchmark results or the `wp11-local-freeze-20261201` archive.

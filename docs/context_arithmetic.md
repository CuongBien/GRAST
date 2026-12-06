# Contextual arithmetic v1: training handoff

The user has completed the run. See the
[completed result review](context_arithmetic_completed.md). This original handoff
and frozen protocol retain their prior design; preparation checks below are
separate from the completed cloud result.

This experiment follows the [mechanism diagnosis](binding_mechanism_diagnosis.md):
the selected model solves the probed standalone columns but makes state/extraction
errors inside complete problems, and interpretation is sensitive to label casing
and physical order. This curriculum adds contextual decimal supervision, targeted
whole-question sampling and jointly varied wording. Its effect awaits a completed
user-run experiment and independent result audit.

## Frozen source and supervision

Warm-start operator-binding-selected-1,600, SHA256
`e04a593ff4091bff2e5f4e5bc135916c99936179d848d7449e784166ecdc1a7b`.
The 46,148,096-parameter architecture, context length 1,024 and BPE are unchanged.
Start a fresh optimizer, scheduler, scaler, RNG and cursor. Resume only full
checkpoints produced by this kit/stage. The frozen protocol is
`experiments/context_arithmetic_protocol_20261206.json`.

The model generates interpretation and decimal digits before its column states.
Addition computes each local total before emitting outgoing carry. Subtraction
computes a signed local difference before emitting borrow, then adjusts the digit:

```text
Op = -; A = 83; B = 180.
A digits = 0 8 3; B digits = 1 8 0.
Order = A < B.
S = -; H = 180; L = 83.
H digits = 1 8 0; L digits = 0 8 3.
U0 = 0 - 3 - 0 = -3; B1 = 1; U = -3 + 10 = 7.
T0 = 8 - 8 - 1 = -1; B2 = 1; T = -1 + 10 = 9.
C = 1 - 0 - 1 = 0.
Digits = 0 9 7; V = 97.
R1 = 83 - 180 = -97.
```

This example explains the format using an observed diagnostic failure; that
numeric pair is excluded from actual training. Inference receives the raw question
and native reasoning start. Interpretation, digit decomposition, local values and
states must all be generated; none is filled from references. These targets are a
hypothesis for improving transfer between steps, not an implemented symbolic solver.

## Allowed facts, wording and sampling

Training retains the same **1,445 allowed unordered numeric groups** from the
original training union, with both operations and both distinct logical orders.
Every previous development group, protected confidence group and relevant
primitive overlap is checked. The five observed persistent-failure groups are
excluded from training. Signed raw intermediates introduced by the new trace
also participate in the primitive-overlap check.

| Training quantity | Count |
| --- | ---: |
| Unique whole questions | 68,784 |
| Unique primitive questions | 800 |
| Unique examples | 69,584 |
| Virtual whole slots | 68,784 |
| Whole-context stress slots | 22,928 |
| Cyclic primitive replay slots | 7,643 |
| Additional operator-balancing whole slots | 17,047 |
| Total virtual epoch slots | 116,402 |
| Target tokens per virtual epoch | 13,067,484 addition / 13,067,354 subtraction |

The global wording pool contains **44 forms**. Each logical expression receives
12 deterministic forms: four retention forms, paired uppercase/lowercase operator
fields, a paired hand-value field style, and a paired sentence style. Physical
left/right order is paired within each chosen style. Hash assignment diversifies
the styles across facts, rather than expanding every fact under all 44 forms.
The retained forms are R1, symbolic, first/second and ordered-pair questions.
Newly taught casing and sentence families are now training forms.

Five generic stress categories are declared before training:

| Context pattern | Available unordered training groups |
| --- | ---: |
| Magnitude comparison with conflicting units order | 613 |
| Incoming units borrow with equal tens digits | 23 |
| Tens borrow without incoming units borrow | 87 |
| Units carry without outgoing tens carry | 369 |
| Mixed two-/three-digit hundreds extraction | 500 |

Stress slots cycle through these categories; categories can share facts. The
23-group category has limited diversity despite repeated sampling. Operators
are then balanced by supervised token exposure, approximately **50.0002% addition /
49.9998% subtraction** per virtual epoch. This does not imply equal question counts
or equal learning difficulty. Every update logs actual operator target tokens,
whole/stress/atomic/balance slot counts and AMP-skip status. Those records are
stored in the complete checkpoint and checked during resume.

The configuration explicitly declares required stress features; missing declared
categories fail preparation. Small software-test fixtures may explicitly declare
a subset; the production configuration requires all five categories.

## Compute and reused development evaluation

One GPU, FP16, batch eight, accumulation four, AdamW LR **3e-5**, warmup 100,
**2,000 successful updates**. Validation every 400 updates, saves every 200
attempts and at milestones 1,000/2,000. No automatic extension. The budget consumes
64,000 virtual slots without AMP skips, less than one 116,402-slot epoch; not
every unique example is guaranteed to be seen. This combines multiple curriculum
changes and longer targets, so it is not a single-factor or equal-compute ablation.

The block cap and generation maximum are **384**, increased from 256. Prepared
frames have at most **331 tokens**, with no truncation. The model context remains
1,024. Final source/selected comparisons use the same greedy FP32 generation,
batch eight, seed 42 and 384-token budget. Teacher-forced losses condition on gold
interpretation, digits and earlier states; they are not free-generation capability.

| Partition | Questions | Unordered groups | Forms |
| --- | ---: | ---: | --- |
| Selection | 192 | 12 | Eight promoted development forms |
| Main gate | 576 | 24 | Twelve promoted development forms |
| Paired-offset gate | 128 | 64 | R1, both operations, four views |

**Numeric groups are explicitly reused from operator-binding v1 development.**
Only one indexed-fresh non-equal small-small pair remains under the earlier
exclusions. This stage makes no new fresh-fact or unseen-wording claim. Selection,
main and offset groups remain mutually disjoint and excluded from optimization.
Wording mixtures and generation budget change; overall percentages cannot be
directly compared with the old 864-question result. Compare source and selected
on this stage's identical questions/settings. Repeated forms/operators/views
share facts and do not count as independent replications.

The main gate includes R1/symbolic retention, uppercase/lowercase operand fields,
hand-value fields and operand/hand-value sentences in both physical orders.
Checkpoint rank is minimum final accuracy across selection regimes/forms, then
macro final, then macro canonical verified accuracy, earliest tie. Step zero is
eligible. Gates run only after the fixed budget and frozen checkpoint choice.

Primary correctness retains the established valid-native-format plus correct-final
rule. Canonical verification accepts a correct old one-line/column body or the
new contextual body. A recognized interpretation prefix is stripped and scored
separately. Source answers are not rejected for missing the new decomposition.
New-format and legacy-format verification coverage are reported separately.
Strict canonical verification can reject semantically valid noncanonical traces;
it remains distinct from primary accuracy.

The development screen requires final >= 0.50 and canonical verified >= 0.40 for
**every regime and every main-gate form**. It does not choose weights, extend
training or trigger confidence calibration. Reserved confidence payloads remain
unopened, and the old bank and paper remain unchanged.

## Colab and Kaggle

Use **`dist/grast-context-arithmetic-v1.zip`**, with
`notebooks/context_arithmetic_colab.ipynb` or
`notebooks/context_arithmetic_kaggle.ipynb`. This new private kit contains source
weights, tokenizer, frozen data, recipe and its wheel. Older kits have different
source/data/code and cannot run this stage.

1. Enable one GPU. Colab: upload the new ZIP or set `KIT_PATH` on mounted Drive.
   Kaggle: add the ZIP as a private input; intact and automatically expanded
   layouts are supported.
2. Keep `ARM='context'`, `PRECISION='float16'`, `SMOKE_ONLY=True`, `RESUME=''`.
   Run through training. Logs stream continuously to the cell and console file,
   including every update, curriculum/operator exposure, decode progress and save.
3. After the two-update smoke succeeds, set `SMOKE_ONLY=False` and `RESUME` to
   the printed `checkpoints/latest.pt`. Rerun the training cell without rerunning
   setup. Keep the same kit, arm, precision and 2,000-update schedule.
4. After `status='completed'`, export/download
   `context-arithmetic-selected_model.pt` and `context-arithmetic-summary.zip`.
   Preserve complete `latest.pt` separately for interruptions; selected weights
   alone cannot restore optimizer, scheduler, scaler, RNG and data cursor.

Kaggle working files are temporary; preserve outputs before leaving. The runner
uses cuda:0 even when another GPU is listed. Full cloud training is performed by
the user; preparation performs bounded local verification.

## Reproduction and local verification

```text
python -m llm_scratch.context_arithmetic.data --config configs/data/context_arithmetic.json --parent-root artifacts/operator-binding-v1/data-paired-final --base-root artifacts/balanced-arithmetic-v1/data-final --tokenizer artifacts/checkpoints/operator-binding-2000-selected-1600/tokenizer --output artifacts/context-arithmetic-v1/recreated-data
```

Frozen data: `artifacts/context-arithmetic-v1/data-frozen`; fingerprint
`e3f937698a1424ee36ea136aa0a104d4b3ec0a4a974c668b72a3430364e3d74d`.
The earlier `data-final` directory is an unfrozen prototype and is superseded.
All six final data files regenerate byte-for-byte. Training IDs, 44-form coverage,
masked prompt labels and exclusion of the five failure groups are checked.

All **1,204 tests pass**, including ten focused context-curriculum checks.
The mathematical target checker covers every pair of operands 1..199 under both
operations, including negative raw differences, carry/borrow states and recomposition.
Tiny complete-state resume is exact; gate evaluation waits for the fixed budget.
Ruff and formatting pass. Implementation/protocol are committed as `b2a8f48`
before production-model evaluation.

The new modules change the implementation fingerprint to
`ce676e0c5b9bd7a05db55fe3083561b0a1f74e557cb9b75377e80f745ddc61a5`.
Historical strict audits require their original wheel/kit/checkout. Old models,
banks, receipts, kits, paper and freeze tags are preserved.

Both notebook train/resume/export interfaces pass locally with a tiny CUDA FP16
model. Complete smoke/resume checkpoints match continuous four-update runs
exactly; no gate runs before that tiny budget completes. The installed wheel
verifies all 13 kit payloads and matches the pinned implementation. These checks
reuse local dependencies; actual cloud acquisition, installation and downloads
are not executed as part of preparation.

Kit size: **197,870,739 bytes**. SHA256:
`f88859311a6998a75f8cc48df26245f025c38a2179b63b966e26a815b9e15561`.
Manifest SHA256:
`28ab23a7527e685a55a87d3c7e45df7821a96830f70a0e89f74d5fa1e9e84c06`.
Both notebooks pin these identities.

The real 46,148,096-parameter model completes two local FP16 updates with zero
AMP skips. Its complete checkpoint reloads with optimizer, scheduler, scaler, RNG
and cursor state. Both consumed windows are reconstructed to check operator token
counts and curriculum slots. All 192 initial-selection input hashes match native
raw-question prefixes. No production final gate is evaluated. This verifies
execution and logging, not improved capability; the full cloud run remains pending.
Evidence: `experiments/context_arithmetic_validation_20261206.json`.

Repeat the local interface check into a new output directory:

```text
python scripts/verify_context_arithmetic_notebooks.py --tiny-inputs artifacts/t-ds-context-focused-final --installed artifacts/context-arithmetic-v1/wheel-installed --output artifacts/context-arithmetic-v1/repeated-notebook-interface
```

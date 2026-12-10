# Digit subtraction v1: training handoff

The user has completed the digit arm; see the
[completed result review](digit_subtraction_completed.md). The protocol below
preserves the original handoff and does not incorporate the gate outcomes.

This is the next development experiment after the [subtraction diagnosis](subtraction_diagnosis.md).
The repaired model memorized the sampled training equations but failed many new
three-digit subtraction problems. Operand copying and units were mostly correct;
place value and higher digits were the main observed bottleneck. The new experiment
tests explicit signed column subtraction. Its effect has not yet been measured.

## Frozen design

Both arms start from the repaired-2000 selected model, SHA256
`821e454769d90653106ada723c2fee8ef28bfd414216421a105e6f20c1d7c657`.
They keep the 46,148,096-parameter architecture and the existing BPE tokenizer.
Optimizer, scheduler, scaler, RNG and data cursor start fresh. This is another SFT
stage, not continuation of the previous optimizer state.

| Component | Digit arm (default) | Control arm (optional) |
| --- | --- | --- |
| Whole-problem questions | Same 6,144 examples across 12 regimes | Identical |
| Subtraction supervision | Sign, magnitude ordering, borrow, columns, recomposition, final equation | Original one-line equation |
| Addition supervision | Original one-line equation | Identical |
| Atomic digit cells | 400 unique: 10 top digits x 10 bottom digits x 2 borrow-ins x 2 wordings | Identical |
| Training slots per epoch | 6,144 whole + 2,048 cyclic atomic slots = 8,192 | Identical |
| Budget | 2,000 successful updates | Identical |

The 400 cells exhaust the primitive input space. Their cyclic repetitions occupy
25% of the production training slots; they are not 2,048 independent examples.
The arms have 6,544 unique examples each. Equal updates and questions do not imply
equal supervised tokens, epochs of token exposure, wall time or compute. Without
the control run, an improvement cannot be attributed specifically to column traces
rather than the combined additional training and atomic supervision.

Example for 116 minus 65:

```text
S = +; H = 116; L = 65.
B1 = 0; U = 6 - 5 - 0 = 1.
B2 = 1; T = 11 - 6 - 0 = 5.
C = 1 - 0 - 1 = 0.
Digits = 0 5 1; V = 51.
R1 = 116 - 65 = 51.
```

Negative results subtract the smaller magnitude from the larger and then restore
the sign. Leading zeros in `Digits` teach place value; `V` is the normalized
magnitude. No operand, answer or trace is supplied at generation time: the prompt
is the original question and the model must generate the complete response.

## Selection, gates and leakage boundaries

- Selection: 96 questions / 48 fact groups, using the R1 and symbolic forms from
  the previous selection cohort. It is known development data, not a fresh holdout.
- Old final development gate: the same 480 questions / 92 groups, with unchanged
  question IDs, prompts and answers, including the old unseen wording.
- Fresh paired-offset gate: 32 new base pairs x four views = 128 questions. Views
  are `(a,b)`, `(a+100,b+100)`, `(a+100,b)` and `(a,b+100)`. Base pairs balance
  sign and borrow status. All 128 groups exclude the parent splits, the previous
  diagnosis's paired probes, and the parent's excluded groups.
- Whole-problem fact groups are disjoint across the four partitions. A group is
  the unordered pair of operands, independent of operator, wording or order.
- Atomic facts are intentionally shared with the composed tasks. Primitive
  computations overlap **one selection group and five old gate groups**. These
  cohorts do not establish unseen-primitive generalization. Earlier warm-start
  exposure is also not certified absent.
- All 200 opaque legacy confidence fact hashes are excluded at the whole-problem
  and primitive levels. The reserved confidence question/reference payloads are
  not opened. No confidence threshold or stopping policy is fitted here.

The gates generate only after all 2,000 updates, after checkpoint selection is
frozen. They cannot change the selected weights or extend the budget. The fresh
gate is a development diagnostic; it must not become a new threshold-tuning set.

Selection ranks macro final accuracy, then worst-regime final accuracy, then macro
verified accuracy, retaining the earliest tie. Final accuracy requires a correct
normalized answer **and a valid native reasoning/final frame**. Verification accepts
either the exact canonical one-line trace or the exact new column trace. It is
conservative syntax/arithmetic verification, not evidence of faithful internal
reasoning. Gates report baseline and selected scores on the same questions, with
per-regime screening at final accuracy >= 0.50 and verified accuracy >= 0.40.
The inherited recipe's `minimum_correct_and_wrong` field is not used by this
screen; downstream confidence feasibility remains a separate decision.

## Recipe and logs

One GPU, AdamW LR 1e-4, warmup 100, batch 8, accumulation 4, block cap 256.
The longest prepared frame is 193 tokens, so no training trace is truncated.
Training defaults to FP16; the notebooks choose BF16 only on Ampere or newer
devices that report support. T4 uses FP16. This does not alter the earlier run's
recorded BF16 precision. Evaluation is greedy FP32, up to 256 new tokens.

Validation runs at step 0 and every 400 successful updates. Checkpoints save every
200 attempts, at milestones 1,000/2,000, and at a controlled stop. Training,
validation, token generation progress and checkpoint events always stream to the
notebook and `last-console.log`. A full checkpoint preserves optimizer, scheduler,
scaler, RNG, cursor, selection and histories. Resume checks the same arm, recipe,
data, implementation and runtime signature.

`artifacts/generated_selection.json` contains free-generation accuracy and
teacher-forced diagnostics. The five column-state fields measure B1/B2 borrow,
units, tens and hundreds digit NLL/top-1 against the **same gold column trace for
both arms**. They are conditional diagnostics, not free-generation accuracy.
`numeric_losses.csv` measures the final R1 result tokens: in a column trace these
follow the correct `Digits`/`V` fields, making them copy-conditioned. Do not treat
that low loss as proof that the model independently computed the arithmetic.

Final outputs include loss curves, full history, `digit_repair_report.json`,
`gate_report.json`, baseline/selected predictions on both gates, and a selected
model export. Preserve `checkpoints/latest.pt` separately for full-state resume;
the selected model export contains weights and lineage, not optimizer state.

## Colab or Kaggle

Use the single private kit `dist/grast-digit-subtraction-v1.zip`; it includes source
weights, tokenizer, both arms' prepared data, recipe, and the matching package
wheel. Keep it private. Its hashes are pinned in the generated notebooks and local
receipt `experiments/digit_subtraction_validation_20261202.json`.

1. Import `notebooks/digit_subtraction_kaggle.ipynb` or
   `notebooks/digit_subtraction_colab.ipynb`. Enable one GPU. Kaggle: add the kit as
   a private dataset input; an intact ZIP or Kaggle-expanded directory both work.
   Colab: upload the kit or set `KIT_PATH` to its location on mounted Drive.
2. Leave `ARM='digit'`, `SMOKE_ONLY=True`, `RESUME=''`. Run through training and
   check the printed two-update smoke report. No final gate runs at this point.
3. Set `SMOKE_ONLY=False` and `RESUME` to the printed `checkpoints/latest.pt`.
   Rerun the training cell without changing the arm, precision, recipe or budget.
   This resumes the original 2,000-update schedule, rather than restarting it.
4. Run the export cells after `status='completed'`. Download the selected model
   and summary ZIP; keep the full checkpoint if interrupted or resuming later.
   Kaggle working files are temporary: preserve outputs before leaving the session.
5. For the matched control, start separately with `ARM='control'` and `RESUME=''`,
   then follow the same smoke/resume/export steps. Keep both arms' outputs.

Return the selected model and summary from the completed digit arm for an audit.
The optional control permits a more informative comparison; neither arm opens the
reserved confidence cohort automatically. Long training has not been run locally
or launched on your cloud account as part of this handoff.

## Local reproduction

Local handoff checks passed: 1,094 regression tests; byte-identical data regeneration;
exact tiny CPU checkpoint continuation; installed-wheel kit verification; and both
notebooks' smoke/resume/export cells exercised with a tiny model on local CUDA.
The real 46,148,096-parameter model completed two FP16 updates with zero AMP skips
on an RTX 4060 Laptop GPU and saved a full checkpoint. No production gate or full
training was run. These checks reuse local dependencies and do not substitute for
an actual Colab/Kaggle run.

Kit SHA256:
`0a359b82941ada8873203c9c20d8045c0907b1a2de26a248a6d8fd55780c1b92`.
The ZIP has 15 checksummed payloads plus its manifest and is 188,742,331 bytes.

The committed data config pins the parent manifest, diagnosis plan, tokenizer and
source checkpoint. Recreate the prepared data with:

```powershell
python -m llm_scratch.digit_subtraction.data --config configs/data/digit_subtraction.json --parent-root artifacts/arithmetic-repair-v1/data-v2 --diagnostic-plan artifacts/subtraction-diagnosis/v1/plan.json --tokenizer artifacts/checkpoints/arithmetic-repair-2000-selected-2000/tokenizer --output artifacts/digit-subtraction-v1/data
```

Choose a new output directory if it already exists. Dataset fingerprint:
`b5b41cadea6e70d302eea2e1b5ff5bad215335f240e97e453ea1b72d78522491`.
The committed protocol is `experiments/digit_subtraction_protocol_20261202.json`.

Historical packages, receipts, checkpoints, banks and the WP11 freeze remain
unchanged. The current package has new modules and a different implementation
fingerprint; strict reproduction of an old package-frozen audit must use that
audit's original kit or checkout. Re-running an old strict audit against the new
implementation is not a valid historical reproduction.

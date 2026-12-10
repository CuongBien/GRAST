# Balanced arithmetic v1: training handoff

The user has completed the run. See the
[completed result review](balanced_arithmetic_completed.md). This original handoff
and its frozen protocol remain unchanged by the gate outcomes.

This combined repair experiment follows the
[digit/control comparison](digit_subtraction_matched_control.md). It targets addition
retention and wording transfer while retaining column subtraction. Its effectiveness
has not yet been measured. It changes multiple curriculum factors and the learning
rate; it is not a single-factor or equal-compute ablation.

## Frozen design

Warm-start the digit-selected step-2,000 model, SHA256
`cce2f17510b7712c24f69d75769c5849d91bd0c75fcb15b0eecc9dfe451d9e47`.
Keep the 46,148,096-parameter architecture and BPE tokenizer. Start fresh optimizer,
scheduler, scaler, RNG and cursor. Never resume a digit/control full checkpoint
into this stage.

Both operations now receive column supervision. Addition explicitly models carry,
column totals, result digits, recomposition and the final equation. Subtraction
keeps the prior signed magnitude/borrow trace. Example addition:

```text
S = +; H = 86; L = 168.
C1 = 1; U = 6 + 8 + 0 = 14; D1 = 4.
C2 = 1; T = 8 + 6 + 1 = 15; D2 = 5.
C = 0 + 1 + 1 = 2.
Digits = 2 5 4; V = 254.
R1 = 86 + 168 = 254.
```

Training replays the original training fact groups with six prompt forms. Operand
orders alternate across forms; subtraction is recomputed for the actual order.
No observed gate fact is added to training. Two additional forms teach the
previously observed first-number/second-number phrasing and increased/decreased-by
instructions. The old "unseen wording" is therefore **now a trained form**, not
an unseen-wording success claim.

| Training component | Count |
| --- | ---: |
| Whole questions | 9,216 |
| Unique digit cells | 800: addition/subtraction, digits 0-9, incoming 0/1, two forms |
| Unique examples | 10,016 |
| Virtual slots per epoch | 12,288: 9,216 whole + 3,072 cyclic atomic slots |
| Atomic slot fraction | 25% |
| Supervised token share per virtual epoch | 53.24% addition / 46.76% subtraction |

The 3,072 atomic slots repeat 800 unique cells. Equal question counts alone did
not balance the previous digit arm's short addition and long subtraction targets.
Here the token allocation is checked to stay within 40-60% for each operation.
Actual consumed token counts by operator are logged on every update and stored
in checkpoint-owned history; AMP-skipped windows can be excluded during audit.

One GPU, FP16, batch 8, accumulation 4, AdamW LR **3e-5**, warmup 100,
**2,000 successful updates**, validation every 400, saves every 200 attempts and
milestones 1,000/2,000. The lower learning rate is fixed before generation from
the production source. The block cap is 256; the longest prepared frame has 212
tokens, with no truncation. Generation uses greedy FP32, up to 256 new tokens.

## New evaluation facts and wordings

| Partition | Questions | Unordered fact groups | Forms |
| --- | ---: | ---: | --- |
| Selection | 96 | 24 | R1 and trained first/second |
| Final gate | 384 | 48 | Two trained forms and two held-out forms |
| Paired offset gate | 128 | 64 | R1, both operators, 16 bases x four views x two operators |

Fresh group selection excludes all indexed prior recovery training groups, the
parent train/selection/gate, previous diagnosis exclusions, old offset probes and
all current atomic/intermediate whole-pair groups. Partitions are disjoint by the
unordered pair, across operators, operand order and wording. Both operators can
reuse a pair inside one partition. Subtraction directions are balanced within
each fresh band/partition. No old gate is regenerated or used to choose weights.
Fresh whole evaluation excludes equal operands, so zero-difference subtraction
performance is not measured here.

The small-small fresh pool has only **19 available non-equal pairs** after these
exclusions; four are selected for selection and eight for the gate. Its scope is
limited by the remaining pool. Other pool sizes are recorded in the manifest.
Earlier language pretraining and unindexed intermediate exposure are not certified
absent. Atomic digit primitives are intentionally shared; this is not a test of
unseen primitive arithmetic.

Two new forms occur only in the final gate:

- `heldout_pair`: asks for the sum/difference of an ordered pair.
- `heldout_operands`: specifies left/right operands and the operation name.

Each held-out form has 96 questions, balanced between addition and subtraction.
These are two controlled wording families, not a general natural-language or
GSM8K benchmark. The paired views are `(a,b)`, `(a+100,b+100)`, `(a+100,b)` and
`(a,b+100)`; addition changes its result under offsets while common subtraction
offsets preserve the difference. Repeated forms, operators and views share facts
and must not be counted as independent replications.

Selection ranks the **minimum final accuracy across regimes and selection forms**,
then macro final, then macro verified accuracy, with the earliest tie. Final
correctness requires a correct answer and valid native output format. Verification
accepts the exact correct one-line equation or the canonical column trace for the
operation. The final gate reports baseline and selected on the same new questions.
Do not directly compare its percentages with the old 480-question gate.

The joint development screen requires final >= 0.50 and verified >= 0.40 for
**every regime and each held-out wording form**. Gates run only after the fixed
budget, once selection is frozen. They do not choose checkpoints or extend
training. No threshold fitting or reserved-confidence evaluation occurs, even
if this development screen passes. The legacy confidence payloads remain unopened.

Conditional R1 result NLL follows gold `Digits`/`V` fields and is copy-conditioned;
low teacher-forced loss does not establish independent arithmetic computation.
Free-generated final/verified accuracy remains the capability evidence.

## Kaggle or Colab

Use the **new** private kit `dist/grast-balanced-arithmetic-v1.zip`. The previous
digit/control ZIP has another source, data and code and cannot run this stage.
The new kit includes source weights, tokenizer, prepared data, recipe and wheel.
Keep it private. Its identities are pinned in both notebooks.

1. Import `notebooks/balanced_arithmetic_kaggle.ipynb` or
   `notebooks/balanced_arithmetic_colab.ipynb`. Enable one GPU, preferably T4.
   Kaggle: add this new ZIP as a private input (intact or automatically expanded).
   Colab: upload it or point `KIT_PATH` at the ZIP on mounted Drive.
2. Leave `ARM='balanced'`, `PRECISION='float16'`, `SMOKE_ONLY=True`, `RESUME=''`.
   Run through training. Every update, validation, generation progress, operator
   token count and save event streams to the cell and a console transcript.
3. After the two-update smoke passes, set `SMOKE_ONLY=False` and `RESUME` to the
   printed `checkpoints/latest.pt`. Rerun the training cell without rerunning setup.
   Keep the same kit, arm, precision and 2,000-update schedule.
4. At `status='completed'`, run export/download cells. Return
   `balanced-arithmetic-selected_model.pt` and `balanced-arithmetic-summary.zip`.
   Preserve the full `latest.pt` separately for interruption/restart; the selected
   model alone cannot restore optimizer/scaler/RNG/cursor state.

Kaggle working files are temporary; save outputs before leaving. The notebook
uses cuda:0 even if two T4s are available. No cloud job or long local training is
launched as part of preparation.

## Reproduction and verification

Data configuration: `configs/data/balanced_arithmetic.json`. Training recipe:
`configs/training/balanced_arithmetic.toml`. The frozen protocol is
`experiments/balanced_arithmetic_protocol_20261204.json`. Recreate the prepared
data into a new directory with:

```text
python -m llm_scratch.balanced_arithmetic.data --config configs/data/balanced_arithmetic.json --parent-root artifacts/arithmetic-repair-v1/data-v2 --history-root artifacts/digit-subtraction-v1/data --tokenizer artifacts/checkpoints/digit-subtraction-2000-selected-2000/tokenizer --output artifacts/balanced-arithmetic-v1/recreated-data
```

Final dataset fingerprint:
`35600531794d4b34b9cb9fb8573e7bbd73f9dfc33f6821f031c0360592e134c8`.
Local test/smoke, bundle and notebook verification are recorded in
`experiments/balanced_arithmetic_validation_20261204.json`.

All **1,131 tests pass**. The real model completed two local FP16 updates with
zero AMP skips and a complete checkpoint. Data regeneration is byte-identical.
Both notebooks' smoke/resume/export cells pass with a tiny model on local CUDA
FP16; resumed checkpoints match a continuous run exactly. The installed wheel
verifies all 13 kit payloads. These reuse local dependencies and do not constitute
an actual Colab/Kaggle run or a completed capability experiment.

The kit is 188,841,658 bytes. SHA256:
`0562e9ec8ff5952ddce631bf790b3b2a9d1a1caa62fe1510e5d6d8170bfd2a40`.

The current package contains new experiment modules and has a new implementation
fingerprint. Historical strict package-frozen audits must run from their original
kit/wheel or checkout. No old receipts, models, banks, paper, kits or freeze tags
are rewritten to match this package. No capability improvement is claimed before
auditing a completed user training run.

# Operator/role binding v1: training handoff

The user has completed the run. See the
[completed result review](operator_binding_completed.md). This original handoff
and frozen protocol retain their pretraining design; local verification below
describes preparation, not the completed cloud result.

This stage follows the [controlled prompt diagnosis](prompt_binding_diagnosis.md).
The selected-800 source can calculate subtraction on familiar questions, but can
change operations or reverse logical operands under equivalent field layouts.
This experiment teaches explicit interpretation before column arithmetic. Its
effectiveness awaits a completed user-run training result and independent audit.

## Frozen design

Warm-start balanced-selected-800, SHA256
`89694332684f5d273e1a64346f1e732aff1554d13749b59e7731d466f96c7add`.
Keep the 46,148,096-parameter architecture and BPE tokenizer. Initialize a fresh
optimizer, scheduler, scaler, RNG and cursor. Full checkpoints from other stages
must not be resumed into this stage. The protocol is
`experiments/operator_binding_protocol_20261205.json`.

Every whole-question target begins with model-generated interpretation:

```text
Op = -; A = 71; B = 81.
S = -; H = 81; L = 71.
... existing signed subtraction columns ...
R1 = 71 - 81 = -10.
```

`A/B` mean logical left/right, even when the right operand is mentioned first.
Training includes physical field permutations with the same answer, logical-role
swaps with recomputed subtraction answers, and operation swaps on each numeric
pair. Equal operands have one distinct order. Inference supplies only the raw
question and normal `<think>` start; the model must generate the interpretation.
No reference operator, operand, reasoning or answer is prefilled at inference.

| Training component | Count |
| --- | ---: |
| Parent training fact groups, union across operators | 1,445 |
| Whole questions | 91,712 |
| Unique carry/borrow cells | 800 |
| Unique examples | 92,512 |
| Virtual epoch slots, including cyclic atomic replay | 122,283 |
| Supervised token share | 52.807% addition / 47.193% subtraction |

The numeric pairs come only from the previous stage's training partition; no
observed gate fact is added. Each pair is now trained under both operators. The
16 forms comprise R1, symbolic, first/second, ordered pair, and the 12 diagnostic
cue/position/field-order variants. These previously observed forms are deliberately
promoted to training. Success on them is trained-form transfer, not new unseen-form
generalization. Atomic tasks retain their existing targets without interpretation.

One GPU, FP16, batch eight, accumulation four, AdamW LR **3e-5**, warmup 100,
**2,000 successful updates**. Validation every 400 updates, saves every 200 attempts
and at milestones 1,000/2,000. The fixed budget processes 64,000 virtual slots in
the absence of AMP skips, less than one complete epoch; it does not promise every
example is seen. Actual target-token exposure by operator is logged and stored in
checkpoint-owned history, with skipped attempts identified. No automatic extension.

Training uses block size 256. The longest prepared frame is 245 tokens, with no
truncation. Generated selection and final gates use greedy FP32, batch eight,
seed 42, maximum 256 new tokens. Teacher-forced result loss follows gold
interpretation and column fields: it is copy-conditioned, not capability evidence.

## Isolated development evaluation

| Partition | Questions | Unordered fact groups | Forms |
| --- | ---: | ---: | --- |
| Selection | 144 | 12 | Six trained forms |
| Main gate | 864 | 24 | 16 trained forms plus two held-out role forms |
| Paired offset gate | 128 | 64 | R1, both operations, four views per base |

Fresh selection uses two groups per operand-band combination; the gate uses four.
The smallest remaining indexed-fresh pool has seven non-equal small-small pairs;
six are allocated and one remains. The allocation is intentionally smaller than
the preceding stage and cannot support a strong population-level claim. Selection
and gate are disjoint by unordered numeric pair across operation, wording and
operand order. Direction is balanced within each band/partition.

Exclusions include indexed historical training/evaluation, the previous selection,
main/offset gates, diagnostic facts and all current training primitive whole-pair
groups. Protected confidence groups are checked in whole and atomic training.
Earlier language pretraining and unindexed intermediate exposure are not certified
absent. Equal-operand subtraction is not evaluated on these fresh partitions.

The two new held-out forms describe left-hand/right-hand values in a sentence,
in either physical order, and occur only in the final gate. They are a controlled
role-wording family, not an unrestricted language or GSM8K benchmark. Repeated
wordings/operators/views share facts and are not independent replications.
Compare source and selected on this same cohort; overall percentages are not
directly comparable with the earlier 384- or 480-question gates.

Checkpoint selection ranks the **minimum final accuracy across regimes and
selection templates**, then macro final accuracy, then macro arithmetic-verified
accuracy, earliest tie. The initial source at step zero is eligible. Interpretation
syntax does not determine the rank. Final gates run only after the fixed budget
and frozen selection; they never select weights or extend training.

Primary correctness uses the same rule for source and selected: correct final
answer plus valid native output format. Arithmetic verification accepts the exact
correct one-line equation or canonical column body. A recognized interpretation
prefix is removed before checking that body and scored separately, even when its
values are wrong. Report prefix coverage, jointly correct `Op/A/B`, and joint
interpretation/arithmetic verification. A source response without the new prefix
can still earn full primary and arithmetic-verification credit. Strict canonical
trace verification can reject semantically valid commuted addition; primary
accuracy remains separate.

The joint development screen requires final >= 0.50 and arithmetic verified >= 0.40
for every regime and each new held-out form. Passing would not itself authorize
confidence claims. No confidence threshold is fitted and reserved confidence
payloads remain unopened. This is a combined curriculum repair, not a single-factor
or equal-compute comparison with earlier stages.

## Colab or Kaggle

Use the new private kit `dist/grast-operator-binding-v1.zip` with
`notebooks/operator_binding_colab.ipynb` or
`notebooks/operator_binding_kaggle.ipynb`. The kit includes source weights,
matching tokenizer, prepared data, recipe and its exact wheel. Old kits have
different source/data/code and cannot run this stage. Both notebook identities
are pinned after bundle creation.

1. Enable one GPU. Colab: upload the new ZIP or set `KIT_PATH` to its location on
   mounted Drive. Kaggle: add it as a private input; intact and expanded layouts
   are supported.
2. Keep `ARM='binding'`, `PRECISION='float16'`, `SMOKE_ONLY=True`, `RESUME=''`.
   Run through training. Every update, validation, generation progress, token
   exposure and checkpoint event streams to the cell and console transcript.
3. After two successful smoke updates, set `SMOKE_ONLY=False` and `RESUME` to the
   printed `checkpoints/latest.pt`. Rerun the training cell without rerunning
   setup. The schedule remains 2,000 updates; this continues the same experiment.
4. After `status='completed'`, export/download both
   `operator-binding-selected_model.pt` and `operator-binding-summary.zip`.
   Preserve the complete `latest.pt` separately for interruptions. Selected
   weights cannot restore optimizer/scaler/RNG/cursor state.

Kaggle working files are temporary; preserve outputs before leaving. Use cuda:0
even if more GPUs are listed. Logs are always printed. The user performs the full
cloud training; preparation runs only bounded local verification.

## Reproduction

```text
python -m llm_scratch.operator_binding.data --config configs/data/operator_binding.json --parent-root artifacts/balanced-arithmetic-v1/data-final --tokenizer artifacts/checkpoints/balanced-arithmetic-2000-selected-800/tokenizer --output artifacts/operator-binding-v1/recreated-data
```

Dataset fingerprint:
`bec7633435a40abb7d2adb31bdc95179ba7a07a9d45e8b5b8f5b94870a1fad71`.
The final prepared dataset is `artifacts/operator-binding-v1/data-paired-final`.
Earlier `data-final`/`data-repeat` directories are preliminary, superseded drafts;
they are not the frozen dataset or kit payload.

The new experiment modules change the implementation fingerprint. Historical
strict package-frozen audits must use their original wheel/kit/checkout. Existing
models, banks, receipts, kits, paper and freeze tags are preserved.

## Local verification

All **1,173 tests pass**, including nine new interpretation/data/resume/bundle
checks. Ruff and formatting pass. The six final data files regenerate byte-for-byte.
The installed wheel verifies all 13 kit payloads and matches implementation
fingerprint `8cf0a44fef5c9e0f667febfef92f3923f3133a5282dce856e1f6c045604d707d`.
Implementation and protocol were committed as `7562e51` before production inference.

Both notebooks' actual train/resume/export cells pass locally with a tiny CUDA
FP16 model. Complete resumed checkpoints match continuous four-update runs
exactly, and final gates wait for the tiny fixed budget. These checks reuse local
dependencies; cloud acquisition, install and download cells were not executed.
Repeat the interface check with:

```text
python scripts/verify_operator_binding_notebooks.py --tiny-inputs artifacts/t-ds-binding-focused-final --installed artifacts/operator-binding-v1/wheel-installed-final --output artifacts/operator-binding-v1/repeated-notebook-interface
```

Kit size: 197,680,595 bytes. SHA256:
`1b6ee8fd45e7f4b881eb1ad0ad90473029e3540ebc79c28c93709f7820abe6ab`.
Its manifest SHA256 is
`d583d30f423ce0173a091b53dc390e903d66348b70fc44764526335809abe07f`.
Both notebook setup cells pin these identities.

The real 46,148,096-parameter model also completes two local FP16 updates with
zero AMP skips and 9,435 optimized target tokens. Its complete checkpoint reloads
with optimizer, scheduler, scaler, RNG and cursor state. All 144 initial-selection
prompt hashes match raw-question native prefixes. Only the initial selection is
generated; the production main/offset gates are not evaluated. These two updates
verify execution, not improved capability. The full 2,000-update cloud run remains
for the user. Evidence: `experiments/operator_binding_validation_20261205.json`.

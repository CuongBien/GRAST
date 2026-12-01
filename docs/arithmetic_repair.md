# Arithmetic repair v1 - training handoff

The user has since completed the repair arm. See the
[completed result review](arithmetic_repair_completed.md); the protocol below
records the original handoff and remains unchanged.

This experiment follows the 1 December model-failure diagnosis. It addresses
mixed operand bands, three-digit prompt numbers and dependence on the R1 wording.
It is a fixed-budget development experiment; improvement is not yet established.

## Data and boundaries

Operands span 1-30, 31-99 and 100-199. The six unordered band combinations each
have addition and subtraction, making 12 equally weighted regimes. Subtraction
facts are balanced between negative and nonnegative results within each regime.

| Partition | Examples | Facts per regime | Instruction forms |
| --- | ---: | ---: | --- |
| Train | 6,144 | 128 | Four: R1, symbolic, compute, instruction |
| Selection | 192 | 4 | The same four forms |
| Final development gate | 480 | 8 | Four familiar forms plus one unseen wording |

An unordered operand pair defines a fact group: swapping operands, changing the
operation or rewording the question cannot move that pair between partitions.
Multiple operations/templates can reuse a group inside a partition; the 192/480
examples are not independent questions. The prepared selection has 48 distinct
groups and the gate has 92. All 200 old WP09 benchmark questions' opaque fact
groups, plus the prior diagnosis's groups, are excluded from all new partitions.
Only the answer-free WP09 index is read; old reserved questions/references are not.

Selection/gate also exclude all fact groups in the old recovery training file.
Earlier curriculum/intermediate computations and language-pretraining exposure
are not certified absent. These remain development splits, not a new scientific
held-out confidence evaluation. No threshold is chosen from this experiment.

Dataset fingerprint:
`b25275c7c03410e5470ae8eb65e9dcba43ef6a5342ba07c5a5ea5620027f7f97`.
The local prepared data are under `artifacts/arithmetic-repair-v1/data-v2`.
The source generation config is `configs/data/arithmetic_repair.json`.

## Training design

Both arms warm-start the same original selected900 model:
`6b24c29a7be8b4700bbd92b6e1d87e88e64e670fe2378437b18dc97abd8d4a97`.
They start fresh optimizer, scheduler, scaler, RNG and data cursor. Architecture
and tokenizer are unchanged. No previous optimizer is silently restored.

- Default `repair`: all 12 regimes, 6,144 training examples.
- Optional `control`: only small-small and medium-medium addition/subtraction,
  2,048 examples, retaining all four training wordings.
- Both use the identical selection/gate data, source weights and 2,000-update
  recipe. Comparing these arms tests range coverage with wording shared by both;
  equal updates do not imply equal target tokens, epochs or compute.
- One GPU, batch 8, accumulation 4, block cap 128, AdamW LR 1e-4, warmup 100,
  FP16 by default or BF16 when selected before starting. No truncation.
- Validate and save every 200 successful updates; retain milestones 1,000/2,000.
- Selection ranks macro canonical-verified accuracy across regimes, then worst
  regime verified accuracy, then macro final accuracy; keep the earliest tie.
- Generate the final development gate only after the fixed budget is completed.
  Its outcomes cannot change the selected checkpoint.

Full checkpoints preserve optimizer/scheduler/scaler/RNG/cursor and histories.
Resume requires the same arm, recipe, code, data and runtime signature.
The first two-update smoke uses the original 2,000-update schedule. To finish,
resume its `latest.pt`; do not change `max_steps` from 2 to 2,000.

## Logs and outputs

Training, validation, decode, checkpoint and completion events are always printed
with flushing. Notebook subprocess output streams to the cell and a transcript.
There is no quiet training mode.

Besides normal loss curves and CSV/history, generated validation records include:

- Macro and per-regime final/verified accuracy; worst-regime verified accuracy.
- Accuracy per instruction template.
- Conditional first-equation-result token NLL/top-1 accuracy, separate from
  all-target NLL in `numeric_losses.csv` and `generated_selection.json`.

The numeric loss still uses teacher forcing and must be read with free-generation
accuracy. A correct final with an incorrect canonical trace cannot improve the
verified checkpoint-selection score.

At completion the source checkpoint and selected checkpoint are evaluated on the
same development gate. Reports retain their separate metrics. The capability
screen checks every regime against final >=0.50 and canonical verified >=0.40;
unseen-wording accuracy is reported separately. Passing this screen does not
establish calibrated confidence or authorize an automatic extension/evaluation.

## Colab or Kaggle

Use `notebooks/arithmetic_repair_colab.ipynb` or
`notebooks/arithmetic_repair_kaggle.ipynb`, together with the local
`dist/grast-arithmetic-repair-v1.zip` and its receipt. The single ZIP includes the
source weights, tokenizer, data, recipe and pinned wheel; no separate model upload
is required. It is a private training handoff, not a public release.

1. Enable a GPU. On Kaggle, add the kit as a private input; ZIP and automatically
   expanded layouts are both supported. On Colab, upload the kit or set its path.
2. Keep `ARM='repair'`, `SMOKE_ONLY=True`. Run the cells through the smoke.
3. Set `SMOKE_ONLY=False`, set `RESUME` to the printed full `checkpoints/latest.pt`
   path and rerun the training cell. Keep precision/runtime unchanged.
4. After `status='completed'`, download the selected model and summary ZIP.
   Keep the full checkpoint separately for resume. A selected export is inference
   only; it has no optimizer/scaler/cursor.
5. If running the optional control, start again from the original kit source
   with `ARM='control'` and empty `RESUME`. Its output directory is separate.

Colab writes runs to Drive. Kaggle writes under `/kaggle/working`; Save Version
with outputs before the session disappears. Keep at least 6 GiB free. Cloud T4/A100
execution is performed by the user; local verification is not a claim that these
new notebooks have already run on either cloud platform.

## Local commands and validation scope

```text
python -u -m llm_scratch.arithmetic_repair.runner --config configs/training/arithmetic_repair.toml --prepared-root artifacts/arithmetic-repair-v1/data-v2 --tokenizer TOKENIZER --source-checkpoint SOURCE --device cuda --stop-after 2
```

CPU tiny behavioral tests cover full continuous/stop/resume equality, arm mismatch,
late gate evaluation, exact earliest selection, protected facts, wording isolation,
data tampering, bundle checksums and unsafe archives. A real 46M local FP16 smoke
completed two updates with zero AMP skips, full checkpoint export and no gate
evaluation. The initial selection is 12/192 on this newly defined development
workload; two smoke updates do not establish any capability improvement.

The full training budget and optional control arm have not been run locally.
The old paper, archived kits and `wp11-local-freeze-20261201` remain frozen.
Package source has changed for the new runner, so the old runtime fingerprint
audit applies to its original freeze checkout/installed kit, not this new branch.
No remote push, cloud launch or new reserved-confidence scoring is performed.

Final local verification: 1,066 tests passed in 340.05 seconds; repository lint
and format checks passed. The target-installed wheel imports independently of
the source package and completes a four-update tiny control run with a final
gate. Both notebooks compile all seven code cells; their training/resume/export
cells also pass a tiny local interface simulation. Cloud acquisition/install
cells and actual cloud training have not been executed.

The local kit is 188,045,099 bytes, SHA-256
`8dcd2c4c2f3d904ae861eb5d7b8179f7045c58a3ef921efd7611d99ea5b3f2bb`.
Detailed evidence: `experiments/arithmetic_repair_validation_20261201.json`.

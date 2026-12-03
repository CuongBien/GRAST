# Matched control: Colab/Kaggle handoff

The control has since completed. See the
[verified matched comparison](digit_subtraction_matched_control.md). The original
handoff below is retained without changing its frozen training settings.

The completed digit arm improved structured subtraction but regressed on some
addition and unseen-wording questions. This handoff runs the **control already
specified in the original protocol**, using one-line whole-problem reasoning.
It does not introduce a new corpus, source, selection criterion or training budget
after observing the digit results.

## Use the existing input

Reuse `dist/grast-digit-subtraction-v1.zip`, or the same private Kaggle dataset
input used for the digit run. It already contains both arms, the source model,
tokenizer, recipe and matching wheel. No replacement ZIP or weights upload is needed.

ZIP SHA256:
`0a359b82941ada8873203c9c20d8045c0907b1a2de26a248a6d8fd55780c1b92`.

Use either dedicated notebook:

- `notebooks/digit_subtraction_control_kaggle.ipynb`
- `notebooks/digit_subtraction_control_colab.ipynb`

These start with `ARM='control'` and fixed `PRECISION='float16'`. The training
cell rejects another arm or precision. Prefer the same one Tesla T4 / cuda:0
configuration used by the completed digit run. A runtime that exposes two T4s is
fine; the runner uses only cuda:0. Record any runtime or hardware differences.

Both arms warm-start **arithmetic-repair selected step 2,000**, SHA256
`821e454769d90653106ada723c2fee8ef28bfd414216421a105e6f20c1d7c657`.
Do not use the newly trained digit model (`cce2f175...`) as control initialization
and do not resume a digit checkpoint. Kit checksums and checkpoint contracts guard
against replacing the source or mixing arms.

## Run and return results

1. Import the control notebook and enable GPU. Kaggle: keep the existing private
   kit input; automatic discovery accepts an intact ZIP or expanded kit directory.
   Colab: mount Drive and upload the same ZIP, or set `KIT_PATH` to its Drive path.
2. Leave `SMOKE_ONLY=True`, `RESUME=''`, and run through the training cell. It
   runs two successful updates on the original 2,000-update schedule and prints
   the report and `checkpoints/latest.pt` path. The final gates do not run yet.
3. In the live notebook, set `SMOKE_ONLY=False` and set `RESUME` to that CONTROL
   checkpoint path. Rerun the training cell. Do not rerun setup immediately before
   resuming because setup resets these settings. Keep arm, precision, kit and budget.
4. After `status='completed'` at step 2,000, run export/download cells. Return:
   `digit-control-selected_model.pt` and `digit-control-summary.zip`.
   Outputs live under `control/export`, separate from the digit arm's files.
5. Keep `checkpoints/latest.pt` for full-state restart if interrupted. Kaggle
   working files are temporary; save outputs before leaving the session. The
   selected model export alone cannot restore optimizer/RNG/data-cursor state.

Every training, validation, generation-progress and checkpoint event streams to
the cell and `last-console.log`. No quiet training mode is enabled. No runtime
change, cloud sign-in, cloud job or long local training is launched by this handoff.

## Fixed comparison

| Item | Both arms |
| --- | --- |
| Architecture / tokenizer / source | Identical to the original digit kit |
| Whole training examples | Same 6,144 questions, 12 regimes and four wordings |
| Atomic examples | Same 400 unique digit/borrow cells, cyclically sampled |
| Virtual training slots | 8,192; 25% atomic slots |
| Seed / budget | 42 / 2,000 successful updates |
| Optimizer schedule | AdamW LR 1e-4, warmup 100, batch 8, accumulation 4 |
| Precision | FP16 training; greedy FP32 evaluation |
| Selection | Same 96 known development questions; every 400 updates |
| Ranking | Macro final, worst-regime final, macro verified; earliest tie |
| Final gates | Same 480 old questions and 128 paired-offset questions |

The control difference is the **whole-problem subtraction target**: it retains
the one-line equation. Addition and atomic-cell supervision are identical. Both
arms' gold evaluation references permit a correct canonical one-line or column
trace, so control does not have to emit a column trace to earn verified credit.

After downloading the completed control run, compare source/digit/control on
overall and per-regime final/verified accuracy, addition/subtraction, each wording,
the four offset views, and paired newly-correct/regressed counts. Report optimized
target tokens and wall time alongside accuracy. Equal updates do not mean equal
supervised tokens or compute, and a single-seed comparison does not establish
statistical or causal certainty. The control is run after observing digit results;
its arm and shared recipe were defined before those results.

Keep the original per-regime screen (final >= 0.50, verified >= 0.40), without
extending the budget or selecting another checkpoint after seeing the gates.
The now-observed gates remain development data. Primitive overlap with some
small-range development facts remains as documented in the original protocol.
No confidence threshold, calibration or reserved-confidence evaluation is run.

## Local validation

The real 46,148,096-parameter control completed two FP16 updates on local CUDA,
with zero AMP skips and a complete saved checkpoint. Its initial selection score
is 55/96, matching the shared source. No full control capability result is claimed.

Both notebooks' smoke -> resume -> export cells ran with a tiny model on local
CUDA FP16. Their four-update full checkpoints match a continuous run exactly,
including model, optimizer, scheduler/scaler, RNG, cursor, contract and histories.
This reuses local dependencies; cloud acquisition/install/download cells have
not been executed on Colab/Kaggle in this handoff.

Twenty-three focused tests pass. During this work, two previous resume tests were
strengthened to assert the comparator's result instead of merely calling it.
The corrected comparisons pass for both arithmetic and digit workflows. Training
implementation and its package fingerprint remain unchanged; the earlier full
regression suite is not claimed as rerun. The original digit notebooks still
rebuild byte-for-byte, and the original kit remains unchanged.

Validation receipt: `experiments/digit_subtraction_control_handoff_20261204.json`.

Rebuild the control notebooks with the original pinned kit identities:

```text
python scripts/build_digit_subtraction_notebooks.py --arm control --kit-sha 0a359b82941ada8873203c9c20d8045c0907b1a2de26a248a6d8fd55780c1b92 --manifest-sha f2b2f0c726d1026a286fdfd670b3797dc36842ba53e430666af1e0192e59ce04
```

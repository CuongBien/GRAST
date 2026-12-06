# Context checkpoint 400: development sample-bank pilot

Protocol frozen on 2026-12-07, before sampling. This follows the contextual arithmetic
result review; it does not replace the original WP08/WP09 bank or paper evidence.

The question is whether sampling can recover remaining arithmetic failures and whether
numeric plurality preserves those gains. No confidence model or threshold is fitted.

## Fixed scope

- One 46,148,096-parameter checkpoint: contextual selected step 400,
  SHA-256 `0bbddc083d908581b1dde6034000d518c133f4a4933d4f80f008b71d877b3e29`.
- Tokenizer fingerprint `49187f5c5a806801ae6fc86cce7a9e6ca26d54d81cc989b361bbc76724abada3`.
- Library fingerprint `ce676e0c5b9bd7a05db55fe3083561b0a1f74e557cb9b75377e80f745ddc61a5`.
- Core: 24 questions, selected by metadata/hash seed 42, without inspecting outputs.
  Each of six operand-band combinations has both numeric directions and both operations;
  every one of the twelve gate forms occurs once for each operation.
- Diagnostic: four source-correct/selected-wrong offset subtraction cases, hash-selected
  with distinct probe bases preferred. This is an outcome-conditioned panel. Never pool
  it with core accuracy or describe it as a random/generalization estimate.
- All question facts/forms are reused observed development, even though facts were
  excluded from training. This pilot supplies no heldout efficacy estimate.

## Sampling and replay

`configs/experiments/context_sample_bank_pilot.json` fixes FP32, deterministic PyTorch,
one CPU thread, trial seeds `[42,43]`, batch size 8, maximum 384 generated tokens,
temperature 0.8, top-k 40, top-p 0.95, and 16 ordered candidates per question/trial.
The budget is 896 sampled candidates, 28 separate greedy completions, and 32 repeat-probe
completions: at most 956 completions / 367,104 generated tokens. No training is performed.

The repeat probe generates the first question's first batch for both trials twice and
checks all stored tokens and raw log probabilities exactly, including agreement with
the matching prefixes in the full bank. This tests this hardware/layout, not universal
cross-device determinism. A trial uses a private RNG per question/batch, derived from
checkpoint SHA, question ID, trial seed and batch start. Rows share their batch stream;
changing the layout can change draws.

The existing strict sample-bank format retains generated text, IDs, canonical numeric
answers, format validity, finish reason, token counts, raw FP32 model log probabilities,
and checkpoint/tokenizer/runtime/source metadata. These probabilities precede sampling
filters and are not calibrated probabilities of correctness. EOS counts; padding does not.
The manifest is committed last and validates the full ordered candidate grid.

Fixed-K policies at K=1,2,4,8,16 replay the same prefixes. Numeric plurality excludes
invalid answers, keeps them in cost/denominators, and breaks ties by earliest observed
answer class. It chooses that class's first representative. Sampled K=1 is distinct from
greedy. Numeric majority accuracy and native-format-valid representative accuracy are
reported separately, alongside empirical prefix coverage, verified coverage, token costs,
and wrong answers with at least 80% observed agreement (descriptive only, no stopping rule).

Question IDs and source labels are neutral across panels. Gold references, panel labels,
source/selected correctness and scoring outputs remain outside the bank and replay.
The API supplies only observed prefixes to policy decisions. This is a cooperative
research boundary, not an OS security boundary. Scoring opens references after the bank
and replay manifests have been committed and verified. No reserved confidence payload
is used, and no calibration or threshold decision is made here.

## Reproduce locally

Use the WP02 CUDA environment with the frozen selected400 assets and contextual data.
From the repository root:

```powershell
.venv/Scripts/python.exe scripts/context_sample_bank_pilot.py prepare
.venv/Scripts/python.exe scripts/context_sample_bank_pilot.py run --device cuda
.venv/Scripts/python.exe scripts/context_sample_bank_pilot.py verify
```

`run` also prepares automatically when no freeze exists. Logs stream to the terminal and
`artifacts/context-sample-bank-pilot/v1/run.log.jsonl`. Artifacts include the frozen
selection, config snapshot, source input hashes, runtime/Git metadata, immutable bank,
repeat banks, greedy outputs, gold-free replay, scored outputs and `report.json`.
A committed matching bank can be reused after interruption; an incomplete directory
without a manifest is intentionally rejected and must be retained/renamed before a
fresh attempt. Existing generation receipts are verified instead of resampling. The
script/config/selection cannot change after freezing.

Report core and diagnostics separately, with the question denominator and each seed
visible. Seed results share questions and do not create independent question samples.
Offline prefix token costs are not online latency or VRAM measurements. A stronger
development result still requires a new protected evaluation design before efficacy
claims or confidence calibration.

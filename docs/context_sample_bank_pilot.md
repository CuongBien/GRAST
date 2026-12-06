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
research boundary, not an OS security boundary. References are hashed at freeze/preflight;
scoring parses their labels after the bank and replay manifests have been committed and
verified. No reserved confidence payload
is used, and no calibration or threshold decision is made here.

## Reproduce locally

Use the WP02 CUDA environment with the frozen selected400 assets and contextual data.
From the repository root:

```powershell
.venv/Scripts/python.exe scripts/context_sample_bank_pilot.py prepare
.venv/Scripts/python.exe scripts/context_sample_bank_pilot.py run --device cuda
.venv/Scripts/python.exe scripts/context_sample_bank_pilot.py verify
.venv/Scripts/python.exe scripts/analyze_context_sample_bank_pilot.py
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

## Completed local result — 2026-12-07

The technical acceptance passes: 896 sampled candidates, 28 separate greedy completions,
32 repeat-probe completions and 280 fixed-K decisions. All 896 sampled candidates end
with EOS and pass native-format validation; none is truncated. The bank contains 218,960
generated tokens, including EOS and excluding padding. Two repeated 16-candidate probe
banks have identical fingerprints, tokens and raw log probabilities, and match the
corresponding full-bank prefixes exactly. All 28 greedy outputs match the previously
audited selected400 outputs token-for-token.

The full execution generated 232,477 tokens across 956 completions when greedy and repeat
probes are included. All 67 relevant pilot, bank, replay and visible-stage tests pass
(9.68 seconds); Ruff lint and format checks pass. The complete repository test suite was
not rerun because the library implementation is unchanged. Re-scoring the stored bank
reproduces `report.json` byte-for-byte. Dataset checksums, all 28 numeric answers,
training/protected-group exclusions and the original `main`/WP11 freeze were checked.

Hardware: RTX 4060 Laptop GPU, FP32, PyTorch 2.9.1+cu128 / CUDA 12.8, Python 3.11.16.
The pipeline took 1,736.50 seconds (about 28 min 56 sec), including repeat probes,
generation, integrity checks, replay and greedy. This is end-to-end pipeline wall time,
not an online policy latency benchmark. Generation started at clean local commit
`70fa68c9fb715416942e6040537ec1c2a426a7d7`; subsequent changes add only analysis/docs/evidence.

### Metadata-selected core: 24 questions

Greedy is **23/24 (95.83%)**, with 23 matching accepted arithmetic traces. Every sampled
K and both seeds give the same 23/24 primary accuracy, empirical coverage and verified
coverage. There is no observed accuracy benefit from increasing K on this panel.

| K | Primary accuracy, seed 42 / 43 | Coverage, seed 42 / 43 | Prefix tokens, seed 42 / 43 |
| --- | --- | --- | --- |
| 1 | 23/24 / 23/24 | 23/24 / 23/24 | 5,732 / 5,773 |
| 2 | 23/24 / 23/24 | 23/24 / 23/24 | 11,464 / 11,505 |
| 4 | 23/24 / 23/24 | 23/24 / 23/24 | 22,928 / 23,010 |
| 8 | 23/24 / 23/24 | 23/24 / 23/24 | 45,856 / 46,061 |
| 16 | 23/24 / 23/24 | 23/24 / 23/24 | 91,876 / 92,122 |

K=1 here is stochastic, not greedy. K=16 costs about 16 times the K=1 generated tokens
without changing accuracy. Costs are sums over the same 24 questions for each trial.
The 23 solved questions have all 32 sampled draws correct; the remaining question has
zero correct draws. There are 736/768 final-correct and jointly verified core candidates.

### Outcome-conditioned regressions: four questions

Greedy is **0/4**, as expected for this deliberately selected regression panel. These
are diagnostic results and must not be pooled with the core or presented as population
accuracy. Numeric majority and native-format-valid representative accuracy coincide
throughout this run.

| K | Primary accuracy, seed 42 / 43 | Coverage, seed 42 / 43 | Prefix tokens, seed 42 / 43 |
| --- | --- | --- | --- |
| 1 | 2/4 / 1/4 | 2/4 / 1/4 | 1,090 / 1,096 |
| 2 | 2/4 / 1/4 | 2/4 / 1/4 | 2,187 / 2,193 |
| 4 | 2/4 / 1/4 | 3/4 / 3/4 | 4,374 / 4,380 |
| 8 | 2/4 / 1/4 | 3/4 / 3/4 | 8,741 / 8,747 |
| 16 | 1/4 / 2/4 | 4/4 / 3/4 | 17,476 / 17,486 |

There are 43/128 final-correct candidates, of which 30 match an accepted trace with
correct interpretation. At K=16, four of eight question/trial groups contain a correct
candidate but choose a wrong plurality answer. In one trial K=1 is correct and K=16
becomes wrong. Two question/trial groups have a wrong answer with 15/16 agreement.
More draws increase available correct answers here, but do not reliably select them.

### Five observed failure cases

All 896 sampled interpretations identify the operation and operands correctly. The
remaining failures first diverge later in the visible arithmetic trace. The table
counts final-correct candidates out of 16 in each seed, and compares each generated
trace with the source-compatible canonical trace. A first visible difference describes
stored text; it is not a claim about the model's hidden computation. This visible-stage
analysis is a post hoc diagnostic and does not change the frozen policies or question set.

| Expression | Gold | Greedy | Correct draws, seed 42 / 43 | K=16 answers, seed 42 / 43 | First visible difference over 32 draws |
| --- | --- | --- | --- | --- | --- |
| 46 − 42 (core) | 4 | −1 | 0 / 0 | −1 / 9 | `Order`: 32 |
| 136 − 173 (targeted) | −37 | −38 | 5 / 8 | −38 / −37 | `U0`: 19; none: 13 |
| 35 − 143 (targeted) | −108 | −109 | 5 / 6 | −109 / −109 | `U0`: 21; none: 11 |
| 184 − 180 (targeted) | 4 | 96 | 1 / 0 | 96 / 96 | `Order`: 31; none: 1 |
| 178 − 173 (targeted) | 5 | 85 | 9 / 9 | 5 / 5 | `Order`: 27; none: 5 |

For 136−173, seed 43 has an 8–8 tie; the correct answer wins by the frozen earliest-class
rule, not by strict majority. For 184−180, the wrong `96` receives 15/16 votes in both
trials (93.75% agreement). For 178−173, 18 draws have the correct final answer but only
five pass joint trace verification. A correct final answer therefore does not establish
trace consistency or reasoning faithfulness. For 46−42, this budget samples only the
wrong answers `−1` and `9`; this is missing observed coverage, not merely a voting error.

### Decision and next experiment

The bank and replay are reusable and technically accepted. This pilot does **not**
establish confidence-stopping efficacy: the core is saturated except for an unrecovered
fact, while the targeted panel demonstrates correlated wrong answers and voting errors.
Agreement alone cannot distinguish the 15/16 wrong consensus above from correctness.

The next useful experiment is a larger metadata-selected development panel with
predeclared difficulty strata and a bounded temperature/diversity ablation. Keep the
four targeted cases as a separate regression suite. Establish a repeatable gain over
greedy and fixed-K before drawing efficacy conclusions; fit any later confidence model
only on its designated validation split, and evaluate once on protected evaluation.
This pilot fits no calibration/threshold and opens no reserved confidence payloads.
The original bank, paper evidence, `main` and WP11 freeze remain unchanged.

Public compact receipts:

- `experiments/context_sample_bank_pilot_frozen_20261207.json`
- `experiments/context_sample_bank_pilot_completed_20261207.json`
- `experiments/context_sample_bank_pilot_analysis_20261207.json`
- `experiments/context_sample_bank_pilot_validation_20261207.json`

Raw bank, replay, logs, scoring references and outputs remain under
`artifacts/context-sample-bank-pilot/v1/` and are excluded from Git. Re-running `verify`
and the analysis command reproduces the compact result from these immutable outputs.

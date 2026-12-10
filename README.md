# GRAST

**Stage 1 research collection closed on 7 December 2026.**
See the [final result and stopping checklist](docs/grast_stage1_closure.md),
[eight-page report with dated final appendix](output/pdf/grast_paper_final.pdf),
and [current defense notes](reports/defense/closure_notes.md).
The final audit covers 4,992 candidates and 1,560 replay decisions. Greedy is 45/48
on the reused development core; K=4 reaches 46/48 at T=0.8/1.2 in both seeds,
while K=16 returns to 45/48. Calibrated/held-out efficacy remains unestablished.

**When Does Confidence-Gated Test-Time Scaling Fail? A Study of Reliability and
Compute Efficiency in Small Language Models.**

GRAST implements a byte-BPE tokenizer, a 46,148,096-parameter decoder-only
Transformer, KV cache, training and generation directly in Python/PyTorch. It
studies confidence reliability and sampling cost using a frozen arithmetic
sample bank. Author: **Bien Cao Cuong**, Faculty of Information Technology,
Da Nang University of Science and Technology.

The engineering/diagnostic study is complete through WP10. The English
[IEEE report](output/pdf/grast_paper.pdf) is seven pages. WP11.3 adds a working
checkpoint-backed CLI demo and portable reproduction; WP11.4 adds slides, defense
materials and a verified local handoff. Work branches use `feat/`; `main` remains unchanged.

The frozen selected900 20-question confidence-fit pilot contains 960 candidates, all wrong.
High agreement here is **not calibrated correctness**. Real calibration,
threshold selection, controlled checkpoint/temperature contrasts and held-out
confidence efficacy remain unestablished. A successful demo/reproduction does
not change that scientific scope. See the [paper review](reports/paper/paper_review.md).

## Install

Use Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
From this checkout:

```text
uv sync --locked --extra cpu --extra training
```

The CPU and CUDA extras are mutually exclusive. For an actual CUDA runtime use
`uv sync --locked --extra cuda --extra training`; CUDA requests never silently
fall back to CPU. Add `--extra data` only for dataset preparation. Keep
`--no-sync` when running commands to preserve the selected environment.

## Reproduce the main results with one command

The repository deliberately excludes weights and raw sample banks. Obtain the
local `grast-wp11-3-demo-repro.zip` kit and its adjacent SHA-256 receipt; code
alone cannot recreate evidence that it does not contain. This kit includes
weights and raw fit-pilot samples and remains local unless sharing is explicitly
authorized. The kit's wheel is also sufficient for installation outside the
source tree: [standalone instructions](docs/wp11_demo.md).

After installation:

```text
uv run --no-sync grast reproduce --kit dist/grast-wp11-3-demo-repro.zip
```

Add `--sha256 FULL_HASH_FROM_THE_KIT_RECEIPT` to pin the whole archive. The command:

1. Checks the kit's file hashes/layout and the installed implementation.
2. Re-audits the frozen WP10.4 evidence and regenerates ten result files and five
   PNG figures, with data comparisons and separately reported figure equality.
3. Loads the real selected-900 checkpoint and generates twice on CPU with seed 42,
   requiring identical generated token IDs. This is an illustrative smoke, not a
   new benchmark or an assertion that the answer is correct.
4. Writes a unique run with config, Git/runtime metadata, live logs and
   `artifacts/reproduction.json` under `artifacts/reproduction/`.

`--results-only` skips model loading and explicitly reports results-only status.
Historical latency/VRAM are re-audited from stored measurements; the command does
not perform new GPU profiling, training, threshold selection or held-out scoring.
The full command uses no network after dependencies and the kit are available.

| Frozen result | Expected value and scope |
| --- | --- |
| Confidence bank | 20 unique fit questions, seeds 42/43/44, K16, 960 candidates |
| Coverage/plurality accuracy | Zero at K=1,2,4,8,16 |
| Raw K16 agreement / ECE / Brier | 0.916667 / 0.916667 / 0.8625 |
| L2048 cached decode | About 2.65x uncached, historical RTX 4060 Laptop/FP32 workload |
| Consensus cost savings | 65.60% prefix / 37.52% physical tokens / 38.74% mean latency, four-question subset |
| Error review | Five distinct observational failure cases |

Offline accuracy uses the full20 cohort; online costs use a four-question subset.
These are not pooled into an accuracy-latency frontier. Earlier development gates,
capability tests and supplementary GSM8K probes retain separate scopes. All-binary
errors have undefined phi, not zero/one. PNG bytes depend on the pinned rendering
runtime; use the lockfile for exact comparison.

## Run the live demo

In this existing research workspace, the pinned assets manifest resolves local
checkpoint/tokenizer files:

```text
uv run --no-sync grast demo --assets configs/demo/selected900.json --prompt "What is 2 plus 3?"
uv run --no-sync grast demo --assets configs/demo/selected900.json --mode text --prompt "Once upon a time" --sample --seed 42 --max-new-tokens 64
```

For an extracted kit use `--assets kit/assets/assets.json` instead. Greedy is the
default. Sampling also supports `--temperature`, `--top-k` and `--top-p`.
`--device cuda` requires a CUDA installation. All demo runs use FP32 and the native
1,024-token context; excessive prompt/output lengths fail instead of truncating.

Progress is always printed. `artifacts/demo/<run>/artifacts/prediction.json` records
text, token IDs/counts, raw log-probabilities, format/answer validity, seed and
provenance. Correctness and calibrated confidence remain null. The CLI has no gold
answer input, and a valid final marker does not mean the arithmetic is correct.
More details and clean-install steps: [demo/reproduction guide](docs/wp11_demo.md).

## Research and development

The follow-up [model failure diagnosis](docs/model_failure_diagnosis.md) localizes
the arithmetic/generalization bottleneck. A fixed-budget
[arithmetic repair experiment](docs/arithmetic_repair.md) has completed user-run
training and [independent review](docs/arithmetic_repair_completed.md): 278/480
development-gate finals are correct, while the per-regime screen remains unmet.
This follow-up does not replace the frozen selected900 confidence bank.
The subsequent [subtraction diagnosis](docs/subtraction_diagnosis.md) records
exact train fit and failures on new common-offset/tens-position probes; no extra
training is included in that diagnostic phase.
The next [digit-subtraction experiment](docs/digit_subtraction.md) prepares explicit
column supervision, atomic borrow tasks and an identical-question one-line control,
with a fixed 2,000-update Colab/Kaggle handoff. Its
[completed result review](docs/digit_subtraction_completed.md) records 332/480
on the old development gate and 123/128 on fresh structured subtraction probes.
Addition retention and unseen-wording transfer remain weaknesses; the per-regime
screen still fails. These results do not replace the frozen confidence bank.
The [matched-control handoff](docs/digit_subtraction_control.md) supplies dedicated
Colab/Kaggle notebooks that reuse the original kit with one-line supervision and FP16.
Its [completed comparison](docs/digit_subtraction_matched_control.md) records
278/480 old-gate and 59/128 offset answers for control. Digit performs better on
structured subtraction with 2.65 times the target tokens; both arms still fail
the full regime screen.
The next [balanced arithmetic handoff](docs/balanced_arithmetic.md) adds column
addition, balances target tokens across operations and separates fresh evaluation
facts and new held-out wording forms. The
[completed review](docs/balanced_arithmetic_completed.md) records 126/384 -> 210/384
on that new gate, but only 39/192 correct on its held-out forms. The selected
checkpoint is step 800 under the frozen weakest-group rank; the joint screen fails.
The [controlled prompt-binding diagnosis](docs/prompt_binding_diagnosis.md) then
isolates operator-wording sensitivity and subtraction operand reversal when labeled
fields move. It prepares an interpretation-target draft; no new training is included.
The [operator/role binding handoff](docs/operator_binding.md) builds on that finding:
paired operator/role training, model-generated interpretation, and isolated fresh
development cohorts, with dedicated Colab/Kaggle notebooks.
Its [completed result review](docs/operator_binding_completed.md) verifies
226/864 -> 733/864 on its new gate and 103/128 -> 119/128 on paired arithmetic.
Trained-form role binding is repaired, while new right-first role wording and
several recurring arithmetic patterns remain weak; the joint screen still fails.
The subsequent [arithmetic-context and role-language diagnosis](docs/binding_mechanism_diagnosis.md)
finds correct standalone primitives, wrong whole-context state choices, and strong
capitalization/order sensitivity. It changes no weights and separates conditional
gold-prefix measurements from raw inference.
The next [contextual arithmetic handoff](docs/context_arithmetic.md) adds decimal
decomposition, local calculation before state emission, contextual stress sampling
and casing/order augmentation. Its development groups are explicitly reused;
dedicated Colab/Kaggle notebooks provide the fixed-budget training entry points.
The [completed contextual result](docs/context_arithmetic_completed.md) verifies
406/576 -> 533/576 and passes the main development screen at selected step 400.
Offset accuracy declines from 119/128 to 115/128; this regression and the reused
development scope remain explicit. Confidence-stopping efficacy is not established.

The [contextual sample-bank pilot](docs/context_sample_bank_pilot.md) adds 896 ordered
candidates and 280 fixed-K replay decisions for selected400. Its 24-question metadata
core stays at 23/24 for greedy and every K; four separately reported regression cases
show correct candidates that plurality can miss, including a wrong answer with 15/16
agreement. This is development feasibility evidence; no confidence threshold is fitted.

The [expanded temperature pilot](docs/context_temperature_pilot.md) has completed
48 core prompts plus four regressions at temperatures 0.4/0.8/1.2. Its audited final
results and explicit stop decision are in the [closure report](docs/grast_stage1_closure.md).

For the original bounded RNG/environment acceptance:

```text
uv run --no-sync grast smoke --config configs/experiments/local_smoke.toml
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest
uv build
```

Data preparation requires the `data` extra; real training is performed by the user
on Colab/Kaggle with live logs. Existing scripts preserve checkpoints, optimizer,
scheduler, scaler, RNG and data progress. None of the demo/reproduction commands
starts training.

- [Architecture and verification](docs/wp05_architecture.md)
- [Tokenizer and shared codec](docs/wp04_tokenizer.md)
- [KV cache and generation](docs/wp06_inference.md)
- [Pretraining](docs/wp07_pretraining.md), [CoT SFT](docs/wp07_sft.md),
  [Kaggle](docs/wp07_kaggle.md), [recovery](docs/easy_recovery_completed.md)
- [Sample banks](docs/wp08_sample_bank.md), [confidence policies](docs/wp09_policies.md)
- [Frozen evidence review](docs/wp10_review.md), [online profiling](docs/wp10_online_profiling.md)
- [Proposal, IEEE source and paper rebuild](reports/paper/README.md)
- [10-minute defense slides, notes and Q&A](reports/defense/README.md)
- [WP11.4 verification](docs/wp11_4_defense.md), [local handoff guide](docs/wp11_handoff.md)
- [Official rubric](reports/paper/rubric.md), [claim ledger](reports/paper/claims.md)
- [Roadmap](docs/roadmap.md), [reproducibility](docs/reproducibility.md),
  [data contracts](docs/data_contracts.md), [contributing](CONTRIBUTING.md)

Package name: `grast`; import: `llm_scratch`. Source lives in `src/llm_scratch/`,
configuration/protocols in `configs/` and `experiments/`, tests in `tests/`.
`artifacts/`, local kits under `dist/`, datasets and weights are Git-ignored.

The project does not claim confidence stopping as a new algorithm. Later
memory-constrained/RL research is outside this capstone and is gated on actual
concurrent VRAM contention. [Project HQ](https://app.notion.com/p/4093badafe55810db45bfcc26b766de9)
and repository evidence retain the original two-stage plan.

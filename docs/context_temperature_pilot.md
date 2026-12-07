# Context selected400: expanded development temperature pilot

**Completed and audited:** see [final results and stage 1 closure](grast_stage1_closure.md).
The preparation/verification narrative below records the original handoff state;
the full matrix is now complete and experiment collection is closed.

Frozen on 2026-12-07, after the [24-question pilot](context_sample_bank_pilot.md).
This phase prepares a reproducible GPU handoff and verifies the notebook interfaces
locally. The full temperature experiment is pending the user's Colab/Kaggle run.
It performs inference only; it does not train, alter weights, or fit confidence.

## Question and generation protocol

The primary panel has 48 prompts from all 24 numeric pairs in the audited contextual
gate. The previous 24 prompts are retained exactly; 24 prompts from the other twelve
pairs are added. For each of six operand-band combinations and each numeric direction,
take both available pairs and both operations. Assign one of twelve forms per operation
using the same seed-42 hash permutation as the previous pilot. Each form appears twice
per operation, and each of twelve band/operation regimes has four prompts.

Selection reads question metadata, not model correctness. Carry/borrow count, numeric
direction and absolute-gap bins are computed from the given operands for descriptive
stratification. Every temperature runs the identical ordered question list. The four
previously locked offset regressions are a separate, outcome-conditioned panel; they
are never pooled with primary accuracy. References contain cohort/stratum labels outside
the bank; question IDs/source are neutral. There are 28 numeric groups across 52 prompts,
not 52 independent arithmetic facts. All facts/forms remain reused observed development.
No reserved confidence question/answer payload or test set is opened.

| Setting | Fixed value |
| --- | --- |
| Checkpoint | Context selected400, 46,148,096 parameters, SHA `0bbddc08…b3e29` |
| Tokenizer / library | Same audited BPE and unchanged `ce676e0c…c61a5` implementation |
| Temperatures | 0.4, 0.8, 1.2; all reported, no automatic winning-arm selection |
| Trial seeds | 42, 43 |
| Precision / batch | FP32 / 8; deterministic PyTorch, TF32 disabled, one CPU thread |
| Generation | Max384, top-k40, top-p0.95, cached inference |
| K | 1, 2, 4, 8, 16 from the same ordered prefix within each arm |
| Full budget | 4,992 sampled + 96 repeat probes + 52 greedy = 5,140 completions |
| Maximum token budget | 1,973,760 generated tokens before any interrupted-attempt retries |

An initial notebook Run All also executes the separate 50-completion smoke: 5,190
nominal completions in total. A resumed notebook reuses an already completed smoke.

The full matrix takes several hours depending on GPU. One GPU is used even when Kaggle
exposes two T4s. All temperatures are regenerated under the same runtime; previous RTX
pilot rows are not mixed into a cloud baseline. The private per-question/batch seed recipe
is unchanged and independent of temperature; common seeds do not make candidate rows or
repeated questions independent samples. Raw log-probabilities precede temperature and
sampling filters, and are not calibrated correctness probabilities. EOS counts; padding
does not. Greedy is generated separately and shared across temperature comparisons.

## Run on Kaggle or Colab

Local handoff files:

- `dist/context-temperature-pilot-v1/grast-context-temperature-pilot-v1.zip`
- `notebooks/context_temperature_kaggle.ipynb`
- `notebooks/context_temperature_colab.ipynb`

The kit is about 187 MB and includes the inference weights, exact tokenizer, compatible
wheel, frozen protocol/selection, portable worker, questions and separate scoring refs.
It contains no training corpus, optimizer, reserved confidence payload, or old raw bank.
Keep the kit private when uploading it to Kaggle or Drive. Notebook ZIP and manifest
checksums are pinned to `experiments/context_temperature_pilot_handoff_20261207.json`.

1. Enable a GPU. On Kaggle, add the kit ZIP as a private input dataset; its extracted
   form is supported too. On Colab, the notebook mounts Drive and prompts for the kit,
   or accepts an explicit `KIT_PATH` pointing to an existing Drive copy.
2. Keep `RUN_FULL=True` and run all cells. A 50-completion smoke checks the actual GPU,
   then the full matrix starts automatically. `RUN_FULL=False` is an interface check only.
   Smoke and full outputs are separate and use different batch layouts; smoke accuracy
   is not a research result and its draws are not reused as full-bank rows.
3. Logs stream throughout, including every 32 decode steps, shard completion, reuse,
   merge, replay and export. `run.log.jsonl` persists the worker logs.
4. Download **`grast-context-temperature-full-results.zip`** when the final cell finishes.
   It contains all three reusable banks, repeat proofs, gold-free replay, greedy output,
   protocol/reference snapshots, runtime metadata, trade-off CSV and JSON report. Weights,
   duplicate shards and retained incomplete writes are excluded from this results ZIP.

Kaggle output base: `/kaggle/working/context-temperature-pilot-v1`.
Colab output base: `/content/drive/MyDrive/GRAST/context-temperature-pilot-v1`.
Keep at least 2 GiB free. GPU allocation and notebook installation/download steps have
not been executed in the cloud by this handoff.

## Interruption and integrity

Each temperature commits thirteen four-question shards. A shard holds 128 candidates
under the full layout. Complete matching shards are checksum-verified and reused on
rerun. An incomplete write without a manifest is retained under `incomplete/` and that
part is regenerated; corrupted committed data causes a failure. The accepted matrix
budget above excludes physical work in aborted attempts, which remain in logs/files.

Resume requires the identical kit, mode, question order, batch layout, precision, Python
minor version and PyTorch/CUDA/GPU-type runtime contract. Rerun the same notebook setup
and output base. If GPU type or software changes, use a new output base and complete a
separate run; do not combine arms from different runtimes. Kaggle output persistence
after a terminated session depends on saving/recovering its working files; the runner
can resume only when those files remain available. Colab outputs persist in Drive.

Homogeneous shards are merged into one strict `SampleBank` per temperature. Merging
preserves the original candidate order, seed, batch row, generated IDs and probabilities;
it receives no references or score callback. Two first-batch repeat banks per temperature
must match each other and the corresponding merged-bank prefix exactly. All three banks
and fixed-K replay decisions commit before scoring parses any gold labels. References
are copied/hashed for provenance before scoring; the API boundary is cooperative Python,
not OS isolation. Policy observations expose observed prefixes only.

The full export can be verified and replayed with the existing sample-bank APIs. A
worker verification invocation needs the original local kit to validate checkpoint,
tokenizer, library and reference provenance:

```powershell
.venv/Scripts/python.exe dist/context-temperature-pilot-v1/kit/worker.py verify --kit dist/context-temperature-pilot-v1/kit --output PATH_TO_EXTRACTED_FULL_RESULTS
```

## Analysis and acceptance

`tradeoff.csv` reports primary native-format final accuracy, numeric accuracy, empirical
coverage, jointly verified coverage and generated prefix tokens for every temperature,
seed, K and panel. `report.json` additionally reports retained/added cohorts, regimes,
operation, direction, carry/borrow count and gap bins. Paired newly-correct/regressed
counts compare each other arm with 0.8 on the same questions, separately per seed and K.
All arms are retained. These are offline replay token costs, not online latency/VRAM.

Technical acceptance requires complete grids, valid checksums, exact repeated draws,
correct question-only boundaries and deterministic replay. Scientific interpretation
must compare all temperatures with the true greedy baseline, retain the regression
panel separately, and account for repeated facts/forms/seeds. A positive development
signal alone does not establish heldout confidence-stopping efficacy. No threshold is
selected and no reserved confidence split is unlocked in this phase.

Build the kit and frontends from the repository with the matching local assets:

```powershell
.venv/Scripts/python.exe scripts/build_context_temperature_pilot.py
.venv/Scripts/python.exe scripts/build_context_temperature_notebooks.py
.venv/Scripts/python.exe scripts/verify_context_temperature_notebooks.py --kit dist/context-temperature-pilot-v1/kit --output artifacts/context-temperature-pilot-v1/repeated-notebook-check
```

The kit builder rejects an existing destination rather than overwriting a frozen handoff.
The portable worker's `run --mode smoke|full`, `verify`, and `export --zip ...` commands
are identical between local, Colab and Kaggle. The original pilot, paper and weights are
preserved. Full findings will be audited after the results ZIP is returned.

## Completed local handoff verification

The final kit passes 59 focused tests (pilot, bank and replay; 17.34 seconds), plus Ruff
lint/format checks. Tiny CPU checkpoints establish that merged shards match continuous
generation exactly, and that duplicate/corrupt/mixed-contract shards are rejected.
Interrupted writes are retained within the explicit output root. Paired gain/loss and
cost calculations, notebook compilation, and raw-greedy export inclusion are tested.
The full repository suite was not rerun because library code is unchanged.

The actual setup/runtime/run/export cells of both notebook frontends were exercised
locally using the real selected400 model, RTX 4060 Laptop GPU, FP32 and a fresh isolated
copy of the pinned wheel. The final smoke generated 24 bank candidates, 24 repeat-probe
completions and two greedy completions across all three temperatures. All repeated IDs
and raw log-probabilities match exactly, including the matching merged-bank prefixes;
all 24 replay decisions verify. The second frontend reuses committed shards without
resampling and reproduces the report byte-for-byte. Both produce the 84-file results
ZIP with raw greedy and reusable banks, without model weights or duplicate shards.

An initial preflight caught a missing `greedy.jsonl` export allowlist entry. It was fixed,
the kit/checksums were rebuilt, and the final fresh 50-completion verification above
passed before handoff. The incomplete preflight and its old kit remain local for audit.
The accepted final kit SHA-256 is
`22daa139f3b1f06d110ac9d7e2864dab18685dc58b10183d4be8cafe7d2e7f8d`.

No actual Colab/Kaggle acquisition, pip installation or browser download was executed;
those cells were compiled and reviewed. The full 4,992-candidate matrix is still pending.
Smoke results are interface checks, not evidence for a temperature/accuracy claim.
The original bank, model, `main` and WP11 freeze are preserved; no threshold was fitted.

Receipts: `experiments/context_temperature_pilot_frozen_20261207.json`,
`experiments/context_temperature_pilot_handoff_20261207.json` and
`experiments/context_temperature_pilot_validation_20261207.json`.
The final raw local check is under
`artifacts/context-temperature-pilot-v1/local-notebook-check-final/`.
Use a new output directory for another local verification.

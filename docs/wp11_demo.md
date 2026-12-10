# GRAST demo and reproducibility kit

The CLI runs the from-scratch selected-900 checkpoint. It can generate ordinary
text or a reasoning/final-answer continuation. Generated content may be wrong;
the demo has no reference-answer input and reports no correctness or calibrated
confidence. It does not train, select a threshold or open held-out questions.

## Required files

The code repository contains no checkpoint weights or raw sample bank. The
local kit `grast-wp11-3-demo-repro.zip` supplies a selected-900 inference export,
its byte-BPE tokenizer, the current package wheel and the audited WP10.4 evidence.
It includes the raw frozen fit-pilot bank and must stay local unless sharing it
is explicitly authorized. The source-archive/wheel alone cannot reproduce data
that it does not contain. Obtain the kit and its SHA-256 receipt together.

The kit format binds each payload file to its size/hash, checks the installed
code against its package fingerprint, and rejects extra/missing/unsafe archive
entries. An externally provided `--sha256` additionally pins the whole archive;
internal checksums alone do not authenticate the origin of a replacement kit.
Use the full 64-character SHA from the adjacent `.receipt.json` when available.

## Run from a repository checkout

Use Python 3.11 and uv, then install the locked CPU environment:

```text
uv sync --locked --extra cpu --extra training
uv run --no-sync grast reproduce --kit /path/to/grast-wp11-3-demo-repro.zip
```

The second command is the one-command acceptance run after installation. It
verifies/unpacks the kit into a new run, re-audits the frozen bank and historical
timing samples, recreates ten result files and five PNG figures, then runs the
real checkpoint demo twice with seed 42 on CPU and checks exact generated IDs.
It prints progress throughout. Add `--sha256 THE_FULL_RECEIPT_HASH` to pin the kit.
The `--results-only` option skips model loading/generation and explicitly reports
partial, results-only acceptance; it still verifies the full kit payload.

## Install the wheel outside the repository

Extract the kit to a new directory called `kit` with your ZIP tool, preserving
its layout. This first extraction provides the wheel for installation; the
reproduction command independently verifies and extracts the original archive.
No Git checkout or editable install is needed for the following commands.

PowerShell:

```powershell
uv venv .demo-venv --python 3.11
uv pip install --python .demo-venv/Scripts/python.exe --torch-backend cpu "kit/package/grast-0.1.0-py3-none-any.whl[cpu,training]" "numpy==2.4.6" "matplotlib==3.11.2"
.demo-venv/Scripts/python.exe -m llm_scratch.cli reproduce --kit ./grast-wp11-3-demo-repro.zip
```

Linux/macOS use `.demo-venv/bin/python` in the last two commands. Installing may
download public dependencies. With the versions already cached, add `--offline`
to `uv pip install`. The kit does not bundle Python, PyTorch or its dependency
wheels. Fresh installation has been verified on Windows CPU; Linux/macOS commands
are provided for the same package interface, not reported as new host checks.

For byte-identical PNGs use the recorded Matplotlib 3.11.2/NumPy runtime from
`uv.lock`. Exact JSON values and normalized CSV/Markdown are required by the
audit; PNG byte equality is reported separately because plotting versions can
change rendering. Historical latency values are recomputed from stored samples,
not remeasured on the current CPU/GPU. New demo generation is illustrative and
is not added to the frozen benchmark.

## Ask your own question

After extracting the kit, use its assets manifest:

```text
grast demo --assets kit/assets/assets.json --prompt "What is 2 plus 3?"
grast demo --assets kit/assets/assets.json --mode text --prompt "Once upon a time" --sample --seed 42 --max-new-tokens 64
```

In the existing research workspace the equivalent assets file is
`configs/demo/selected900.json`. It deliberately pins exact local weights and
tokenizer; change paths in a separate copy when organizing your own files.
CUDA requires a CUDA-enabled PyTorch installation and `--device cuda`; it never
silently falls back to CPU. Use `uv sync --locked --extra cuda --extra training`
for the repository's pinned CUDA environment. The demo runs FP32 with a native
1,024-token context; an oversized prompt plus requested output is rejected,
never silently truncated. Greedy is the default; `--sample`, `--temperature`,
`--top-k` and `--top-p` enable the existing sampling implementation.

## Outputs and interpretation

Each demo writes a unique run with `config.json`, `metadata.json`, `run.json`,
`logs/events.jsonl`, and `artifacts/prediction.json`. The prediction includes
generated text/IDs, raw token likelihoods, answer/format validity, seed,
checkpoint/tokenizer hashes and generation settings. `correctness` and
`calibrated_confidence` remain null. Format-valid does not mean correct.

Reproduction writes `artifacts/reproduction.json` with the report fingerprint,
ten data comparisons, five figure comparisons and same-seed demo evidence. The
audited full report is under its recorded `review_directory`. Expected results:

| Frozen evidence | Expected scoped result |
| --- | --- |
| Main bank | 20 unique fit questions, seeds 42/43/44, 960 candidates |
| Coverage/plurality | 0 at K=1,2,4,8,16 |
| Raw K16 agreement / ECE / Brier | 0.916667 / 0.916667 / 0.8625 |
| System L2048 decode | cached/uncached ratio about 2.65 on the historical RTX 4060 run |
| Consensus timing subset | 65.60% prefix / 37.52% physical-token / 38.74% mean latency savings |
| Failure review | Five distinct questions, observational trace audits |

Full20 offline accuracy and four-question online cost stay separate. Binary-error
phi is undefined, not zero/one. No real calibrator or learned threshold exists;
controlled checkpoint/temperature and held-out confidence efficacy remain
unestablished. Do not reinterpret a successful reproduction as scientific efficacy.

## Rebuild the local kit

Maintainers with the pinned local assets and audited WP10.4 archive can run:

```text
uv build --out-dir dist/wp11-3
uv run --no-sync python scripts/build_demo_kit.py --wheel dist/wp11-3/grast-0.1.0-py3-none-any.whl
```

The output archive must not already exist; choose a new `--output` for another
version. Its adjacent receipt records SHA-256, size and identities. The kit and
weights remain ignored by Git. The wheel is checked against the actual imported
source before packaging. Logs and final validation are recorded in the WP11.3
receipt; the final release/tag, slides and defense remain WP11.4.

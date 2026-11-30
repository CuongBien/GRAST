# Claim and evidence ledger

Sources are repository-relative. Exact JSON pointers and normalized-source hashes
are in `claims.json`. This is a documentation audit, not a rerun of experiments.

## C01: Implemented architecture

The selected model has 46,148,096 tied parameters: 10 layers, width 512, 8 heads, FFN 2048, vocabulary 8192, native context 1024, RoPE theta 10000, RMSNorm and SwiGLU.

**Scope / limitation:** Explicit PyTorch decoder-only implementation; checkpoint selected-900.

**Do not claim:** A 35M measured model, pretrained imported main architecture, or trained 2048-token capability.

Evidence:

- `experiments/wp10_4_validation_20261130.json#/checkpoint/parameter_count`
- `experiments/wp10_4_validation_20261130.json#/checkpoint/model_config`
- `docs/wp05_architecture.md`
- `docs/wp05_5_validation.md`

## C02: Tokenizer correctness and reuse

From-scratch UTF-8 byte BPE has deterministic artifacts and 22,892 real-document round trips; saved tokenizer is reused across pretraining/SFT/inference.

**Scope / limitation:** WP04 receipt records the historical acceptance run; neural training was later implemented.

**Do not claim:** Arbitrary invalid token IDs decode losslessly or every Python surrogate is valid Unicode input.

Evidence:

- `experiments/wp04_validation_20261105.json#/full_round_trip_documents`
- `experiments/wp04_validation_20261105.json#/artifact_files_identical`
- `experiments/wp04_validation_20261105.json#/integration_checks`
- `docs/wp04_tokenizer.md`
- `tests/test_tokenizer.py`
- `tests/test_tokenizer_pipeline.py`

## C03: Completed pretraining

TinyStories pretraining completed 2000 updates with zero AMP skips and 8,130,916 optimized targets; validation text loss 9.1669744925 to 1.5673957147.

**Scope / limitation:** Historical language-model training receipt; T4 runtime, separate from confidence pilot.

**Do not claim:** Text-loss reduction proves arithmetic reasoning or calibrated confidence.

Evidence:

- `experiments/wp07_pretraining_completed_20261120.json#/step`
- `experiments/wp07_pretraining_completed_20261120.json#/amp_skips`
- `experiments/wp07_pretraining_completed_20261120.json#/tokens_optimized`
- `experiments/wp07_pretraining_completed_20261120.json#/initial_validation/loss`
- `experiments/wp07_pretraining_completed_20261120.json#/final_validation/loss`
- `configs/training/wp07_pretrain.toml`

## C04: Frozen confidence pilot

20 unique calibration_fit questions x 3 seeds (42,43,44) x K16 = 960 candidates; selected-900, T0.8, top-p0.95, max128 new tokens, FP32, batch8.

**Scope / limitation:** boundary-100 and cross-medium strata; one checkpoint and one temperature.

**Do not claim:** 960 independent questions, a test cohort, or a controlled multi-checkpoint/temperature study.

Evidence:

- `experiments/wp10_1_validation_20261129.json#/collections/0/question_count`
- `experiments/wp10_1_validation_20261129.json#/collections/0/trial_seeds`
- `experiments/wp10_1_validation_20261129.json#/collections/0/available_k`
- `experiments/wp10_1_validation_20261129.json#/collections/0/partition`
- `experiments/wp10_1_validation_20261129.json#/collections/0/generation`
- `experiments/wp10_1_validation_20261129.json#/collections/0/precision`
- `experiments/wp10_1_validation_20261129.json#/collections/0/batch_size`
- `experiments/wp10_4_validation_20261130.json#/checkpoint/sha256`

## C05: All-wrong ordered-bank result

Candidate accuracy, empirical ordered coverage@K and plurality accuracy are zero at K1,2,4,8,16. At K16 mean agreement 0.916667, raw agreement ECE 0.916667 and Brier 0.8625.

**Scope / limitation:** 60 question-seed trials share 20 unique questions. Raw scores on a single-outcome calibration-fit pilot.

**Do not claim:** A fitted calibrator, held-out efficacy, unbiased pass@K estimator, or dedicated greedy accuracy.

Evidence:

- `experiments/wp10_1_validation_20261129.json#/overall_metrics`

## C06: Finite-bank modal and error analysis

At K16 mean distinct valid answers is 1.5. Same-wrong-answer slot-pair rate is 0.8745833. All 405 binary-error phi rows are undefined because error margins are constant.

**Scope / limitation:** Descriptive within-bank statistics; conditional dependence is not inferred causally.

**Do not claim:** Phi=1 or 0, iid independent samples, an infinite-K saturation limit, or general population correlation.

Evidence:

- `experiments/wp10_2_validation_20261129.json#/overall_modal/4/unique_valid_answers`
- `experiments/wp10_2_validation_20261129.json#/same_wrong_answer_rate_over_all_slot_pairs`
- `experiments/wp10_2_validation_20261129.json#/defined_binary_error_phi_rows`
- `experiments/wp10_4_validation_20261130.json#/counts/error_pair_rows`

## C07: Paired K ablation

Increasing ordered prefixes from K1 to K16 adds 364.95 mean prefix tokens per question-seed trial with zero observed coverage/plurality gain.

**Scope / limitation:** Paired prefixes on the same 20-question bank, not new online requests.

**Do not claim:** More samples universally fail, statistical significance, or these prefix tokens equal runtime savings.

Evidence:

- `experiments/wp10_2_validation_20261129.json#/k1_to_k16`

## C08: Online system measurements

Forty system requests cover L128/512/1024/2048 with B1, N16, two warmups and five measured repeats per condition, cached/uncached. At L2048 decode medians are 13.172824 versus 4.973662 tok/s (ratio 2.6485).

**Scope / limitation:** RTX4060 Laptop, FP32, PyTorch2.9.1+cu128; timing includes observer overhead. System copy context2064, source/policy context1024. No long-context quality test.

**Do not claim:** Cache is universally faster or saves memory; A100/optimized serving/bitwise timing claims.

Evidence:

- `experiments/wp10_3_validation_20261130.json#/execution_runtime`
- `experiments/wp10_3_validation_20261130.json#/context_override`
- `experiments/wp10_3_validation_20261130.json#/counts/system_measured_requests`
- `experiments/wp10_3_validation_20261130.json#/system_summaries/6`
- `experiments/wp10_3_validation_20261130.json#/system_summaries/7`
- `experiments/wp10_3_validation_20261130.json#/checks/system_cached_uncached_and_repeat_ids_exact`

## C09: Cache and causal correctness

Per-layer static KV cache supports prefill/decode with RoPE offsets and context guards; generation IDs and repeats match in the measured system workload.

**Scope / limitation:** Software invariants and scoped numerical-equivalence checks, not a language-quality result.

**Do not claim:** All kernels/hardware/precision combinations are proven exact.

Evidence:

- `docs/wp06_inference.md`
- `docs/wp06_4_validation.md`
- `tests/test_kv_cache.py`
- `tests/test_cached_forward.py`
- `tests/test_attention.py`
- `experiments/wp10_3_validation_20261130.json#/checks/system_cached_uncached_and_repeat_ids_exact`

## C10: Measured batched stopping cost

On a four-question, two-seed subset with three repeats, consensus versus fixedK16 saves 65.6047% mean prefix tokens, 37.5163% mean physical tokens and 38.7376% mean latency.

**Scope / limitation:** 120 measured policy requests across five methods, including dedicated greedy. All launched rows charged; online accuracy is null. Ratios of means, not means of ratios.

**Do not claim:** Full20-question accuracy-latency trade-off, calibrated-policy gains, or accuracy-preserving superiority.

Evidence:

- `experiments/wp10_3_validation_20261130.json#/counts/policy_unique_questions`
- `experiments/wp10_3_validation_20261130.json#/counts/policy_trial_seeds`
- `experiments/wp10_3_validation_20261130.json#/counts/policy_measured_repeats`
- `experiments/wp10_3_validation_20261130.json#/counts/policy_measured_requests`
- `experiments/wp10_3_validation_20261130.json#/consensus_vs_fixed_k16_same_subset`
- `experiments/wp10_3_validation_20261130.json#/accuracy`
- `experiments/wp10_3_validation_20261130.json#/checks/sampled_shared_prefix_and_source_bank_ids_exact`

## C11: Recovery development gate

An earlier selected-900 development gate scored 45/48 versus baseline6/48; 44 questions were authored and only four were WP03-origin.

**Scope / limitation:** Development-validation-only screen after checkpoint selection; not pooled with fresh harder confidence pilot.

**Do not claim:** 93.75% test accuracy, unbiased generalization, or a real mixed-outcome calibration set.

Evidence:

- `experiments/easy_recovery_completed_20261128.json#/report/gate/scope`
- `experiments/easy_recovery_completed_20261128.json#/report/gate/results/selected/correct`
- `experiments/easy_recovery_completed_20261128.json#/report/gate/results/baseline/correct`
- `experiments/easy_recovery_completed_20261128.json#/local_generation/selected/summary`

## C12: Five observed failure questions

Five distinct curated questions show high wrong vote shares; one trace changes 112 to12 before otherwise-consistent subtraction.

**Scope / limitation:** Post-hoc literal output audit; gold is visible to the reviewer/evaluator only.

**Do not claim:** Five causal failure mechanisms, faithful internal reasoning, or policy access to gold.

Evidence:

- `experiments/wp10_4_validation_20261130.json#/counts/distinct_error_cases`
- `experiments/wp10_4_validation_20261130.json#/failure_cases`
- `experiments/wp10_4_error_cases_20261130.json`

## C13: Historical supplementary GSM8K probe

A separate 16-question internal-validation probe drawn from official GSM8K train scored finalEM1/16 for SFT500 and0/16 for curriculum-selected2200.

**Scope / limitation:** Greedy, seed42, budget256, FP32, batch8; old checkpoints, not selected900; one correct final had inconsistent rationale.

**Do not claim:** Full GSM8K official test, current-pilot performance, competitive benchmark, or no prior GSM8K evaluation.

Evidence:

- `experiments/wp08_4_validation_20261126.json#/gsm_results`
- `docs/wp08_4_validation.md`
- `experiments/wp08_gsm8k_probe_v1.json`

## C14: Historical test usage is explicit

Earlier WP07.5 capability experiments evaluated test partitions. Current WP09/WP10 confidence-fit diagnostics do not open their locked confidence evaluation partitions.

**Scope / limitation:** Protocols/checkpoints differ; prior test observations are not erased or reused for threshold selection.

**Do not claim:** The project has never used test data.

Evidence:

- `docs/wp07_5_validation.md`
- `experiments/wp07_5_validation_20261120.json`
- `experiments/wp10_4_validation_20261130.json#/interpretation`

## C15: Reproducible bounded evidence

WP10.4 audited 24 sources, five PNG figures and five distinct error cases; the model-free portable review reproduces audited tables/figures. Historical regression: 1034 passing tests.

**Scope / limitation:** Existing receipt evidence; WP11.1 performs only documentation/build checks, not another 1034-test run.

**Do not claim:** A clean-install checkpoint demo is already accepted or all WP11 artifacts are finished.

Evidence:

- `experiments/wp10_4_validation_20261130.json#/source_file_count`
- `experiments/wp10_4_validation_20261130.json#/counts/figures_png`
- `experiments/wp10_4_validation_20261130.json#/checks/full_tests_passed`
- `experiments/wp10_4_validation_20261130.json#/checks/full_tests_commit`
- `experiments/wp10_4_validation_20261130.json#/checks/pngs_byte_identical`
- `experiments/wp10_4_validation_20261130.json#/checks/model_load_forward_fit_selection_new_replay_forbidden`

## C16: Scientific acceptance remains partial

Controlled checkpoint/temperature contrasts are uncollected; no real calibrator/locked threshold or held-out confidence efficacy is established.

**Scope / limitation:** Engineering and diagnostic acceptance are complete within frozen pilot scope. Phase-two RL requires measured concurrent contention.

**Do not claim:** All WP09/WP10 scientific gates met, a novel confidence stopping algorithm, or completed memory-RL research.

Evidence:

- `experiments/wp10_4_validation_20261130.json#/scientific_acceptance`
- `experiments/wp10_4_validation_20261130.json#/factor_status`
- `experiments/wp10_4_validation_20261130.json#/acceptance`
- `docs/roadmap.md`

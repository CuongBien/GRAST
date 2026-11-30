# Speaker notes and 10-minute timing plan

English deck; 12 main slides plus 4 backup slides. The user confirmed 10 minutes.
Times below are a planned budget, not an observed human rehearsal.

| Slide | Topic | Seconds | Cumulative |
| --- | --- | ---: | ---: |
| 1 | When Does Confidence-Gated Test-Time Scaling Fail? | 40 | 0:40 |
| 2 | Research questions | 40 | 1:20 |
| 3 | The model and tokenizer | 55 | 2:15 |
| 4 | Causality and KV cache correctness | 55 | 3:10 |
| 5 | Experimental cohorts | 50 | 4:00 |
| 6 | High agreement with exclusively wrong candidates | 55 | 4:55 |
| 7 | Larger K adds cost without coverage gains | 45 | 5:40 |
| 8 | Observed failure examples | 45 | 6:25 |
| 9 | KV cache performance depends on prompt length | 55 | 7:20 |
| 10 | Logical savings overstate avoided physical work | 60 | 8:20 |
| 11 | Demo and one-command reproducibility | 60 | 9:20 |
| 12 | Conclusions and remaining scientific limits | 40 | 10:00 |

## 1. When Does Confidence-Gated Test-Time Scaling Fail?

I study when confidence-based sampling becomes unreliable in a small language model. GRAST is built from scratch, including the tokenizer, Transformer and KV cache. The central observation is a negative diagnostic: a model can repeatedly agree with itself while being wrong. I will distinguish that scientific limitation from the engineering result, and distinguish logical token savings from measured inference cost. This is a ten-minute presentation, with detailed checks available in the backup slides.

Evidence: `reports/paper/manuscript.tex`

## 2. Research questions

Self-consistency motivates sampling several reasoning paths and selecting a common answer. But that intuition depends on what the model can generate. My first question is whether agreement has a useful relationship with correctness. The second concerns coverage and plurality as K increases. The third asks whether stopping after fewer logical candidates actually avoids physical work when generation is batched. I do not propose a new stopping algorithm. I provide a scoped diagnostic and a reproducible way to measure these distinctions.

Evidence: `https://arxiv.org/abs/2203.11171`, `https://arxiv.org/abs/2511.02603v1`

## 3. The model and tokenizer

The exact tied parameter count is 46,148,096. The legacy draft filename says 35M, but measured parameters and the independent architecture formula determine the reported count. The decoder uses ten layers, width 512, eight attention heads and a feed-forward width of 2,048. Byte BPE begins with all UTF-8 bytes and reserves sequence, reasoning and final-answer tokens. It learned 7,928 merges. There were 22,892 real-document round trips in the tokenizer acceptance run. The main architecture uses PyTorch tensors and autograd, rather than a loaded pretrained language model.

Evidence: `experiments/wp10_4_validation_20261130.json`, `experiments/wp04_validation_20261105.json`, `experiments/wp04_tokenizer_manifest.json`, `https://arxiv.org/abs/1706.03762`, `https://aclanthology.org/P16-1162/`, `https://arxiv.org/abs/2104.09864`, `https://arxiv.org/abs/1910.07467`, `https://arxiv.org/abs/2002.05202`

## 4. Causality and KV cache correctness

Correctness was checked before performance. Future perturbation and gradient checks verify that valid prefix outputs cannot depend on later input tokens. Padding is explicitly masked; a pad ID alone is not the mask. Cross-entropy shifts once inside the model and ignores prompt or padding targets. Each layer owns static key/value storage for one request. Prefill and decode use consistent RoPE offsets and reject context overflow. FP32 logit tolerances are relative 1e-4 and absolute 1e-5. Exact generated IDs are required on the tested fixtures; this is not a promise across every near-tie or hardware combination.

Evidence: `docs/wp05_5_validation.md`, `docs/wp06_4_validation.md`, `tests/test_attention.py`, `tests/test_cached_forward.py`

## 5. Experimental cohorts

These cohorts must remain separate. The recovery gate scored 45 of 48 development questions, but 44 were authored and checkpoint selection had already occurred. The current harder confidence pilot uses twenty unique fit questions with three seeds and sixteen candidates each. No design stratum met the desired mixed-outcome eligibility screen, so the selected strata are explicitly diagnostic-only. The system workload has forty synthetic timing requests. Policy timing uses only four questions, two seeds and three repeats. Neither repeated seeds nor repeated timing runs create new independent questions.

Evidence: `experiments/easy_recovery_completed_20261128.json`, `experiments/wp09_protocol_v1.json`, `experiments/wp10_1_validation_20261129.json`, `experiments/wp10_3_validation_20261130.json`

## 6. High agreement with exclusively wrong candidates

All 960 sampled candidates are incorrect. At sixteen draws, mean agreement is about 91.67 percent, yet winner accuracy remains zero. The raw agreement ECE is 0.9167 and Brier is 0.8625. These numbers describe an uncalibrated failure regime, not a successful calibrator. The implemented logistic fitting pipeline rejects the real collection because it lacks positive groups. Synthetic two-outcome fixtures verify the calibration software separately, and are never substituted as evidence that this model is calibrated. I therefore cannot claim held-out calibrated-policy efficacy.

Evidence: `experiments/wp10_1_validation_20261129.json`, `experiments/wp09_4b_validation_20261129.json`

## 7. Larger K adds cost without coverage gains

The paired comparison consumes increasingly long prefixes of the same ordered sample bank. At every reported K, observed coverage and plurality accuracy stay zero. Increasing K from one to sixteen adds 364.95 mean prefix tokens per question-seed trial. The repeated-answer statistic is categorical: 87.46 percent of slot pairs share the same wrong answer. Binary-error phi is undefined because every error indicator is constant. This is finite-bank evidence at K up to sixteen, not an infinite-sampling limit or a universal failure of test-time scaling.

Evidence: `experiments/wp10_1_validation_20261129.json`, `experiments/wp10_2_validation_20261129.json`

## 8. Observed failure examples

The first question asks for 112 minus 30. The representative trace instead uses 12 minus 30, producing minus 18. That displayed subtraction is locally consistent, but it answers a different operation. The second example keeps 27 and 65 but incorrectly asserts 122. Both cases have valid final-answer formatting and high vote shares. The five curated cases are distinct questions selected by a fixed hash and stratum rule. They are observations about outputs, not five causal explanations of internal model reasoning. Exact literal arithmetic checks do not prove trace faithfulness.

Evidence: `experiments/wp10_4_error_cases_20261130.json`

## 9. KV cache performance depends on prompt length

The cached and uncached paths generate identical token IDs in this measured system workload. At length 2,048 the cached decode median is 13.173 tokens per second, versus 4.974 uncached, a ratio of about 2.65. The cache is slower at lengths 128 and 512 in this explicit implementation. I do not claim a universal speedup. The longest prompt uses a context-capacity-only copy of 2,064 positions, with unchanged weights; the trained native context remains 1,024. Peak allocated memory also does not establish a memory saving or concurrent contention.

Evidence: `experiments/wp10_3_validation_20261130.json`

## 10. Logical savings overstate avoided physical work

On the same four-question timing subset, consensus versus fixed-K16 saves 65.60 percent of logical prefix tokens, but only 37.52 percent of physical tokens and 38.74 percent of mean request latency. The quantities are ratios of means. When a batch of eight candidates is already launched, stopping after reading two does not undo the work on the other rows. Fixed-K1 and fixed-K4 consequently launch the same eight rows in this protocol. These are actual local GPU clocks, not replay elapsed time. They cannot establish accuracy-preserving useful stopping because the source cohort has no correct sampled candidate.

Evidence: `experiments/wp10_3_validation_20261130.json`

## 11. Demo and one-command reproducibility

I will run the prepared command or show its recorded output if the runtime is unavailable. Reproduction verifies the kit hashes and installed code, re-audits the frozen evidence, and runs selected-900 twice with seed 42. The fresh Windows CPU installation reproduced ten result files and all five PNGs, with exact repeated token IDs. The example question may receive a wrong answer; the CLI correctly leaves correctness and calibrated confidence null. Re-audited historical GPU clocks are not new CPU timing measurements. Allow about twenty seconds for the command; use the technical dry-run receipt as the fallback.

Evidence: `experiments/wp11_3_validation_20261130.json`, `docs/wp11_demo.md`

## 12. Conclusions and remaining scientific limits

The contribution is a working from-scratch system and an auditable diagnostic study. The pilot shows confident repeated errors, while profiling shows why logical and physical cost must be separated. I do not claim a new stopping algorithm, a universal failure of self-consistency, or useful accuracy-preserving savings. A stronger study requires mixed correct and incorrect validation outcomes, controlled factors, then separately fitted calibration and threshold selection before held-out assessment. Memory-constrained policy learning remains future work, gated on observed concurrent VRAM contention.

Evidence: `experiments/wp10_4_validation_20261130.json`, `reports/paper/paper_review.md`

## 13. Backup: all five audited failure questions

Seed 42, K16, fixed hash/stratum selection. All five representative outputs are format-valid, and all candidates in these prefixes are wrong. Cases describe output properties, not internal causes. Gold is evaluator-only.

Evidence: `experiments/wp10_4_error_cases_20261130.json`

## 14. Backup: policy definitions

Fixed-K uses plurality with earliest-observed tie breaking. Invalid numeric answers abstain but stay in the denominator. Raw agreement is not calibrated. The CGES-style rule uses response LNS with 17 fixed slots and anonymous unseen slots; it is not a full paper reproduction or a theorem-backed correctness posterior. Synthetic selected thresholds are not applied to the real model.

Evidence: `src/llm_scratch/reasoning/voting.py`, `docs/wp09_policies.md`, `https://arxiv.org/abs/2511.02603v1`

## 15. Backup: calibration protocol and scientific gaps

Current collection is only a calibration_fit subset. Reserved threshold and confidence evaluation partitions remain unopened. Earlier capability experiments used their own test splits, so do not claim the project has never used test data. The implemented logistic model has four observable features and requires positive and negative groups. Real calibration, learned thresholds and controlled checkpoint/temperature comparisons are not established.

Evidence: `docs/wp09_calibration.md`, `experiments/wp09_protocol_v1.json`, `docs/wp07_5_validation.md`

## 16. Backup: references and provenance

Full eleven-reference bibliography is in the paper. Foundational sources are cited here and in the relevant speaker notes. Evidence comes from versioned receipts; full20 offline accuracy is never pooled with subset online clocks. Main bank: 8752dbb5c275; checkpoint: 6b24c29a7be8; tokenizer: 49187f5c5a80. Full hashes are in the source map and handoff manifest.

Evidence: `reports/paper/references.bib`, `reports/paper/claims.json`, `reports/paper/paper_sources.json`, `https://arxiv.org/abs/1706.03762`, `https://arxiv.org/abs/2201.11903`, `https://arxiv.org/abs/2203.11171`, `https://proceedings.mlr.press/v70/guo17a.html`, `https://arxiv.org/abs/2305.07759`, `https://arxiv.org/abs/2110.14168`, `https://aclanthology.org/P16-1162/`, `https://arxiv.org/abs/2104.09864`, `https://arxiv.org/abs/1910.07467`, `https://arxiv.org/abs/2002.05202`, `https://arxiv.org/abs/2511.02603v1`

## Demo fallback

If the live command is slow or unavailable, show the saved reproduction report and prediction output. Explain that the technical dry run verified exact same-seed token IDs; the example answer can be wrong. Do not present historical latency as a newly measured demo result.

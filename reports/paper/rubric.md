# Official grading rubric: evidence and remaining work

User-provided weights, 30 November 2026. Total: 100%. No grades are assigned.
Readiness labels describe evidence availability, not marks or instructor approval.

| Criterion | Weight | Evidence readiness | Claims | Next deliverable |
| --- | ---: | --- | --- | --- |
| Tokenizer | 10% | Implementation evidence available | C02 | WP11.2 / WP11.3 |
| Transformer architecture correctness | 10% | Implementation evidence available | C01, C03, C09 | WP11.2 |
| KV cache from scratch | 10% | Implementation and measured evidence available | C08, C09 | WP11.2 / WP11.3 |
| Objective evaluation and error analysis | 10% | Diagnostic evidence available; efficacy partial | C04, C05, C06, C07, C10, C12, C16 | WP11.2 / WP11.4 |
| Scientific-format technical report | 10% | Proposal and outline prepared; full paper pending | C15, C16 | WP11.2 |
| Presentation | 10% | Pending | Pending | WP11.4 |
| Defense | 10% | Pending | Pending | WP11.4 |
| Specialized research direction | 20% | Bounded research evidence; efficacy partial | C04, C05, C06, C07, C10, C12, C16 | WP11.2 / WP11.4 |
| Improvements | 10% | Scoped measured comparisons; instructor judgment pending | C08, C10, C11 | WP11.2 / WP11.4 |

## R01: Tokenizer

Original label: Tokenizer (10%).

Byte-BPE implementation, Unicode/round-trip/unknown/special-token coverage, codec reuse and real-document acceptance receipt.

**Remaining:** Write compact method and demonstration; preserve tokenizer hash with checkpoint.

Evidence:

- `docs/wp04_tokenizer.md`
- `experiments/wp04_validation_20261105.json`
- `tests/test_tokenizer.py`

## R02: Transformer architecture correctness

Original label: Tính Chuẩn xác của Kiến trúc Transformer (10%).

Architecture, shapes/gradients/overfit, causality and padding checks; actual training evidence.

**Remaining:** Present equations/masking and architecture table with actual 46.15M count, not legacy filename.

Evidence:

- `docs/wp05_architecture.md`
- `docs/wp05_5_validation.md`
- `tests/test_attention.py`

## R03: KV cache from scratch

Original label: KV Cache (From Scratch) (10%).

Static per-layer caches, prefill/decode, position bounds and cached equivalence; actual local latency/VRAM profiling.

**Remaining:** Describe numerical tolerances and hardware scope; show short-prompt overhead as well as L2048 improvement.

Evidence:

- `docs/wp06_inference.md`
- `docs/wp10_online_profiling.md`
- `experiments/wp10_3_validation_20261130.json`

## R04: Objective evaluation and error analysis

Original label: Đo lường Đánh giá Khách quan & Phân tích Lỗi (Evaluation & Error) (10%).

Frozen bank, raw reliability, accuracy-cost tables, K ablation, undefined phi, five failures and separate online costs.

**Remaining:** Explain single-outcome limitation, uncollected CP/T study and missing calibrated/held-out efficacy; do not infer full scientific acceptance.

Evidence:

- `experiments/wp10_4_validation_20261130.json`
- `experiments/wp10_1_validation_20261129.json`
- `experiments/wp10_2_validation_20261129.json`
- `experiments/wp10_3_validation_20261130.json`
- `experiments/wp10_4_error_cases_20261130.json`

## R05: Scientific-format technical report

Original label: Báo cáo Kỹ thuật Chuẩn Format Khoa học (10%).

English two-page proposal, IEEE two-column report outline, claim ledger and verified initial bibliography.

**Remaining:** Write/render 6-8-page full report; verify citations, figure captions and supplied identity/template. Proposal is not the final paper.

Evidence:

- `reports/paper/proposal.json`
- `reports/paper/outline.md`
- `reports/paper/references.bib`

## R06: Presentation

Original label: Trình bày (10%).

Slide narrative can use existing audited evidence; no finished deck or rehearsal acceptance yet.

**Remaining:** Build slides and timing plan; explain model, failure result, cost distinction and limitations; rehearse live demo.

Evidence:

- `reports/paper/outline.md`

## R07: Defense

Original label: Phản biện (10%).

Claim guardrails identify likely questions; no completed Q&A set or dry run yet.

**Remaining:** Prepare answers on all-wrong pilot, development/test separation, calibration, same-bank fairness, batch overshoot, novelty and alternative explanations.

Evidence:

- `reports/paper/claims.md`

## R08: Specialized research direction

Original label: Phát triển được hướng chuyên sâu (20%).

Confidence reliability, finite-bank repeated errors and physical-versus-logical cost constitute the specialized diagnostic study.

**Remaining:** Connect hypotheses to observations and threats; distinguish descriptive research from unestablished calibrated efficacy and future memory-constrained RL.

Evidence:

- `experiments/wp10_4_validation_20261130.json`
- `experiments/wp10_2_validation_20261129.json`
- `experiments/wp10_3_validation_20261130.json`
- `reports/paper/outline.md`

## R09: Improvements

Original label: Có cải tiến (10%).

Cached/uncached L2048 decode ratio2.6485; consensus physical/latency savings; development recovery6/48 to45/48. These are separately scoped comparisons.

**Remaining:** State baselines and conditions; cache is also core rubric work, recovery is development-only, and consensus does not establish accuracy-preserving efficacy. Do not count these as a new algorithm or guaranteed marks; grader decides improvement credit.

Evidence:

- `experiments/wp10_3_validation_20261130.json`
- `experiments/easy_recovery_completed_20261128.json`

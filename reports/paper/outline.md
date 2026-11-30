# IEEE paper outline

**Language:** English. **Format:** IEEE two-column. **Length:** 6-8 pages.
Working budget: **7 pages including references**; this inclusion is a planning
assumption until the instructor's exact template/page-count convention is supplied.
No author, affiliation, or submission identifier has been invented.

**Title:** When Does Confidence-Gated Test-Time Scaling Fail? A Study of Reliability
and Compute Efficiency in Small Language Models.

The central result is a scoped negative diagnostic, supported by a working
from-scratch system. The paper must distinguish engineering correctness, observed
pilot behavior, and unestablished scientific efficacy.

| Section | Pages | Content and evidence |
| --- | ---: | --- |
| Abstract | 0.20 | Objective, 46.15M model, 20-question fit pilot, high wrong agreement, physical-cost distinction. C01, C03-C07, C10. |
| I. Introduction | 0.70 | Research questions H1-H3; motivation; bounded contributions; no new stopping algorithm claim. |
| II. Related Work | 0.50 | Transformer, byte BPE, CoT, self-consistency, calibration, small-model corpora. Cite primary sources; distinguish CGES-style project heuristic from an exact external replication. |
| III. Methodology | 1.20 | Tokenizer train/encode/decode; model equations and causal/padding masks; RoPE offsets; cache prefill/decode; generation; ordered bank/replay; plurality/ties/invalid answers; confidence features and policy information boundary. C01-C03, C09. |
| IV. Experimental Setup | 1.00 | Training lineage and actual runtime precision; generated arithmetic splits; question-group provenance; development gates; selected-900; fit pilot, seeds/T/K; hardware; timing scope and physical batch charging. Separate earlier tests/GSM8K. C02-C04, C08-C11, C13-C15. |
| V. Results | 1.60 | Accuracy/coverage/plurality by difficulty and K; raw reliability (not fitted calibration); finite modal stability/error-pair agreement; paired K ablation; measured online profiling on separate cohorts; five trace-audited failures. C04-C12. |
| VI. Discussion | 0.70 | Capability gate versus repeated errors; logical/physical/latency cost gap; practical benefit of cache scoped to L; alternative interpretations; missing CP/T contrasts and calibrated efficacy. C06-C12, C16. |
| VII. Ethics and Limitations | 0.50 | Small single-outcome pilot, dependence, development selection, prior test usage, licensing/redistribution, confidently false reasoning, hardware specificity, no causal trace claim. C12-C16. |
| VIII. Conclusion | 0.20 | Bounded findings and reproducibility contributions; conditional next steps, no universal failure claim or unrun result. |
| References | 0.40 | Verified primary bibliography; add implementation-specific sources when drafting equations. |

## Planned tables and figures

1. **Table I: system and experiment registry.** Actual model dimensions and tokenizer;
   training lineage; separate development, pilot, historical GSM8K, system, and policy cohorts.
2. **Table II: finite-bank accuracy-cost trade-off.** K=1,2,4,8,16; 20 unique questions,
   60 question-seed trials. Explicit sampled-at-1 label. Do not label this greedy.
3. **Figure 1: system/data boundary.** Training -> checkpoint -> ordered bank ->
   gold-free policy replay -> evaluator. References enter evaluator only.
4. **Figure 2: raw reliability and finite-K modal/error behavior.** Reuse audited
   WP10.4 exports. Show undefined phi as undefined, never as zero or one.
5. **Figure 3: online profiling.** Cache/uncached by L, and prefix versus physical
   tokens versus latency on the four-question subset. No pooled accuracy/latency frontier.
6. **Table III: five failures.** Question, prediction, gold, vote share, observed
   trace issue and scope. Five questions do not imply five disjoint causal classes.
7. **Table IV or appendix space: acceptance and missing evidence.** Controlled
   checkpoint/temperature contrasts and real calibration/held-out efficacy stay unmeasured.

Tables/figures must carry source-run/config/seed identifiers, units, cohort sizes,
precision, and rounding definitions. Preserve the canonical JSON values in the claim
ledger; do not transcribe numbers from screenshots. Timing speedup is a ratio of
reported medians; policy savings use ratios of means, not means of per-request ratios.

## Required narrative safeguards

- Explain that the 45/48 recovery gate is development-only and dominated by authored
  questions. It does not contradict the fresh, harder all-wrong pilot.
- Earlier capability protocols used test partitions. Only the current locked
  confidence evaluation partitions remain unopened; never claim no test was ever used.
- The older 16-question GSM8K probe is supplementary and uses different checkpoints.
- Raw agreement ECE/Brier on an all-wrong fit set describe a failure mode, not a
  validated calibrator. Synthetic calibration tests establish software behavior only.
- No significance/generalization inference from 20 questions or repeated timings.
- No A100 performance, infinite-K saturation, concurrent contention, RL or novel
  confidence-stopping algorithm claim.

## Next phase boundary

WP11.2 writes and renders the full IEEE paper, resolving author/affiliation and
exact template when available. WP11.3 verifies demo/reproduction from README;
WP11.4 prepares slides/defense and the submission freeze. This outline does not
mark those deliverables complete.

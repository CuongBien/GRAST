# Final defense insert - 7 December 2026

Use the validated December 1 deck as the historical experiment, together with page 8
of `output/pdf/grast_paper_final.pdf` (or `grast_final_addendum.pdf`). The original deck
is preserved. Its all-wrong fit cohort and online timings are not the selected400
temperature matrix. These notes supersede statements that the entire project is still
all-wrong or that no development temperature comparison exists.

## Ten-minute plan

| Segment | Seconds |
| --- | ---: |
| Slide 1: question and scope | 20 |
| Slide 2: motivation | 40 |
| Slide 3: tokenizer and architecture | 60 |
| Slide 4: KV cache | 45 |
| Slide 5: historical bank and leakage boundary | 40 |
| Slide 6: policies and fairness | 40 |
| Slide 7: historical all-wrong finding | 30 |
| Slide 8: historical raw reliability | 30 |
| Slide 9: separately scoped physical cost | 45 |
| Slide 10: historical error analysis | 40 |
| Show final appendix: selected400 temperature result | 80 |
| Slide 11: demo or declared recorded fallback | 60 |
| Slide 12: conclusion and explicit stopping rule | 70 |
| Total planned | 600 |

This is a timing plan, not an observed rehearsal. Existing backup slides remain optional.

## Eighty-second current-results script

“The earlier bank was a useful failure case, but it is not the final capability result.
We subsequently froze a contextual selected400 checkpoint and a bounded development
ablation. It uses 48 metadata-selected prompts from 24 numeric pairs, plus four separately
reported regressions, three temperatures and two seeds. There are 4,992 candidates.

Greedy solves 45 of the 48 core prompts. At K=4, temperatures 0.8 and 1.2 each solve
46 in both seeds, about a two percentage-point observed gain at roughly four times the
tokens. Increasing to K=16 returns to 45. More sampling makes correct answers available
in additional cases but does not reliably make plurality select them.

For example, on 184 minus 180 the true answer is four. At temperature 0.4 both trials
produce the wrong answer 96 in all sixteen draws. Agreement alone is not a guarantee.

These are reused development facts, not held-out efficacy. The final audit reproduces
the cloud tables and decisions byte-for-byte without new inference. We stop at this
declared budget and report the mixed result. Real calibrated stopping efficacy remains
unestablished; it is future work, not another required experiment for this submission.”

## Final conclusion script

“The delivered contribution is a working from-scratch language-model system and an
auditable study of the limits of confidence-based sampling. Tokenizer, architecture,
cache, training/checkpoint handling, sample storage, replay and evaluation have their
own checks. We distinguish coverage, selected-answer accuracy and physical versus
logical cost. The latest result shows a small intermediate-budget development gain,
with unanimous wrong consensus as a concrete counterexample to naive confidence.
The research collection is now closed. We neither claim a new stopping algorithm nor
claim learned-threshold or held-out efficacy that was not measured.”

## Current-result defense corrections

1. **Is the model always wrong?** No. The historical twenty-question fit bank was all
   wrong; selected400 greedy is 45/48 on this narrow, reused synthetic development panel.
   Different checkpoints/cohorts prevent treating that difference as a matched causal gain.
2. **Is there an improvement?** K=4 at T=0.8/1.2 changes 45/48 to 46/48 in both seeds,
   at about four times the tokens. This is a small descriptive development observation,
   not significance or held-out validation. Cache and physical-cost improvements have
   their separately reported historical scopes.
3. **Why not use K=16?** Its core plurality is 45/48 in every setting. Coverage can rise
   to 48/48 while the selected answer remains wrong on three prompts.
4. **Why stop now?** The prespecified final budget is complete, all outputs are retained
   and the verification/limitations are documented. Accuracy improvement is not the
   stopping criterion. New experiments need a separate scope.
5. **Is WP09 empirical calibration complete?** No. The framework and synthetic checks
   exist; real learned confidence thresholds and protected evaluation remain unestablished.
   The report records that scientific gap rather than substituting a synthetic result.
6. **Can the result be reproduced?** The final local handoff contains the matching wheel,
   checkpoint/tokenizer, three banks, separate references, source and the audit command.
   The final tables were re-scored and replayed exactly across the recorded cloud/local
   Python versions. Actual speech delivery and grading are human actions, not verified code.

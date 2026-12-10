# Subtraction diagnosis - 1 December 2026

The repaired model fits all 256 familiar-R1 training facts in its two weakest
subtraction regimes exactly, but fails to generalize reliably to new facts.
For mixed two/three-digit subtraction, the most localized bottleneck is the
tens position. Operand copying and sign selection work on these paired probes;
most wrong answers differ from the reference by a nonzero multiple of ten.

This is an inference-only development diagnosis of checkpoint
`821e454769d90653106ada723c2fee8ef28bfd414216421a105e6f20c1d7c657`.
It does not prove the model's internal algorithm or establish that memorization
is its only mechanism. Weights and the original development gate remain unchanged.

## Frozen test design

The plan is written before inference to `artifacts/subtraction-diagnosis/v1/plan.json`.
It contains:

- All 128 R1 training facts in medium/three-digit subtraction and all 128 in
  three/three-digit subtraction, with no selection on their model outcomes.
- 32 authored base pairs `(a,b)` in 31-99, balanced across positive/negative
  difference and magnitude-borrow/no-borrow (eight base pairs per cell).
- Four paired questions per base: `(a,b)`, `(a+100,b+100)`, `(a+100,b)` and
  `(a,b+100)`. Their correct answers are respectively `d,d,d+100,d-100`.
- Every transformed pair excludes all repair train/selection/gate groups and
  the 337 previously protected/diagnosed groups. The 128 transformed groups are
  also disjoint between the new base pairs. Earlier warm-start exposure is not
  certified absent.

There are 384 unassisted generations, two oracle diagnostic modes on the 128
paired questions, and teacher forcing on the same 384 references: 640 primary
predictions, plus 16 cache-check completions. RTX 4060 Laptop, FP32,
deterministic, TF32 off, one CPU thread,
batch eight, greedy, at most 64 new tokens. Model package fingerprint remains
`16b8abe55baca928e66789349ad353cd0fd5702061a8ed6d2619ae4ca86ca99c`.

## Train fit and paired generalization

| Question group | Correct |
| --- | ---: |
| Training: 31-99 / 100-199 subtraction, familiar R1 | 128/128 |
| Training: 100-199 / 100-199 subtraction, familiar R1 | 128/128 |
| New paired `a-b`, both 31-99 | 29/32 |
| New paired `(a+100)-(b+100)`, both 131-199 | 14/32 |
| New paired `(a+100)-b` | 13/32 |
| New paired `a-(b+100)` | 7/32 |

All 256 training sequences match the complete canonical target token IDs,
including trace, final and EOS. On the 128 new paired questions, the model
preserves the operands/operator in every generated equation.

Adding 100 to both operands keeps the mathematical answer, sign and magnitude
borrow pattern unchanged. Nevertheless, 16 of the 29 correctly solved base
questions become wrong under that transform. Across all 32 pairs the base and
transformed predictions are equal on only 14, including one shared wrong answer.

The first three examples by frozen base order where the base is correct and the
common-offset version is wrong are:

| Base question and model answer | Equivalent offset question | Offset model answer | Correct answer |
| --- | --- | ---: | ---: |
| 97 - 52 -> 45 | 197 - 152 | 15 | 45 |
| 96 - 42 -> 54 | 196 - 142 | 135 | 54 |
| 96 - 75 -> 21 | 196 - 175 | 31 | 21 |

This is a behavioral failure of numeric translation/generalization. It is not
a proof of a particular attention, memory or internal arithmetic mechanism.

The new 14/32 result must not replace the old 1/40 three/three-digit gate result.
The gate contains eight fixed facts with five wordings in 100-199; this diagnosis
uses 32 different matched bases, R1 wording only, and lifted operands in 131-199.
Their purposes and distributions differ, and the model has not been trained again.

## Mixed two/three-digit failure is concentrated in the tens position

On the 64 mixed paired questions:

- Correct final: 20/64 (13 high-minus-low and 7 low-minus-high).
- Correct operand/operator copy: 64/64.
- Correct sign: 64/64, including wrong magnitudes.
- There are 44 wrong answers. Of these, 43 have the correct absolute units digit
  and differ from the reference by a nonzero multiple of 10.

The digit-token audit supplies the preceding gold tokens when predicting each
result token. It therefore tests conditional prediction, not free-generation
accuracy:

| Result-token scope, mixed cases | Top-1 correct |
| --- | ---: |
| Negative sign token | 32/32 |
| Standalone hundreds token | 24/24 |
| Standalone tens token | 16/56 |
| Joint hundreds+tens token | 5/8 |
| Units token | 63/64 |

The tokenizer merges the spelling `10` into one token. In -199..199 this affects
24 numeral spellings. A token spanning two positions is explicitly counted as
a joint observation, not as two independently predicted digits. For example,
`105` has a joint hundreds+tens token and a separate units token. The paired
base/common-offset questions have identical correct answer tokens, so answer
tokenization is held constant within that comparison.

## Prefix interventions

| Paired group | Free | Supply correct operands | Supply all but the last correct numeric token |
| --- | ---: | ---: | ---: |
| Two digits / two digits | 29/32 | 29/32 | 29/32 |
| Common-offset three / three | 14/32 | 14/32 | 23/32 |
| High minus low | 13/32 | 13/32 | 32/32 |
| Low minus high | 7/32 | 7/32 | 31/32 |

Correct operand prefixes leave accuracy unchanged. On mixed cases, supplying
the correct higher-result prefix allows 63/64 final answers. This provides part
of the answer and is **not** an improvement in unassisted model accuracy. It
localizes a remaining problem before the final numeric token/copying stage.

Prefixes are cut at native token boundaries. A character cut inside the merged
`10` token would change the tokenization and invalidate this intervention's
interpretation. All 256 supplied prefixes are verified against native canonical
target token prefixes.

Common-offset three/three-digit subtraction is less localized: among 18 wrong
answers, three have wrong signs and eight have wrong absolute units digits.
The broader loss of offset invariance is therefore not explained by a tens-only
error on every three-digit question.

## Verification and limitations

- Rechecked all 640 predictions from generated IDs; correctness and trace flags match.
- Verified all 256 native oracle prefixes and all 256 exact training sequences.
- Cached/uncached IDs match on eight paired questions covering all four views.
- Nine focused tests pass, including fact isolation, offset identities, merged
  numeric roles, prefix boundaries, input drift and invalid-answer accounting.
- No model/training package change, extra training, calibration or confidence
  threshold selection occurs. Old reserved confidence payloads are not opened.
- These are post-hoc authored diagnostics. The four views share base facts;
  they are not 128 independent draws from a benchmark population.

## Next repair hypothesis

The first repair removed range/template coverage gaps, but a small set of
one-line equations still does not establish a reusable subtraction procedure.
The next experiment should teach and test place value explicitly: digit
subtraction, borrow state, magnitude comparison/sign, and recomposition of a
result. Its validation should include both new operand pairs and the common-offset
identity, while retaining ordinary final-answer accuracy and the old frozen gate.

A controlled comparison with matched budgets is still needed before claiming
that digit-wise supervision fixes the failure. This diagnosis alone does not
justify an architecture change, a larger model or an automatic training extension.
No new training kit or long run is launched in this diagnostic phase.

## Reproduce

```text
python scripts/diagnose_subtraction.py prepare --output artifacts/subtraction-diagnosis/repeat
python -u scripts/diagnose_subtraction.py run --output artifacts/subtraction-diagnosis/repeat
```

The pinned repaired checkpoint, tokenizer and original prepared data must be
present. Raw rows, outputs and teacher-forced observations remain local.
Aggregate evidence: `experiments/subtraction_diagnosis_20261201.json`.

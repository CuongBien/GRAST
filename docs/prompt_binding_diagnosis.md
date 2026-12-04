# Prompt binding: controlled diagnosis

The balanced selected-800 model has two visible binding failures. In this small
matched pilot, replacing `addition` with the familiar word `sum` improves addition
in one field layout from **0/12 to 7/12**. More seriously, when the labeled right
operand appears before the labeled left operand, subtraction follows that textual
order: **12/12 R1 equations reverse the required operands**, for each operator cue
when the operation field is last. A symbol alone does not reliably fix the problem.

These are input-sensitivity findings on previously observed development expressions,
not a new held-out score or an improvement to the model. Weights are unchanged.
The [balanced stage's original results](balanced_arithmetic_completed.md) remain intact.

## Design and inference boundary

The protocol was committed as `75fb682` before generation. Twelve fact groups
were selected from the existing main gate using only operand bands, operand order
and a fixed hash seed. Each of six band combinations contributes one ascending
and one descending pair. Both addition and subtraction are tested, giving 24
expressions. No question is selected based on model correctness.

Each expression has 16 equivalent wordings:

- Trained R1, symbolic and first/second controls; the previously tested ordered-pair form.
- A 3 x 2 x 2 field-layout grid: noun (`addition/subtraction`), symbol (`+/-`),
  familiar word (`sum/difference`); operation first/last; left/right or right/left
  field order. Labels retain the same capitalization when moved. Logical operand
  roles and the mathematical answer never change when field order changes.

There are **384 analyzed outputs**: 96 archived controls plus 288 new interventions.
Eight archived controls are additionally regenerated in their original eight-row
batch order and match exactly. Total new completions: **296**, producing **46,954
tokens**, below the predeclared maximum of 75,776. Generation is greedy FP32,
batch eight, seed 42, maximum 256 new tokens, on an RTX 4060 Laptop GPU.

The model receives only the question-only schema and its normal `<think>` start.
No correct operator, operands, reasoning or result are prefilled as generated text.
Question variants are authored from known expression semantics; this does not
demonstrate an autonomous input normalizer for arbitrary questions. Cached controls
were independently audited in the prior review and are validated again here.

## Matched results

All entries below are correct final answers out of 12 for each operator.

| Control | Addition | Subtraction |
| --- | ---: | ---: |
| R1 | 10 | 12 |
| Symbolic | 11 | 12 |
| First/second | 11 | 12 |
| Ordered pair | 2 | 1 |

| Cue | Operation position | Field order | Addition / 12 | Subtraction / 12 |
| --- | --- | --- | ---: | ---: |
| Noun | First | Left, right | 0 | 1 |
| Noun | First | Right, left | 1 | 1 |
| Noun | Last | Left, right | 0 | 8 |
| Noun | Last | Right, left | 0 | 0 |
| Symbol | First | Left, right | 2 | 1 |
| Symbol | First | Right, left | 2 | 1 |
| Symbol | Last | Left, right | 1 | 7 |
| Symbol | Last | Right, left | 1 | 0 |
| Familiar word | First | Left, right | 2 | 1 |
| Familiar word | First | Right, left | 6 | 0 |
| Familiar word | Last | Left, right | 7 | 9 |
| Familiar word | Last | Right, left | 7 | 0 |

Moving the operation to the front is not a general repair. For subtraction, none
of the six operation-first configurations preserves the correct R1 operand values
on any of the 12 expressions; the decreased reversal count there reflects other
malformed/changed expressions, not correct role binding. Familiar-word cues can
preserve the operation while the model still corrupts numeric fields or R1 rendering.

Addition is commutative: reversing the emitted addends can remain mathematically
valid. Primary correctness and value-preservation diagnostics allow this. Strict
canonical trace verification can still reject such a response; it is not the sole
measure of semantic correctness in this diagnosis.

## Concrete paired examples

For logical operands 71 and 81, the required subtraction result is -10:

| Input form | Generated R1 | Final |
| --- | --- | ---: |
| R1 difference of 71 and 81 | `71 - 81 = -10` | -10 |
| Left 71; right 81; operation difference | `71 - 81 = -10` | -10 |
| Right 81; Left 71; operation difference | `81 - 71 = 10` | 10 |

Only field order changes in the last two questions; the labels still specify
left=71 and right=81. This is consistent with a first-mentioned-number shortcut
in the output. It does not establish a specific internal attention mechanism.

For the same numbers under addition, the answer is 152:

| Operation field, left/right order | Generated final |
| --- | ---: |
| `addition` | -10 |
| `+` | 0 |
| `sum` | 152 |

The full inputs, traces and question IDs are in
`experiments/prompt_binding_cases_20261204.json`. These examples illustrate the
full tables; they do not replace the counts. The small pilot reuses expressions
across contexts, so context-trial counts are correlated and no population-level
significance or broad language-generalization claim is made.

## Prepared next-stage data contract

The next repair should explicitly supervise interpretation before arithmetic:

```text
Op = -; A = 71; B = 81.
S = -; H = 81; L = 71.
... existing correct subtraction columns ...
R1 = 71 - 81 = -10.
```

`A` and `B` are logical left/right roles, not first/second numbers in the text.
This prefix is **part of the target the model must generate**, not an inference
hint filled from a reference file. Whole-question training should include paired
field permutations (same answer), logical-role swaps (subtraction answer changes),
and operation swaps on the same numeric pairs. Retain both column algorithms and
balanced operator token exposure. Checking the operator alone is insufficient.
The previous curriculum alternated logical operand values while still mentioning
the logical left operand first. That did not teach label-preserving field permutations.

Forty-eight concrete target examples are prepared from **six original parent
training groups**, with both operations, logical operand orders and physical field
orders. None uses this diagnostic's gate groups. All prompt labels are masked and
the interpretation prefix begins after the inference prompt; sample frames fit
within 229 tokens. See `experiments/operator_binding_target_draft_20261204.json`.
These are a target contract and examples, not a complete training dataset or a
frozen cloud-training protocol. No new training is executed in this phase.

Before that stage runs, it needs a complete corpus/isolation audit and frozen
selection, evaluation and compute budget. There are only **seven** remaining
indexed-fresh non-equal small-small pairs after the current exclusions. The former
four-selection/eight-gate allocation cannot simply be repeated under the same
constraints. A smaller allocation or explicitly labeled reused development panel
must be decided during data construction. No exclusion is silently relaxed.

All forms in this diagnosis are now observed development forms. If they are taught,
their later performance is trained-form transfer, not new unseen-wording success.
Keep primary answer accuracy comparable with the source and report interpretation
coverage/accuracy separately; source models without the new prefix must not be
declared semantically wrong merely for lacking its syntax. An external canonicalizer
would be a separately labeled baseline, not an improvement to raw model understanding.

## Verification and reproduction

The plan regenerates byte-for-byte. All 384 outputs are independently rescored,
prefix hashes and the exact question-only schema checked, and cached outputs
matched to their archived source. All eight replay sequences match, source weights
retain SHA256 `89694332684f5d273e1a64346f1e732aff1554d13749b59e7731d466f96c7add`,
and the implementation fingerprint remains unchanged. Ten focused tests pass;
the earlier full training suite is not claimed as rerun.

Artifacts: `artifacts/prompt-binding-diagnosis/20261204`. The protocol and receipt
are `experiments/prompt_binding_protocol_20261204.json` and
`experiments/prompt_binding_diagnosis_20261204.json`.

```text
python scripts/diagnose_prompt_binding.py prepare --output artifacts/prompt-binding-diagnosis/repeat
python -u scripts/diagnose_prompt_binding.py run --output artifacts/prompt-binding-diagnosis/repeat
python scripts/verify_prompt_binding.py --directory artifacts/prompt-binding-diagnosis/repeat --output artifacts/prompt-binding-diagnosis/repeat-verification.json
```

Keep the pinned source checkpoint, gate evidence and original implementation when
repeating. This phase changes no weights, old bank, paper, gate metrics or confidence
thresholds. No reserved confidence payload, cloud training job, GitHub push or merge
is used.

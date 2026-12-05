# Arithmetic context and role-language diagnosis

The selected-1,600 model solves every probed standalone column task, but still
predicts the wrong sign, carry/borrow state or place-value digit inside several
complete problems. Role interpretation is also sensitive to literal spelling:
changing only `Left operand` to `left operand` reduces correct interpretation
from **48/48 to 30/48** in this matched pilot. These findings support a repair
focused on complete-problem state transitions and input-form robustness.
No weights change in this phase, and no improved capability score is claimed.

This follows the [completed operator-binding review](operator_binding_completed.md).
It is a posthoc diagnostic using observed development facts and known training
primitives, not a new held-out benchmark or a causal account of internal computation.

## Frozen boundaries and sample construction

The protocol was committed as `4a73ee3` before inference. It pins model SHA256
`e04a593ff4091bff2e5f4e5bc135916c99936179d848d7449e784166ecdc1a7b`,
the shared BPE, implementation and all question/reference inputs. The plan and
six payloads regenerate byte-for-byte. Generation is greedy FP32, batch eight,
seed 42, at most 256 new tokens, on the local RTX 4060 Laptop GPU.

There are three distinct parts:

- **Role-language grid:** 12 unordered development pairs, one ascending and one
  descending per operand-band combination, both operators: 24 expressions.
  Hash selection does not use correctness. Each expression receives eight
  family/label/order variants and two exact trained capitalization controls,
  giving 240 outputs, of which 96 are archived controls.
- **Arithmetic context cases:** the five previously observed persistent failures
  and five correct same-regime controls. Control selection prefers matching
  operand order/sign and excludes reused control IDs. This selection deliberately
  conditions on earlier correctness. Whole-question traces are reused from the
  audited archive, not generated again or treated as new evaluation observations.
- **Column primitives:** each context contributes its correct units/tens input
  states under two existing prompt forms. After deduplication, there are **38
  exact training examples**. Incoming carry/borrow is given explicitly in these
  standalone questions by task definition; success does not show the model can
  derive that state from a full problem.

There are **278 primary free outputs**: 240 role outputs and 38 atomic outputs.
Of these, 182 are newly generated and 96 cached. Eight original-batch replay
checks are additional and excluded from those denominators. All eight match
their archived token sequences and finish reasons. Total new completions are
**190**, producing **28,048 tokens**, below the frozen maximum of 48,640.

Every free input is the raw question plus the native reasoning start, with no
gold interpretation, reasoning or answer prefilled. References remain separate.
The field-level teacher-forced analysis below is explicitly a different,
oracle-conditioned measurement.

## Standalone columns versus full-problem context

All **38/38** standalone primitive questions have the correct final digit,
correct outgoing carry/borrow, and exact canonical trace. These cover 19 distinct
operator/digit/incoming-state tuples in two wording forms. The ten whole contexts
reference 40 cell/form associations, with two duplicated questions counted once.

Thus these particular primitive inputs are learned in standalone form. Their
failure in complete problems cannot be summarized as an inability to solve those
same standalone cells. Magnitude comparison and place-value extraction are
separate operations not established by this primitive score.

The conditional check feeds each correct whole-question reference into the
causal model and measures next-token NLL/top-1 on 15 fields. **Gold interpretation
and previous column states are supplied.** These are not raw-inference scores,
not a stopping policy and not an implemented repair. Every field in each correct
control has the correct conditional top-1. Each persistent failure has one
incorrect measured field under the gold prefix:

| Whole context | Wrong field | Gold | Conditional top-1 | Mean field NLL |
| --- | --- | ---: | ---: | ---: |
| 30 - 29 | Sign `S` | + | - | 3.520 |
| 83 - 180 | Tens outgoing borrow `B2` | 1 | 0 | 5.133 |
| 131 - 41 | Tens outgoing borrow `B2` | 1 | 0 | 2.023 |
| 152 + 38 | Tens outgoing carry `C2` | 0 | 1 | 3.439 |
| 199 + 13 | Right hundreds digit in `C` | 0 | 1 | 2.107 |

For example, the standalone cell adding 5, 3 and incoming carry 1 is correct in
both forms, including outgoing carry 0. Inside `152 + 38`, the next-token choice
for `C2` is still 1 even after a correct interpretation and units prefix. Similarly,
the relevant standalone borrow cells are correct while whole-context `B2` is wrong.
For `30 - 29`, the failure begins with magnitude/sign choice; for `199 + 13`, the
hundreds digit of 13 is extracted incorrectly.

This supports context-dependent transition/extraction errors on these cases.
It does not establish an internal mechanism. Later fields here are conditioned
on gold preceding fields; their correctness does not show that a single edited
token would fix free generation. The R1-result measurement follows gold recomposed
values and is copy-conditioned.

## Role-label and format interventions

Within each format family, the lexical intervention changes only
`left/right-hand value` to `left/right operand`; casing, numbers, operation and
surrounding syntax stay fixed. Within each label/family, physical field order
changes while logical roles and the reference answer stay fixed. The format-family
intervention also changes clause syntax and the question tail, so it is not a
single-punctuation intervention.

Counts combine both operations, with **24 expressions per cell**:

| Format / labels | Correct Op/A/B, left first | Correct Op/A/B, right first | Correct final, left first | Correct final, right first |
| --- | ---: | ---: | ---: | ---: |
| Sentence / hand value | 13 | 0 | 16 | 7 |
| Sentence / operand | 14 | 7 | 19 | 11 |
| Fields / hand value | 24 | 0 | 21 | 11 |
| Fields / lowercase operand | 16 | 14 | 14 | 13 |
| Exact trained fields / `Left operand` | 24 | 24 | 21 | 21 |

Three observations matter:

- **Capitalization is a controlled failure trigger.** The lowercase field variant
  differs from the exact trained control by one character, `L` -> `l`, in the
  left label. Across two physical orders, correct Op/A/B and ordered R1 preservation
  fall from 48/48 to 30/48; correct finals fall from 42/48 to 27/48.
- **Familiar punctuation is insufficient.** The field-style `hand value` variant
  has correct Op/A/B for all 24 left-first expressions but none of the 24
  right-first expressions. Correct addition finals can conceal swapped roles
  because addition commutes. In its right-first subtraction subset, finals are
  0/12 correct.
- **Known labels help only part of the sentence family.** On right-first sentence
  subtraction, replacing hand-value labels with operand labels raises correct
  interpretation from 0/12 to 7/12. On addition it remains 0/12. This does not
  demonstrate a general text normalizer or uniform language understanding.

Correct Op/A/B is a strict generated-prefix measure and can also fail because
the prefix is malformed or absent. R1 preservation and primary final correctness
remain separate. In particular, partial interpretation syntax can coexist with
a correct equation; addition accuracy alone is not a role-understanding test.

Three complete posthoc illustrations, with fixed question IDs and both generated
traces, are saved in `experiments/binding_mechanism_examples_20261205.json`.
For one subtraction example, only lowercasing `Left operand` changes the final
from the correct -166 to -195. Illustrations are not additional generation trials.

## Recommended next repair design

Prepare a separately frozen curriculum before another cloud run:

1. Add complete-problem training coverage for magnitude/sign decisions, incoming
   borrow with equal tens digits, units carry without tens carry, and mixed-width
   hundreds extraction. Use existing allowed training facts and independently
   verified targets. The five development failures above are diagnostic examples,
   not a proposed list of gate answers to train on.
2. Teach state transitions in the same context and notation used by full reasoning.
   Explicit digit decomposition and computing local quantities before emitting
   outgoing states are hypotheses to test, not demonstrated improvements. Retain
   arithmetic controls to detect regressions.
3. Augment label casing, sentence/field syntax and physical order together while
   preserving logical A/B. Newly taught forms must be labeled trained forms.
4. Freeze source, compute budget, checkpoint rank and evaluation scope again.
   Only one indexed-fresh non-equal small-small pair remains under the preceding
   exclusions. A reused development panel must be identified as such; do not
   silently claim another fresh balanced allocation.

This phase does not build a new cloud kit or start training. The existing joint
development screen is still failed. No confidence threshold, reserved confidence
payload, old bank or paper is changed.

## Verification and reproduction

All 278 primary free outputs are rescored. Numeric references are independently
recomputed, cached outputs matched to the original archive, and **286 native
prompt hashes** checked including replay. The exact primitive training membership
and correct whole-question teacher references are verified. Source weights and
implementation fingerprint remain unchanged.

The verification receipt regenerates byte-for-byte. A second, direct log-softmax
calculation repeats the ten teacher-forced forwards and checks all **150 fields**:
every argmax agrees and the maximum NLL difference is approximately 1.82e-12.
These are ten unique oracle contexts evaluated twice, not twenty independent
examples, and add no free completions. **Eleven focused tests pass**, including
native-input isolation, column-state derivation and shifted-logit alignment. The
prior full training suite is not claimed as rerun. Ruff and formatting pass.

Frozen artifacts: `artifacts/binding-mechanism-diagnosis/frozen-20261205`.
The earlier `20261205` directory is a preliminary plan with no generation.
The public protocol, result and validation are:
`experiments/binding_mechanism_protocol_20261205.json`,
`experiments/binding_mechanism_diagnosis_20261205.json` and
`experiments/binding_mechanism_validation_20261205.json`.

```text
python scripts/diagnose_binding_mechanisms.py prepare --output artifacts/binding-mechanism-diagnosis/new-repetition
python -u scripts/diagnose_binding_mechanisms.py run --output artifacts/binding-mechanism-diagnosis/new-repetition
python scripts/verify_binding_mechanisms.py --output artifacts/binding-mechanism-diagnosis/new-repetition --receipt artifacts/binding-mechanism-diagnosis/new-receipt.json
```

Use the pinned checkpoint, tokenizer, package and original result evidence.
Repeating generation creates a new run; verification alone reuses the existing
outputs. No cloud job, GitHub push or merge is part of this diagnosis.

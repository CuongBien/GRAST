"""Hand-computed coverage/plurality/calibration oracles and factor separation."""

from dataclasses import replace

import pytest
import test_policy_replay

from llm_scratch.evaluation.metrics import evaluate_groups


def fixture_groups():
    return tuple(
        replace(test_policy_replay.observation(a), question_id=q, difficulty=d, trial_seed=s)
        for q, d, s, a in [
            ("a", "easy", 42, ["4", "8", "4", "8"]),
            ("a", "easy", 43, ["8", "4", "4", "4"]),
            ("b", "hard", 42, ["8", None, "4", "4"]),
            ("b", "hard", 43, ["8", "8", "8", "4"]),
        ]
    )


def test_observed_coverage_majority_candidate_accuracy_and_raw_calibration_oracles():
    r = evaluate_groups(fixture_groups(), {"a": "4", "b": "4"}, [1, 2, 4])
    assert len(r["cells"]) == 27 and len(r["trials"]) == 12 and len(r["bins"]) == 270
    m = next(
        x for x in r["cells"] if x["scope"] == "overall" and x["trial_seed"] is None and x["k"] == 4
    )
    assert m["unique_questions"] == 2 and m["question_seed_trials"] == 4
    assert m["sampled_at_1_accuracy"] == 0.25
    assert m["candidate_accuracy_at_k"] == 0.5 and m["coverage_at_k"] == 1
    assert m["majority_accuracy_at_k"] == 0.75 and m["mean_agreement"] == 0.625
    assert m["raw_agreement_brier"] == pytest.approx(0.28125)
    assert m["raw_agreement_ece"] == pytest.approx(0.375)
    assert m["valid_answer_rate"] == 15 / 16 and m["correct_candidates"] == 8
    assert m["calibrated_brier"] is None and m["correctness_classes"] == 2
    hard = next(
        x
        for x in r["cells"]
        if x["difficulty"] == "hard" and x["trial_seed"] is None and x["k"] == 4
    )
    assert hard["majority_accuracy_at_k"] == 0.5
    single = next(
        x for x in r["cells"] if x["scope"] == "overall" and x["trial_seed"] == 42 and x["k"] == 4
    )
    assert single["majority_accuracy_at_k"] == 1


def test_all_invalid_abstention_does_not_become_successful_calibration():
    g = test_policy_replay.observation([None] * 4)
    r = evaluate_groups([g], {"question": "4"}, [1, 4])
    m = r["cells"][0]
    assert m["coverage_at_k"] == m["majority_accuracy_at_k"] == 0
    assert m["raw_agreement_ece"] == m["raw_agreement_brier"] == 0
    assert m["abstention_rate"] == 1 and m["valid_answer_rate"] == 0
    assert m["calibration_status"] == "uncalibrated_descriptive_single_outcome"
    assert m["calibrated_ece"] is None


def test_duplicate_incomplete_or_changed_question_grids_refused():
    groups = fixture_groups()
    for bad in (groups + groups[:1], groups[:-1]):
        with pytest.raises(ValueError, match="complete distinct"):
            evaluate_groups(bad, {"a": "4", "b": "4"}, [1, 4])
    changed = list(groups)
    changed[1] = replace(changed[1], question="Changed prompt")
    with pytest.raises(ValueError, match="text/difficulty"):
        evaluate_groups(changed, {"a": "4", "b": "4"}, [1])
    with pytest.raises(ValueError, match="exactly cover"):
        evaluate_groups(groups, {"a": "4"}, [1])
    with pytest.raises(ValueError, match="Invalid K"):
        evaluate_groups(groups, {"a": "4", "b": "4"}, [8])


def test_checkpoint_metrics_stay_separate():
    groups = fixture_groups()
    extra = tuple(replace(g, checkpoint_id="other") for g in groups)
    r = evaluate_groups(groups + extra, {"a": "4", "b": "4"}, [4])
    overall = [x for x in r["cells"] if x["scope"] == "overall" and x["trial_seed"] is None]
    assert len(overall) == 2 and {m["checkpoint_id"] for m in overall} == {"cp", "other"}
    assert all(m["unique_questions"] == 2 and m["question_seed_trials"] == 4 for m in overall)

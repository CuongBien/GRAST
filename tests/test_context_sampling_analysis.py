"""Do not conflate question-level missing coverage with trial-level vote failures."""

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "sampling_analysis",
    Path(__file__).resolve().parents[1] / "scripts/analyze_context_sample_bank_pilot.py",
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def trial(n, winner_correct, primary_correct, k1=False, votes=14):
    return dict(
        primary_correct_candidates=n,
        numeric_plurality_correct=winner_correct,
        primary_plurality_correct=primary_correct,
        k1_primary_correct=k1,
        winner_votes=votes,
    )


def test_gap_counts_use_question_or_trial_denominators_explicitly():
    rows = [
        [trial(0, False, False), trial(0, False, False)],
        [trial(1, False, False, k1=True), trial(16, True, True, votes=16)],
        [trial(3, True, False), trial(16, True, True, votes=16)],
    ]
    assert analysis.classify(rows) == {
        "questions": 3,
        "no_primary_correct_in_either_trial": 1,
        "correct_candidate_but_numeric_vote_wrong_trials": 1,
        "k1_primary_correct_k16_primary_wrong_trials": 1,
        "numeric_vote_correct_but_representative_format_invalid_trials": 1,
        "wrong_numeric_vote_at_least_80pct_agreement_trials": 3,
    }

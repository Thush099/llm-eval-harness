"""Tests for bootstrap confidence intervals on leaderboard composite scores."""

from src.models import LeaderboardEntry, MetricStats, bootstrap_ci


def test_bootstrap_ci_is_deterministic_for_a_seed():
    values = [0.2, 0.5, 0.9, 0.7, 0.4]
    assert bootstrap_ci(values, seed=7) == bootstrap_ci(values, seed=7)


def test_bootstrap_ci_brackets_the_mean_and_is_ordered():
    values = [0.2, 0.5, 0.9, 0.7, 0.4]
    low, high = bootstrap_ci(values)
    mean = sum(values) / len(values)
    assert low <= mean <= high
    assert low <= high


def test_bootstrap_ci_degenerate_inputs():
    assert bootstrap_ci([]) == (0.0, 0.0)
    assert bootstrap_ci([0.5]) == (0.5, 0.5)


def test_leaderboard_entry_serializes_composite_ci():
    entry = LeaderboardEntry(
        rank=1,
        model="m",
        sample_count=2,
        composite_score=0.5,
        pass_rate=1.0,
        faithfulness=MetricStats(0.5, 0.4, 0.6),
        g_eval=MetricStats(0.5, 0.4, 0.6),
        criterion_means={},
        composite_ci_low=0.4,
        composite_ci_high=0.6,
    )
    assert entry.to_dict()["composite_ci"] == [0.4, 0.6]

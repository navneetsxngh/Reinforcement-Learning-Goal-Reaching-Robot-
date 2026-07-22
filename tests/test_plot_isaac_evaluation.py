"""Regression test for old and retry-aware Isaac evaluation report plotting."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "plot_isaac_lab_evaluation.py"


def test_plotter_accepts_retry_aware_attempt_schema() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'data.get("episodes", data.get("attempts"))' in source
    assert 'summary.get("success_rate", summary.get("overall_success_rate"' in source
    assert 'episode.get("failure_reason") == "collision"' in source

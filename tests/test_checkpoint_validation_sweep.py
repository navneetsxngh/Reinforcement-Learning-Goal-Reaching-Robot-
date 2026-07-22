"""Static contract for remote held-out checkpoint sweep."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_sweep_uses_same_held_out_cohort_and_selects_best() -> None:
    source = (ROOT / "scripts" / "run_checkpoint_validation_sweep.ps1").read_text(
        encoding="utf-8"
    )
    assert "--seed_base $SeedBase" in source
    assert "--nominal_episodes $NominalEpisodes" in source
    assert "--max_retries_per_test 0" in source
    assert "--min_nominal_success_rate 0.0" in source
    assert "select_best_isaac_checkpoint.py" in source
    assert "model_final.pt" in source
    assert "^model_\\d+\\.pt$" in source

"""Static contract for required Isaac training episode metrics."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_environment_tracks_required_episode_metrics() -> None:
    source = (ROOT / "src" / "isaac_lab" / "direct_goal_env.py").read_text(
        encoding="utf-8"
    )
    for token in (
        "_episode_initial_distances",
        "_episode_path_lengths",
        "completed_episode_steps",
        "completed_path_length",
        '"Episode_Termination/failure"',
        '"Episode_Metric/time_to_goal_s"',
        '"Episode_Metric/final_distance_m"',
        '"Episode_Metric/path_efficiency"',
    ):
        assert token in source


def test_training_writes_auditable_metric_evidence() -> None:
    source = (ROOT / "scripts" / "train_isaac_lab_goal.py").read_text(encoding="utf-8")
    assert "read_tensorboard_scalars(log_dir)" in source
    assert "build_training_evidence_report(" in source
    assert 'log_dir / "training_evidence.json"' in source
    assert 'ROOT / "reports" / "latest_training_evidence.json"' in source

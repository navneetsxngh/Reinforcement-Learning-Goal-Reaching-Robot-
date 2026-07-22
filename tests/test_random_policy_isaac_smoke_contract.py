"""Static contract for seeded random-policy Isaac smoke test."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_smoke_supports_seeded_random_actions_and_finite_checks() -> None:
    source = (ROOT / "scripts" / "isaac_lab_smoke.py").read_text(encoding="utf-8")
    assert 'choices=("forward", "random")' in source
    assert "generator.manual_seed(args.seed)" in source
    assert "torch.rand(" in source
    assert '"all_values_finite": all_finite' in source
    assert "Random-policy smoke detected non-finite simulation values" in source


def test_acceptance_suite_runs_random_policy_smoke() -> None:
    source = (ROOT / "scripts" / "run_amr4wd_acceptance.cmd").read_text(encoding="utf-8")
    assert "isaac_lab_smoke.py" in source
    assert "--action_mode random" in source
    assert "--num_envs 16" in source
    assert "random_policy_smoke.json" in source

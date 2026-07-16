"""Render recorded held-out Isaac Lab trajectories into a shareable PNG."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "isaac_lab_20_unseen_episodes.json"
OUTPUT = ROOT / "reports" / "isaac_lab_20_unseen_episodes.png"


def main() -> None:
    """Plot start, goal, trajectory, and held-out episode outcome."""
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    episodes = data["episodes"]
    fig, axes = plt.subplots(4, 5, figsize=(15, 12), sharex=True, sharey=True)
    for axis, episode in zip(axes.flat, episodes, strict=True):
        trajectory = episode["trajectory_m"]
        xs = [point[0] for point in trajectory]
        ys = [point[1] for point in trajectory]
        color = "#1b9e77" if episode["success"] else "#d95f02"
        axis.plot(xs, ys, color=color, linewidth=1.4)
        axis.scatter(*episode["start_m"], color="#377eb8", marker="o", s=25, label="start")
        axis.scatter(*episode["goal_m"], color="#e41a1c", marker="*", s=70, label="goal")
        axis.set_title(
            f"#{episode['episode']} | {'success' if episode['success'] else 'failure'} | {episode['steps']} steps",
            fontsize=8,
        )
        axis.set_xlim(-2.5, 2.5)
        axis.set_ylim(-2.5, 2.5)
        axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    summary = data["summary"]
    fig.suptitle(
        f"Isaac Lab held-out evaluation: {summary['episode_count']} episodes, "
        f"{summary['success_rate']:.0%} success, seed base {data['held_out_seed_base']}",
        fontsize=14,
    )
    fig.supxlabel("world x (m)")
    fig.supylabel("world y (m)")
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=180, bbox_inches="tight")
    print(OUTPUT)


if __name__ == "__main__":
    main()

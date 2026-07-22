"""Plot AMR4WD reference paths, executed trajectories, goals, and collisions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default="reports/amr4wd_20_unseen_episodes.json")
    parser.add_argument("--output", default="reports/amr4wd_20_unseen_episodes.png")
    args = parser.parse_args()
    data = json.loads((ROOT / args.report).read_text(encoding="utf-8"))
    episodes = data.get("episodes", data.get("attempts"))
    if not episodes:
        raise ValueError("evaluation report contains no episodes or attempts")
    columns = min(5, len(episodes))
    rows = math.ceil(len(episodes) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.5 * columns, 3.3 * rows), squeeze=False)
    for axis, episode in zip(axes.flat, episodes):
        for obstacle in episode["obstacles"]:
            cx, cy = obstacle["center_m"]
            sx, sy = obstacle["size_m"]
            axis.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="#555b66", alpha=0.70))
        reference = episode.get("planned_trajectory_m") or episode["reference_path_m"]
        axis.plot(
            [point[0] for point in reference],
            [point[1] for point in reference],
            linestyle="--",
            color="#8c8c8c",
            linewidth=1.0,
            label="A* reference plan" if episode.get("planned_trajectory_m") else "straight-line reference",
        )
        success = bool(episode.get("success", episode.get("passed", False)))
        collision = bool(
            episode.get("collision", episode.get("failure_reason") == "collision")
        )
        trajectory = episode["executed_trajectory_m"]
        axis.plot(
            [point[0] for point in trajectory],
            [point[1] for point in trajectory],
            color="#1b9e77" if success else "#d95f02",
            linewidth=1.8,
            label="executed trajectory",
        )
        axis.scatter(*episode["start_m"], color="#377eb8", s=26, label="start")
        axis.scatter(*episode["goal_m"], color="#2ca02c", marker="*", s=85, label="goal")
        if episode["collision_point_m"] is not None:
            axis.scatter(*episode["collision_point_m"], color="#e41a1c", marker="x", s=55, label="collision")
        outcome = "success" if success else "collision" if collision else str(
            episode.get("failure_reason", "failure")
        )
        label = episode.get("episode", episode.get("scenario", "case"))
        attempt = episode.get("attempt")
        if attempt is not None:
            label = f"{label} / attempt {attempt}"
        axis.set_title(f"{label} {outcome} | {episode['path_length_m']:.1f} m", fontsize=8)
        axis.set_xlim(-4.2, 4.2)
        axis.set_ylim(-4.2, 4.2)
        axis.set_aspect("equal")
        axis.grid(alpha=0.20)
    for axis in axes.flat[len(episodes):]:
        axis.set_visible(False)
    axes[0, 0].legend(fontsize=6, loc="upper right")
    summary = data["summary"]
    success_rate = float(summary.get("success_rate", summary.get("overall_success_rate", 0.0)))
    collision_rate = float(
        summary.get(
            "collision_rate",
            sum(
                bool(item.get("collision", item.get("failure_reason") == "collision"))
                for item in episodes
            )
            / len(episodes),
        )
    )
    fig.suptitle(
        f"AMR4WD acceptance: {success_rate:.0%} success, {collision_rate:.0%} collision",
        fontsize=14,
    )
    fig.supxlabel("local x (m)")
    fig.supylabel("local y (m)")
    fig.tight_layout()
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()

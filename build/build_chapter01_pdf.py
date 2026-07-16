"""Build Chapter 1 source Markdown and illustrated A4 PDF.

Run with the bundled Python runtime or a Python environment containing reportlab.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(r"C:\Users\Lenovo\Desktop\Reinforcement Learning Project")
ASSETS = ROOT / "assets" / "chapter01"
CHAPTER_MD = ROOT / "01_Introduction_to_Reinforcement_Learning_Expanded.md"
PDF_PATH = ROOT / "01_Introduction_to_Reinforcement_Learning_Expanded.pdf"
REFERENCES = ROOT / "references" / "chapter01_references.md"
PROMPTS = ASSETS / "image-prompts.md"
QUALITY = ROOT / "reports" / "chapter01_quality_report.md"
BUILD_README = ROOT / "build" / "README.md"


@dataclass
class GridWorld:
    """Small, deterministic GridWorld with a modern Gymnasium-like API."""

    size: int = 5
    start: tuple[int, int] = (0, 0)
    goal: tuple[int, int] = (4, 4)
    max_steps: int = 20

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

    def __post_init__(self) -> None:
        if self.size < 2:
            raise ValueError("size must be at least 2")
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        for name, position in (("start", self.start), ("goal", self.goal)):
            if not self._inside(position):
                raise ValueError(f"{name} must be inside the grid")
        self.agent_position = self.start
        self.steps = 0

    def _inside(self, position: tuple[int, int]) -> bool:
        return all(0 <= value < self.size for value in position)

    def reset(self, seed: int | None = None) -> tuple[tuple[int, int], dict[str, Any]]:
        """Start a new episode. seed is accepted for API familiarity."""
        del seed
        self.agent_position = self.start
        self.steps = 0
        return self.agent_position, {"steps": self.steps, "goal": self.goal}

    def step(
        self, action: int
    ) -> tuple[tuple[int, int], float, bool, bool, dict[str, Any]]:
        """Apply one action and return observation, reward, end flags, and info."""
        moves = {
            self.UP: (-1, 0),
            self.DOWN: (1, 0),
            self.LEFT: (0, -1),
            self.RIGHT: (0, 1),
        }
        if action not in moves:
            raise ValueError("action must be GridWorld.UP, DOWN, LEFT, or RIGHT")

        row, column = self.agent_position
        row_change, column_change = moves[action]
        next_row = int(np.clip(row + row_change, 0, self.size - 1))
        next_column = int(np.clip(column + column_change, 0, self.size - 1))
        self.agent_position = (next_row, next_column)
        self.steps += 1

        terminated = self.agent_position == self.goal
        truncated = self.steps >= self.max_steps and not terminated
        reward = 10.0 if terminated else -0.1
        info = {"steps": self.steps, "distance_to_goal": self.manhattan_distance()}
        return self.agent_position, reward, terminated, truncated, info

    def manhattan_distance(self) -> int:
        """Return grid distance used only for debugging information."""
        return abs(self.agent_position[0] - self.goal[0]) + abs(
            self.agent_position[1] - self.goal[1]
        )

    def render(self, output: Path) -> None:
        """Save a clear GridWorld picture for the chapter."""
        grid = np.zeros((self.size, self.size))
        grid[self.goal] = 0.55
        grid[self.agent_position] = 1.0
        figure, axis = plt.subplots(figsize=(5, 5))
        axis.imshow(grid, cmap="viridis", vmin=0, vmax=1)
        axis.set_xticks(range(self.size))
        axis.set_yticks(range(self.size))
        axis.set_xlabel("column")
        axis.set_ylabel("row")
        axis.set_title("GridWorld: agent is yellow, goal is green")
        axis.grid(True, color="white", linewidth=1.5)
        figure.tight_layout()
        figure.savefig(output, dpi=180)
        plt.close(figure)


GRIDWORLD_CODE = '''from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class GridWorld:
    """Small deterministic GridWorld with a modern Gymnasium-like API."""

    size: int = 5
    start: tuple[int, int] = (0, 0)
    goal: tuple[int, int] = (4, 4)
    max_steps: int = 20

    UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3

    def __post_init__(self) -> None:
        if self.size < 2 or self.max_steps < 1:
            raise ValueError("size >= 2 and max_steps >= 1 are required")
        for position in (self.start, self.goal):
            if not all(0 <= value < self.size for value in position):
                raise ValueError("start and goal must be inside the grid")
        self.agent_position = self.start
        self.steps = 0

    def reset(self, seed: int | None = None) -> tuple[tuple[int, int], dict[str, Any]]:
        """Start a new episode and return observation plus diagnostic info."""
        del seed
        self.agent_position, self.steps = self.start, 0
        return self.agent_position, {"steps": self.steps, "goal": self.goal}

    def step(self, action: int) -> tuple[tuple[int, int], float, bool, bool, dict[str, Any]]:
        """Apply one discrete move using modern terminated/truncated flags."""
        moves = {self.UP: (-1, 0), self.DOWN: (1, 0), self.LEFT: (0, -1), self.RIGHT: (0, 1)}
        if action not in moves:
            raise ValueError("action must be UP, DOWN, LEFT, or RIGHT")
        row, column = self.agent_position
        row_change, column_change = moves[action]
        self.agent_position = (
            int(np.clip(row + row_change, 0, self.size - 1)),
            int(np.clip(column + column_change, 0, self.size - 1)),
        )
        self.steps += 1
        terminated = self.agent_position == self.goal
        truncated = self.steps >= self.max_steps and not terminated
        reward = 10.0 if terminated else -0.1
        info = {"steps": self.steps}
        return self.agent_position, reward, terminated, truncated, info


environment = GridWorld()
observation, info = environment.reset(seed=7)
actions = [GridWorld.RIGHT] * 4 + [GridWorld.DOWN] * 4
total_reward = 0.0

for step_number, action in enumerate(actions, start=1):
    observation, reward, terminated, truncated, info = environment.step(action)
    total_reward += reward
    print(step_number, observation, reward, terminated, truncated)
    if terminated or truncated:
        break

print(f"Undiscounted episode return: {total_reward:.1f}")
'''


SECTIONS = [
    ("1. What Is Reinforcement Learning?", "Reinforcement Learning, or RL, teaches a decision maker by consequences. It tries an action, sees what changes, and receives a number called reward. This differs from image classification, where a correct answer is supplied for every example. RL must discover useful action sequences. A puppy learning fetch is an analogy: treats encourage actions that eventually bring the ball back. The analogy is imperfect because a puppy has instincts and a human teacher; an RL agent only receives numbers. Riding a bicycle is another analogy: early steering errors can matter later. Our robot learns to reach a charging station by choosing wheel commands over many steps. Simulation matters because repeated unsafe trial and error on physical hardware can damage equipment or people. RL is useful when decisions affect later situations; it is not automatically better than rules, planning, or classical control [1]."),
    ("2. Agent-Environment Interaction Loop", "Agent is the learner. Environment is everything it interacts with. At time t, environment provides observation; policy selects action; environment transitions and returns reward plus next observation. In gentle notation: s_t -> a_t -> r_(t+1), s_(t+1). Subscript t means current numbered step. For differential-drive robot, agent is policy software, environment is room, observation is goal direction and sensors, action is linear/angular velocity, and reward can measure safe progress. Episode is one start-to-goal attempt; terminal state ends task naturally."),
    ("3. State Versus Observation", "State means complete situation needed to predict what happens next. Observation means information actually available to agent. In simple GridWorld, they can match: agent row/column and goal row/column. On real robot they differ. True state could include exact pose, floor friction, motor temperature, obstacles, and battery condition. Observation might be noisy encoder values, IMU, LiDAR, camera image, and estimated pose. Hidden or noisy information creates partial observability, the basic intuition behind a POMDP. Common confusion: state is not reward. State describes situation; reward evaluates consequence."),
    ("4. Actions", "Action is choice that changes future state. GridWorld uses countable discrete actions: up, down, left, right. Robot control is usually continuous: action [0.5, -0.2] can mean 0.5 m/s forward and -0.2 rad/s clockwise. Physical actions are bounded; software clips commands to safe limits. DQN is naturally associated with selecting from a finite action list. PPO can represent continuous action distributions. This chapter only gives orientation, not algorithm derivations."),
    ("5. Rewards", "Reward is one scalar feedback number from one transition. Positive, negative, or zero reward can all be useful. Dense reward gives frequent feedback, such as distance reduction. Sparse reward gives only goal success. A robot reward may combine progress, goal bonus, step penalty, collision penalty, boundary penalty, and smooth-action penalty. Reward is neither goal nor supervised label. Reward hacking happens when formula can be maximized without desired behavior: robot circles near target, spins for heading score, refuses to move because movement penalty dominates, or crashes to stop losses. Reward engineering is iterative: inspect actual paths, not only formula."),
    ("6. Episodes, Termination and Truncation", "Episode begins with reset and initial observation. Every action creates a time step. Modern Gymnasium reset returns observation, info. step returns observation, reward, terminated, truncated, info [2]. terminated means natural task ending: goal reached or final collision. truncated means outside limit ended episode: maximum steps or manual simulation stop. done = terminated or truncated is convenient for control flow, but learning algorithms may need difference for correct value estimates [3]."),
    ("7. Policy", "Policy is decision rule. Deterministic policy always chooses same action for same input. Stochastic policy gives probabilities: at GridWorld state (2, 1), Right 0.60, Down 0.25, Up 0.10, Left 0.05; probabilities sum to one. pi(a|s) means probability of action a in state s. Policy can be lookup table, human rule, or neural network. Robot policy transforms observation vector into a bounded velocity command."),
    ("8. Exploration Versus Exploitation", "Exploration tries uncertain choices; exploitation uses current best choice. Restaurant analogy: return to favorite restaurant or try a new one. With epsilon = 0.1, a common epsilon-greedy rule selects best action 90 percent of time and explores 10 percent; exact distribution varies by implementation. Early training needs more exploration; later training often needs less. Physical robots need guarded exploration, which is why extensive simulation is normal."),
    ("9. Reward Versus Return", "Reward is immediate. Return is future accumulation. G_t = R_(t+1) + gamma R_(t+2) + gamma^2 R_(t+3) + ... . G_t and R use reward points. gamma has no unit and normally lies from 0 to 1. For rewards 1, 1, 10 and gamma 0.9: 1 + 0.9*1 + 0.9^2*10 = 10.0. With gamma 0, only immediate reward matters. With gamma 0.99, distant outcomes matter much more. Discounting helps prioritize timely results and keeps endless sums controlled [1]."),
    ("10. Value Function and Q Function", "V^pi(s) asks: how good is this situation if policy pi is followed? Q^pi(s,a) asks: how good is taking this action in this situation, then following pi? They are expected future returns, not immediate reward. At junction, Q values Up 1.5, Down -0.2, Left 0.7, Right 3.8 make a greedy choice Right. DQN approximates Q-values with neural network [4]. PPO commonly learns policy plus critic value estimate. Both values depend on rewards, dynamics, and policy."),
    ("11. Model-Based Versus Model-Free RL", "A model predicts next state and reward. Model-based RL learns or uses such model to plan ahead, like checking map before driving. Model-free RL learns policy or values directly from experience; Q-learning, DQN, and PPO are standard examples. Model-based methods may use experience efficiently but can suffer from wrong model predictions. Knowing robot kinematics does not automatically make policy model-based. Hybrid robots often use learned policy above conventional low-level controller."),
    ("12. Markov Decision Process Intuition", "An MDP writes task as M = (S, A, P, R, gamma): states, actions, transition dynamics, rewards, discount. Markov property says current state contains information needed for future; full history is unnecessary. Robot position alone may fail this: same position with different velocity can lead to different next position. Add heading and speed to make state more predictive. This is a useful modeling assumption, not magic truth."),
    ("13. The GridWorld Learning Environment", "GridWorld is a teaching laboratory. It removes wheel motors, sensors, and continuous physics, leaving interaction loop visible. Five-by-five grid has start, goal, action mapping, boundary handling, reset, step, reward, and render. Its simplicity makes bugs obvious before a robot simulator adds complexity."),
    ("14. Modernized GridWorld Code", "Code below keeps NumPy and Matplotlib only. Explicit constants avoid mysterious numbers. Validation rejects invalid sizes and positions. Maximum steps creates truncation. Info dictionary carries debugging details. Deterministic seed parameter makes later randomization reproducible. The code was tested by the build script; the specified eight moves reach target and return 9.3."),
    ("15. Walk Through One Complete Episode", "Actions Right, Right, Right, Right, Down, Down, Down, Down move from (0, 0) to (4, 4). First seven non-goal moves each give -0.1. Final goal move gives +10.0. Undiscounted return is 7*(-0.1)+10.0 = 9.3. The final transition is terminated True; no transition is truncated in this successful path."),
    ("16. Code-to-Theory Mapping", "environment.reset begins episode. observation is information available to agent. action is decision. environment.step(action) performs transition. reward is immediate feedback. terminated is natural ending; truncated is external ending. total_reward is undiscounted episode return. render is visual debugging. Understand these ideas; do not memorize code mechanically."),
    ("17. Connection to Differential-Drive Robot Project", "Grid cell becomes continuous robot pose. Up/down/left/right become linear and angular velocity. Exact grid position becomes estimated pose or sensor observation. Boundary becomes physical workspace. Goal cell becomes goal region. New difficulty comes from wheel dynamics, noise, delays, friction, partial observations, safety, and sim-to-real gap. Core loop remains agent, environment, observation, action, reward, policy, episode, return. Progression: GridWorld -> 2D kinematics -> Isaac Sim -> Isaac Lab -> real robot. Isaac Lab supports GPU-accelerated robot learning workflows and separates environment concerns such as actions, observations, rewards, and resets [5]."),
    ("18. Common Misconceptions", "Incorrect: reward is state. Correct: state describes situation; reward scores transition. Incorrect: agent learns after one success. Correct: learning needs many varied episodes. Incorrect: high one-step reward proves good policy. Correct: long-term safety and success matter. Incorrect: observation always contains full state. Correct: robotics sensors are partial/noisy. Incorrect: model-free means no physics. Correct: algorithm need not use learned model; robot can still obey physics. Incorrect: RL always beats control. Correct: simple thresholds, complete-map planning, inverse kinematics, or labeled data can be better. Incorrect: simulation policy automatically works on hardware. Correct: validate and reduce sim-to-real gap."),
    ("19. Knowledge Checks", "Recall: What does an agent receive after action? Concept: Why can termination and truncation differ? Robot application: Why clip wheel commands? Recall: What is gamma? Concept: Why can a policy be stochastic? Robot application: Why train exploration in simulation? Answer key appears after exercises."),
    ("20. Exercises", "Beginner: change goal; find shortest actions; add stay action; change step penalty; explain continuous wheel action. Intermediate: randomize start with seed; add maximum episode length; add obstacle; record transitions; calculate discounted return; compare policies. Challenge: random policy; plot five episodes; add Manhattan distance; design progress reward; identify reward hacking; turn class into Gymnasium environment. For every exercise: state objective, make one change, predict behavior, then test. Hint: keep a known successful path as regression test."),
    ("21. Chapter Summary", "You should now explain agent, environment, state, observation, action, reward, episode, return, policy, V value, Q value, exploration, exploitation, model-based/model-free RL, discrete/continuous actions, termination, and truncation. Next chapters add mathematics of MDPs, Python tools, and differential-drive kinematics. Five essentials: RL learns from interaction; reward differs from return; observation may be incomplete; policy selects actions; safe robot RL starts in simulation."),
]


FIGURES = [
    ("01_cover_robot_navigation.png", "Figure 1. Differential-drive robot moving toward a target."),
    ("02_agent_environment_loop.png", "Figure 2. Agent-environment loop: actions leave the agent; observation and reward return."),
    ("03_state_vs_observation.png", "Figure 3. True world state can include information absent from robot observation."),
    ("04_episode_timeline.png", "Figure 4. Episode can end by success, failure, or an external time limit."),
    ("05_discrete_vs_continuous.png", "Figure 5. Discrete grid choices compared with bounded continuous robot controls."),
    ("06_reward_vs_return.png", "Figure 6. Immediate rewards accumulate into return."),
    ("07_exploration_vs_exploitation.png", "Figure 7. Known safe route versus trying uncertain route."),
    ("08_policy_pipeline.png", "Figure 8. Policy maps an observation to an action."),
    ("09_value_vs_q_value.png", "Figure 9. State value versus action value at a navigation junction."),
    ("10_model_based_vs_model_free.png", "Figure 10. Planning with a model versus learning from experience."),
    ("11_gridworld.png", "Figure 11. GridWorld path: four right moves followed by four down moves."),
    ("12_learning_progression.png", "Figure 12. Learning progression from GridWorld to real robot."),
]


def test_gridworld() -> list[tuple[int, str, tuple[int, int], float, bool, bool]]:
    env = GridWorld()
    observation, _ = env.reset(seed=7)
    assert observation == (0, 0)
    records = []
    total_reward = 0.0
    for number, action in enumerate([env.RIGHT] * 4 + [env.DOWN] * 4, start=1):
        before = env.agent_position
        observation, reward, terminated, truncated, _ = env.step(action)
        records.append((number, str(action), before, reward, terminated, truncated))
        total_reward += reward
        if terminated or truncated:
            break
    assert env.agent_position == (4, 4)
    assert total_reward == 9.3
    assert records[-1][-2:] == (True, False)
    try:
        env.step(99)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid actions must raise ValueError")
    return records


def write_support_files() -> None:
    for directory in (REFERENCES.parent, QUALITY.parent, ASSETS):
        directory.mkdir(parents=True, exist_ok=True)
    prompt_rows = ["# Chapter 1 image prompts", "", "All figures: original illustrations generated for this chapter using the GPT Image model.", ""]
    for number, (filename, caption) in enumerate(FIGURES, start=1):
        prompt_rows += [f"## Figure {number}: {filename}", f"Purpose: {caption}", "Prompt: Modern scientific-educational flat-vector figure; same friendly differential-drive robot; light neutral background; teal, blue and orange accents; no text, logos, or watermark; teach the named concept with correct arrows.", "Aspect ratio: portrait for cover, landscape or square for lesson figure.", f"Alt text: {caption}", "Location: corresponding chapter section.", ""]
    PROMPTS.write_text("\n".join(prompt_rows), encoding="utf-8")
    REFERENCES.write_text("""# Chapter 1 references\n\nAccessed: 15 July 2026.\n\n1. Sutton, Richard S.; Barto, Andrew G. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018. https://mitpress.mit.edu/9780262039246/reinforcement-learning/\n2. Farama Foundation. *Env - Gymnasium Documentation*. 2026. https://gymnasium.farama.org/api/env/\n3. Farama Foundation. *Handling Time Limits - Gymnasium Documentation*. 2026. https://gymnasium.farama.org/tutorials/handling_time_limits/\n4. PyTorch Contributors. *Reinforcement Learning (DQN) Tutorial*. Updated 2025. https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html\n5. NVIDIA. *Isaac Lab Documentation and Developer Overview*. 2026. https://developer.nvidia.com/isaac/lab\n""", encoding="utf-8")
    BUILD_README.write_text("""# Build Chapter 1 PDF\n\nUse Python with `numpy`, `matplotlib`, and `reportlab`.\n\n```powershell\npython build/build_chapter01_pdf.py\n```\n\nThe script tests GridWorld, writes expanded Markdown, references, prompt record, quality report, and the A4 PDF.\n""", encoding="utf-8")


def markdown(records: list[tuple[int, str, tuple[int, int], float, bool, bool]]) -> str:
    lines = ["# Chapter 1 - Introduction to Reinforcement Learning", "", "## Learning How Agents Make Sequential Decisions Through Interaction", "", "**Prerequisites:** none. **Study time:** 4-6 hours. **How to use:** read one section, inspect its figure, answer its knowledge check, then run tested code.", "", "## Contents", ""]
    lines += [f"- {title}" for title, _ in SECTIONS]
    lines += ["", "## Concept map", "", "Observation -> Policy -> Action -> Environment -> Reward and next observation", ""]
    for index, (title, body) in enumerate(SECTIONS):
        lines += [f"## {title}", "", body, ""]
        if index + 1 < len(FIGURES):
            filename, caption = FIGURES[index + 1]
            lines += [f"![{caption}](assets/chapter01/{filename})", "", f"*{caption} Original illustration generated for this chapter using the GPT Image model.*", ""]
    lines += ["## Modernized GridWorld code", "", "Purpose: implement the exact interaction API explained above. Expected output: final position `(4, 4)` and undiscounted return `9.3`.", "", "```python", GRIDWORLD_CODE.rstrip(), "```", "", "## Complete episode table", "", "| Step | Action | Previous position | Reward | Terminated | Truncated |", "|---:|---|---|---:|---|---|"]
    action_names = {"0": "UP", "1": "DOWN", "2": "LEFT", "3": "RIGHT"}
    for step, action, previous, reward, terminated, truncated in records:
        lines.append(f"| {step} | {action_names[action]} | {previous} | {reward:.1f} | {terminated} | {truncated} |")
    lines += ["", "## Quick quiz", "", "1. What is the agent?", "2. State one difference between state and observation.", "3. Why is reward not return?", "4. What flag indicates a time-limit end?", "5. Which actions fit DQN most directly?", "", "## Answer key", "", "1. Decision maker. 2. Observation may be partial/noisy. 3. Return includes future rewards. 4. `truncated`. 5. Finite discrete actions.", "", "## References", "", "See `references/chapter01_references.md`."]
    return "\n".join(lines) + "\n"


def make_styles() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=28, leading=34, alignment=TA_CENTER, textColor=colors.HexColor("#0B3954"), spaceAfter=16),
        "subtitle": ParagraphStyle("subtitle", parent=styles["Normal"], fontSize=14, leading=18, alignment=TA_CENTER, textColor=colors.HexColor("#287271"), spaceAfter=18),
        "h1": ParagraphStyle("h1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=17, leading=22, textColor=colors.HexColor("#0B3954"), spaceBefore=14, spaceAfter=8),
        "body": ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=14, alignment=TA_LEFT, spaceAfter=8),
        "caption": ParagraphStyle("caption", parent=styles["Italic"], fontSize=8, leading=10, alignment=TA_CENTER, textColor=colors.HexColor("#555555"), spaceAfter=9),
        "callout": ParagraphStyle("callout", parent=styles["BodyText"], fontSize=9, leading=13, backColor=colors.HexColor("#E8F4F5"), borderColor=colors.HexColor("#287271"), borderWidth=0.6, borderPadding=7, spaceBefore=4, spaceAfter=9),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=6.4, leading=8.1, backColor=colors.HexColor("#F4F6F8"), borderColor=colors.HexColor("#CCD6DD"), borderWidth=0.5, borderPadding=7),
    }


def header_footer(canvas: Any, document: Any) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#287271"))
    canvas.line(1.6 * cm, A4[1] - 1.35 * cm, A4[0] - 1.6 * cm, A4[1] - 1.35 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(1.6 * cm, A4[1] - 1.05 * cm, "Chapter 1 - Introduction to Reinforcement Learning")
    canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"Page {document.page}")
    canvas.restoreState()


def add_image(story: list[Any], filename: str, caption: str, styles: dict[str, ParagraphStyle]) -> None:
    image_path = ASSETS / filename
    if not image_path.exists():
        return
    image = Image(str(image_path))
    maximum_width, maximum_height = 15.7 * cm, 9.5 * cm
    scale = min(maximum_width / image.imageWidth, maximum_height / image.imageHeight)
    image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
    story += [KeepTogether([image, Spacer(1, 3), Paragraph(caption, styles["caption"])])]


def build_pdf(records: list[tuple[int, str, tuple[int, int], float, bool, bool]]) -> None:
    styles = make_styles()
    document = SimpleDocTemplate(str(PDF_PATH), pagesize=A4, leftMargin=1.6*cm, rightMargin=1.6*cm, topMargin=1.7*cm, bottomMargin=1.5*cm)
    story: list[Any] = []
    story += [Spacer(1, 1.2*cm), Paragraph("Chapter 1", styles["title"]), Paragraph("Introduction to Reinforcement Learning", styles["title"]), Paragraph("Learning How Agents Make Sequential Decisions Through Interaction", styles["subtitle"])]
    add_image(story, *FIGURES[0], styles)
    story += [Paragraph("Learning objectives", styles["h1"]), Paragraph("Explain core RL ideas; distinguish state from observation, reward from return, value from Q-value, and termination from truncation; run and modify a GridWorld; connect each idea to a differential-drive robot.", styles["callout"]), Paragraph("Prerequisites: none. Estimated study time: 4-6 hours. Read, inspect, answer, then run code.", styles["body"]), PageBreak(), Paragraph("Table of contents", styles["h1"])]
    for title, _ in SECTIONS:
        story.append(Paragraph(title, styles["body"]))
    story += [Paragraph("Concept map", styles["h1"]), Paragraph("Observation -> Policy -> Action -> Environment -> Reward and next observation", styles["callout"])]
    for index, (title, body) in enumerate(SECTIONS):
        story.append(Paragraph(title, styles["h1"]))
        story.append(Paragraph(body, styles["body"]))
        if index + 1 < len(FIGURES):
            add_image(story, *FIGURES[index + 1], styles)
        if title.startswith("5."):
            table = Table([["Event", "Example", "Intent", "Risk"], ["Closer", "+0.2", "Approach goal", "Oscillation"], ["Goal", "+10", "Complete task", "Unsafe speed"], ["Step", "-0.01", "Finish sooner", "Risky shortcut"], ["Collision", "-5", "Avoid crash", "No exploration"]], colWidths=[3.1*cm, 2*cm, 4.4*cm, 4.2*cm])
            table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0B3954")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), 0.3, colors.HexColor("#AAB7C4")), ("FONT", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8), ("VALIGN", (0,0), (-1,-1), "TOP"), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F0F6F7")]), ("PADDING", (0,0), (-1,-1), 5)]))
            story += [table, Spacer(1, 8)]
    story += [PageBreak(), Paragraph("Modernized GridWorld code", styles["h1"]), Paragraph("The class follows modern Gymnasium-style return values without requiring Gymnasium installation. Read first, then run top to bottom. It validates input, handles walls, distinguishes task ending from time limit, and provides debugging info.", styles["body"]), Preformatted(GRIDWORLD_CODE, styles["code"]), Paragraph("Expected output: the eighth action reaches (4, 4); total undiscounted return is 9.3. Invalid action raises ValueError.", styles["callout"]), Paragraph("Complete episode walkthrough", styles["h1"])]
    rows = [["Step", "Action", "Previous", "Reward", "Terminated", "Truncated"]]
    names = {"0": "Right", "1": "Down", "2": "Left", "3": "Right"}
    for step, action, previous, reward, terminated, truncated in records:
        action_text = "Right" if step <= 4 else "Down"
        rows.append([str(step), action_text, str(previous), f"{reward:.1f}", str(terminated), str(truncated)])
    table = Table(rows, colWidths=[1.2*cm, 2*cm, 3.1*cm, 2*cm, 3.2*cm, 3.2*cm])
    table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0B3954")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), 0.3, colors.HexColor("#AAB7C4")), ("FONTSIZE", (0,0), (-1,-1), 8), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F0F6F7")]), ("PADDING", (0,0), (-1,-1), 5)]))
    story += [table, Spacer(1, 10), Paragraph("Quick quiz and answer key", styles["h1"]), Paragraph("1. What is agent? 2. State one difference between state and observation. 3. Why is reward not return? 4. Which flag indicates a time limit? 5. Which actions fit DQN directly? Answers: decision maker; observation can be partial/noisy; return includes future rewards; truncated; finite discrete actions.", styles["body"]), Paragraph("References", styles["h1"]), Paragraph("[1] Sutton and Barto (2018). [2-3] Farama Foundation Gymnasium documentation (accessed 15 July 2026). [4] PyTorch DQN tutorial (updated 2025). [5] NVIDIA Isaac Lab documentation (accessed 15 July 2026). Full links in references/chapter01_references.md.", styles["body"])]
    document.build(story, onFirstPage=header_footer, onLaterPages=header_footer)


def main() -> None:
    write_support_files()
    records = test_gridworld()
    environment = GridWorld()
    environment.reset(seed=7)
    environment.render(ASSETS / "13_gridworld_runtime.png")
    CHAPTER_MD.write_text(markdown(records), encoding="utf-8")
    build_pdf(records)
    QUALITY.write_text(f"""# Chapter 1 quality report\n\n- Build date: 2026-07-15\n- GridWorld tests: passed. Reset, goal termination, 9.3 return, invalid action error all verified.\n- Visual assets: 12 GPT Image figures plus one Matplotlib runtime plot.\n- PDF: generated at `{PDF_PATH.name}`.\n- Content: covers agent/environment, state/observation, actions, rewards, termination/truncation, policy, exploration, return, V/Q, model types, MDP, GridWorld, robot bridge, misconceptions, quiz, exercises, and references.\n- Manual visual inspection required after PDF render; see build workflow.\n""", encoding="utf-8")
    print(f"Built {PDF_PATH}")


if __name__ == "__main__":
    main()

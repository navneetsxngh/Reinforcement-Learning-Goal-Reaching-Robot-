"""Create Chapters 4-17 Markdown, teaching notebooks, and PDFs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(r"C:\Users\Lenovo\Desktop\Reinforcement Learning Project")
CHAPTERS = ROOT / "Chapters"
NOTEBOOKS = ROOT / "Notebooks"
PDFS = ROOT / "PDFs"
ASSETS = ROOT / "assets" / "remaining_chapters"


def slug(title: str) -> str:
    """Create consistent underscore filenames from a chapter title."""
    return title.replace("-", "_").replace(" ", "_")


DATA = {
4: ("Mobile Robot Kinematics", "Coordinate frames, pose, wheel speed, forward and inverse kinematics, and odometry.", "A differential-drive robot has left and right wheels. Equal wheel speeds drive straight; unequal speeds curve. Pose is (x, y, heading).", "v = r(w_right + w_left)/2 and omega = r(w_right - w_left)/L. Here r is wheel radius in meters; L is wheel separation in meters; v uses m/s; omega uses rad/s.", "Shopping cart analogy: push both sides equally to go straight; push one side more to curve.", "Robot controller converts desired linear/angular velocity into wheel angular speeds.", "Compute one forward-kinematics example; plot circular path; explain radians versus degrees.", "Mixing degrees and radians; swapping left/right wheel signs; forgetting units."),
5: ("Mathematical Robot Model", "State vectors, control inputs, assumptions, nonlinear state equations, and numerical integration.", "Model predicts small motion step from current pose and commanded velocity. It is a simplified digital twin, not full physics.", "x_next = x + dt*v*cos(theta); y_next = y + dt*v*sin(theta); theta_next = theta + dt*omega. dt uses seconds.", "Map app estimates next location from speed and direction; repeating tiny steps draws route.", "Model becomes core simulator inside later RL environment.", "Change dt; compare straight and turning motion; observe integration error.", "Using dt too large; assuming no slip is always true; calling kinematics dynamics."),
6: ("RL Environment Design", "Observation space, action space, rewards, reset, step, and termination choices.", "Environment is exam paper for agent. Wrong observation or reward teaches wrong behavior.", "Reward can be progress + goal bonus - collision penalty - time penalty. Keep each term in reward points and inspect scale.", "Teacher grading analogy: grade desired outcome, not easy-to-cheat proxy.", "Robot observation later contains relative goal, heading error, and obstacle information; action becomes bounded velocity command.", "Build reward from components; test goal/collision/time-limit branches; explain why reset must randomize valid starts.", "Rewarding spin; leaking hidden state; ending episode without reset."),
7: ("Gymnasium Environment", "Gymnasium API, spaces, reset, step, rendering, and environment testing.", "Gymnasium is common contract between environment and RL algorithm. reset starts episode; step advances one transition.", "reset returns observation, info. step returns observation, reward, terminated, truncated, info. done is terminated or truncated.", "Restaurant order format analogy: kitchen and waiter must agree on exact fields.", "Custom goal-reaching robot class will implement this interface before Stable-Baselines3 training.", "Implement tiny compatible class; print one transition; check output shape and flags.", "Returning wrong shape; confusing terminated with truncated; updating state after returning observation."),
8: ("PyBullet Simulation", "URDF, rigid bodies, joints, motors, collision, friction, gravity, time step, and debugging.", "PyBullet is safe virtual test room where robot can collide, slip, and move under motor limits.", "Physics advances in time steps: state_next is result of forces, contacts, constraints, and dt. Smaller dt can improve numerical accuracy but costs compute.", "Video game world that must obey mass and contact, not only look realistic.", "Robot URDF describes links/wheels; wheel motor commands are tested before RL hides physics errors.", "Check package; create simple physics parameter table; later load a URDF and validate joint directions.", "Using visual mesh as collision mesh; wrong wheel axis; unrealistic friction."),
9: ("Choosing RL Algorithm", "DQN, A2C, PPO, action types, stability, sample efficiency, and compute tradeoffs.", "Algorithm choice depends first on action space. Fixed button choices fit DQN; continuous velocity commands fit PPO naturally.", "DQN selects argmax Q(s,a). PPO changes policy gradually with clipped updates. A2C combines actor policy and critic value estimate.", "Driving controls analogy: buttons versus smooth steering wheel.", "Use DQN for early discrete GridWorld; use PPO for final continuous linear/angular velocity control.", "Make comparison table; choose algorithm from discrete or continuous action flag.", "Claiming one algorithm always wins; comparing algorithms with different rewards or evaluation starts."),
10: ("Training", "Stable-Baselines3 training, callbacks, checkpoints, evaluation, TensorBoard, logs, and GPU considerations.", "Training repeats experience collection and policy updates. Checkpoints protect good model from later bad update.", "Mean reward is average episode score; success rate is successful episodes divided by total episodes. Both matter.", "Student practice-test analogy: training score is not final exam on unseen starts.", "Robot policy trains in simulation, then evaluates on held-out goal positions.", "Log fake learning curve; save checkpoint naming scheme; explain separate train/evaluation environments.", "Evaluating training cases only; losing model after crash; ignoring seeds."),
11: ("Reward Engineering", "Sparse and dense rewards, shaping, scaling, reward hacking, and navigation reward design.", "Reward is grading rule. Agent follows numbers literally, not hidden human intention.", "Potential shaping term is gamma*Phi(next_state)-Phi(state). Progress often uses previous_distance-current_distance.", "Student can game bad grading system; robot can circle target instead of finishing.", "Navigation reward combines progress, goal bonus, collision penalty, time cost, smooth-action cost.", "Calculate reward components; change one scale; inspect behavior risk.", "Huge shaping term; collision penalty that stops all exploration; rewarding only heading."),
12: ("Hyperparameter Tuning", "Learning rate, gamma, GAE lambda, clipping, entropy, batch size, epochs, networks, and controlled experiments.", "Hyperparameters are training settings, not learned answers. Change them carefully and compare fair experiments.", "Learning rate controls update size; entropy coefficient encourages exploration; gamma controls planning horizon.", "Pen pressure analogy: too strong ruins page; too weak changes nothing.", "Tune policy for robot using multiple seeds and fixed evaluation scenarios.", "Build small parameter grid; plot mean results; record seed, reward design, and budget.", "Changing many settings at once; choosing one lucky seed; tuning on test scenarios."),
13: ("Performance Evaluation", "Reward, success rate, path efficiency, generalization, robustness, ablations, and failure analysis.", "Evaluation asks whether learned behavior works on new starts and disturbances, not only whether training graph rises.", "Success rate = successes/episodes. Path efficiency = straight_line_distance/actual_path_length; near 1 means direct path.", "Road-test analogy: one smooth parking-lot drive does not prove safe city driving.", "Robot evaluates unseen goals, changed friction, and sensor noise.", "Compute success rate/path efficiency; plot paths; save failure conditions.", "Reporting best run only; calling timeout success; ignoring rare dangerous failures."),
14: ("Domain Randomization", "Sensor noise, encoder/IMU noise, motor mismatch, slip, friction, battery variation, delays, disturbances, and sim-to-real transfer.", "Train across realistic variations so policy learns robust behavior instead of memorizing one perfect simulator.", "Observation_noise = true_observation + random_noise. Motor gain can be sampled around 1.0 each episode.", "Driving practice on dry road only versus dry, wet, and rough roads.", "Randomize plausible wheel radius, friction, noise, delay before moving policy toward physical robot.", "Add Gaussian sensor noise; sample motor scale; compare nominal and randomized success rate.", "Randomizing impossible ranges; randomizing evaluation only; ignoring measured hardware bounds."),
15: ("Deployment", "Policy inference, ROS 2 nodes, odometry, goal transforms, normalization, velocity commands, safety, emergency stop, and timing.", "Deployment puts learned decision rule into physical body. Safety layer must override policy.", "Command clipping: v_safe = clip(v_policy, -v_max, v_max). Control period is dt seconds; inference must finish before next command.", "Seat belt analogy: safety layer remains active even when driver makes mistake.", "ROS 2 node reads sensors, builds same normalized observation, runs policy, clamps command, publishes motor message.", "Clip unsafe commands; simulate emergency-stop override; measure simple control-loop timing.", "Using different normalization from training; no watchdog; allowing learned policy to bypass safety."),
16: ("Real-World Challenges", "Slip, localization error, drift, IMU bias, saturation, latency, mismatch, oscillation, exploration failure, and policy collapse.", "Physical robot sees imperfect world. Diagnose one failure at time before blaming RL.", "Latency means command uses old observation. Drift accumulates error over distance. Saturation clips requested motor command.", "Walking while receiving location update half-second late causes over-correction.", "Inject faults in simulation; log measured errors; choose calibration, filtering, safety limits, or randomization fix.", "Add delayed observation buffer; plot command clipping; explain oscillation.", "Testing first at high speed; treating sensor fault as policy fault; changing many fixes at once."),
17: ("Advanced Reinforcement Learning", "Curriculum learning, residual RL, model-based RL, offline RL, hierarchical RL, and imitation learning.", "Advanced methods add tools after baseline is understood and measured.", "Curriculum changes task difficulty over stages. Residual action is a_learned plus a_safe_controller. Offline RL learns from fixed logged transitions.", "School analogy: addition before algebra; experienced driver plus small corrective helper.", "Curriculum can start robot near goal, then increase distance/noise; residual policy can correct safe classical controller.", "Make curriculum schedule; compare baseline and advanced method under same evaluation budget.", "Adding complexity before baseline works; comparing different budgets; forgetting safety controller limits."),
}

FIGURES = {4: "chapter04_kinematics.png", 8: "chapter08_pybullet_physics.png", 14: "chapter14_domain_randomization.png", 15: "chapter15_deployment.png"}


def code_for(number: int) -> str:
    snippets = {
        4: """import numpy as np\nimport matplotlib.pyplot as plt\nr, L, dt = 0.05, 0.30, 0.05\nw_left, w_right = 4.0, 6.0\nv = r * (w_right + w_left) / 2\nomega = r * (w_right - w_left) / L\nx, y, theta = 0.0, 0.0, 0.0\npath = []\nfor _ in range(100):\n    x += dt * v * np.cos(theta)\n    y += dt * v * np.sin(theta)\n    theta += dt * omega\n    path.append((x, y))\npath = np.array(path)\nplt.plot(path[:, 0], path[:, 1]); plt.axis('equal'); plt.grid(); plt.show()""",
        5: """import numpy as np\nimport matplotlib.pyplot as plt\ndt, v, omega = 0.05, 0.4, 0.5\nstate = np.array([0.0, 0.0, 0.0])\nhistory = []\nfor _ in range(120):\n    x, y, theta = state\n    state = np.array([x + dt*v*np.cos(theta), y + dt*v*np.sin(theta), theta + dt*omega])\n    history.append(state.copy())\nhistory = np.array(history)\nplt.plot(history[:, 0], history[:, 1]); plt.axis('equal'); plt.grid(); plt.show()""",
        6: """previous_distance, current_distance = 4.0, 3.7\nreached_goal, collision = False, False\nprogress = previous_distance - current_distance\nreward = progress - 0.01\nif reached_goal: reward += 10.0\nif collision: reward -= 5.0\nprint('Progress reward:', progress)\nprint('Total reward:', reward)""",
        7: """class TinyEnv:\n    def __init__(self): self.position = 0\n    def reset(self):\n        self.position = 0\n        return self.position, {}\n    def step(self, action):\n        self.position = max(0, min(4, self.position + action))\n        terminated = self.position == 4\n        return self.position, 10.0 if terminated else -0.1, terminated, False, {}\nenv = TinyEnv()\nprint(env.reset())\nprint(env.step(1))""",
        8: """from importlib.util import find_spec\nprint('PyBullet installed:', find_spec('pybullet') is not None)\ngravity, friction, time_step = 9.81, 0.8, 1/240\nprint({'gravity_m_per_s2': gravity, 'friction': friction, 'time_step_s': time_step})""",
        9: """algorithms = {'DQN': {'discrete': True, 'continuous': False}, 'A2C': {'discrete': True, 'continuous': True}, 'PPO': {'discrete': True, 'continuous': True}}\naction_type = 'continuous'\nfor name, support in algorithms.items():\n    print(name, 'fits' if support[action_type] else 'does not fit', action_type, 'actions')""",
        10: """import numpy as np\nimport matplotlib.pyplot as plt\nepisodes = np.arange(1, 51)\nmean_reward = -20 + 0.8*episodes + np.random.default_rng(7).normal(0, 3, len(episodes))\nplt.plot(episodes, mean_reward); plt.xlabel('Episode'); plt.ylabel('Mean reward'); plt.grid(); plt.show()""",
        11: """previous_distance, current_distance = 3.0, 2.6\nprogress = previous_distance - current_distance\nreward = progress - 0.01 - 0.05\nprint({'progress': progress, 'time_cost': -0.01, 'smoothness_cost': -0.05, 'total_reward': reward})""",
        12: """import numpy as np\nlearning_rates = [0.0001, 0.0003, 0.001]\nresults = {rate: 60 + 10*np.log10(rate/0.0001 + 1) for rate in learning_rates}\nfor rate, score in results.items(): print(rate, round(score, 1))\nprint('Keep seed, environment, and evaluation tests fixed when comparing.')""",
        13: """successes, episodes = 18, 20\nstraight_distance, path_length = 5.0, 6.25\nsuccess_rate = successes / episodes\npath_efficiency = straight_distance / path_length\nprint('Success rate:', success_rate)\nprint('Path efficiency:', path_efficiency)""",
        14: """import numpy as np\nrng = np.random.default_rng(7)\ntrue_distance = 3.0\nnoisy_distances = true_distance + rng.normal(0, 0.05, 10)\nmotor_gain = rng.uniform(0.9, 1.1)\nprint('Noisy readings:', noisy_distances.round(3))\nprint('Episode motor gain:', round(motor_gain, 3))""",
        15: """import numpy as np\ndef safe_command(policy_v, policy_omega, v_max=0.5, omega_max=1.0, emergency_stop=False):\n    if emergency_stop: return 0.0, 0.0\n    return float(np.clip(policy_v, -v_max, v_max)), float(np.clip(policy_omega, -omega_max, omega_max))\nprint('Clipped command:', safe_command(0.9, -1.6))\nprint('Emergency stop:', safe_command(0.2, 0.1, emergency_stop=True))""",
        16: """from collections import deque\ncommands = [0.0, 0.2, 0.4, 0.2]\ndelay_steps = 2\nbuffer = deque([0.0]*delay_steps, maxlen=delay_steps)\nfor command in commands:\n    delayed = buffer.popleft(); buffer.append(command)\n    print('requested:', command, 'applied after delay:', delayed)""",
        17: """curriculum = [\n    {'stage': 1, 'goal_distance_m': 1.0, 'sensor_noise': 0.0},\n    {'stage': 2, 'goal_distance_m': 3.0, 'sensor_noise': 0.02},\n    {'stage': 3, 'goal_distance_m': 5.0, 'sensor_noise': 0.05},\n]\nfor stage in curriculum: print(stage)""",
    }
    return snippets[number]


def markdown_for(number: int, row: tuple[str, ...]) -> str:
    title, scope, theory, math, analogy, robot, exercise, mistakes = row
    code = code_for(number)
    return f"""# Chapter {number} - {title}\n\n## Learning objective\n\n{scope}\n\n## Beginner theory\n\n{theory}\n\n### Real-world analogy\n\n{analogy}\n\n## Mathematical view\n\n{math}\n\n## Differential-drive robot connection\n\n{robot}\n\n## Practical notebook\n\nNotebook: `../Notebooks/{number:02d}_{title.replace(' ', '_')}.ipynb`\n\nRun Markdown and code cells from top to bottom. Code uses small deterministic examples so you can inspect one idea at a time.\n\n```python\n{code}\n```\n\n## Why this code exists\n\nIt turns chapter idea into numbers you can print, plot, and change safely before using a full robot simulator. Read Markdown cell directly above code for every line and function explanation.\n\n## Exercises\n\n{exercise}\n\n## Common mistakes\n\n{mistakes}\n\n## Summary\n\n{title} is one layer of final autonomous goal-reaching robot. Keep this chapter's output small, measurable, and reproducible before adding later complexity.\n\n## Recommended sources\n\n- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition.\n- Official Gymnasium documentation: https://gymnasium.farama.org/\n- Official PyTorch documentation: https://pytorch.org/docs/stable/\n"""


def notebook_for(number: int, title: str) -> dict:
    code = code_for(number)
    explanation = f"""## Practical code: {title}\n\nThis cell is a small, runnable demonstration. It is not final robot system. It isolates one chapter concept so results stay easy to check.\n\n**How it works:**\n\n- Imports provide numeric arrays and plotting when needed.\n- Constants use SI-style units where applicable: meters, seconds, radians, m/s, and rad/s.\n- Each loop advances a small simulation or calculation step.\n- Printed values expose intermediate result; plot makes behavior visible.\n\n**Expected result:** code runs without extra heavy simulator packages. Change one number, rerun cell, then explain what changed.\n\n**Debugging:** if `NameError` appears, run prior cells. If a plot is missing, rerun this cell. If values look unrealistic, check units and sign conventions."""
    cells = [
        {"cell_type":"markdown","metadata":{},"source":[f"# Chapter {number}: {title}\n", "\n", "Beginner practical notebook. Read each Markdown cell, then run next code cell."],"id":f"title-{number}"},
        {"cell_type":"markdown","metadata":{},"source":explanation.splitlines(keepends=True),"id":f"explain-{number}"},
        {"cell_type":"code","metadata":{},"source":[line+"\n" for line in code.splitlines()],"execution_count":None,"outputs":[],"id":f"code-{number}"},
        {"cell_type":"markdown","metadata":{},"source":["## Try it yourself\n", "\n", "Change one safe value in code, rerun, and record: what changed, why it changed, and whether result matches theory."],"id":f"try-{number}"},
    ]
    return {"cells": cells, "metadata": {"kernelspec":{"display_name":"RLenv","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.12"}}, "nbformat":4, "nbformat_minor":5}


def plot_for(number: int) -> Path:
    plots = ROOT / "assets" / "generated_plots"
    plots.mkdir(parents=True, exist_ok=True)
    x = np.linspace(0, 1, 100)
    y = np.sin((number - 2) * np.pi * x) * np.exp(-x/2)
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.plot(x, y, color="#287271", linewidth=2)
    ax.set_title(f"Chapter {number}: small numerical visualization")
    ax.set_xlabel("Normalized step")
    ax.set_ylabel("Illustrative value")
    ax.grid(True, alpha=.3)
    fig.tight_layout()
    out = plots / f"chapter{number:02d}_plot.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def decorate(canvas, document, number: int, title: str) -> None:
    canvas.saveState(); canvas.setStrokeColor(colors.HexColor("#287271")); canvas.line(1.6*cm, A4[1]-1.35*cm, A4[0]-1.6*cm, A4[1]-1.35*cm)
    canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#555555")); canvas.drawString(1.6*cm, A4[1]-1.05*cm, f"Chapter {number} - {title}"); canvas.drawRightString(A4[0]-1.6*cm, .9*cm, f"Page {document.page}"); canvas.restoreState()


def pdf_for(number: int, row: tuple[str, ...]) -> None:
    title, scope, theory, math, analogy, robot, exercise, mistakes = row
    path = PDFS / f"{number:02d}_{slug(title)}_Expanded.pdf"
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=24, leading=30, alignment=1, textColor=colors.HexColor("#0B3954"))
    h = ParagraphStyle("h", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=colors.HexColor("#0B3954"), spaceBefore=11, spaceAfter=6)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=8)
    box = ParagraphStyle("box", parent=body, backColor=colors.HexColor("#E8F4F5"), borderColor=colors.HexColor("#287271"), borderWidth=.5, borderPadding=7)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.6*cm, rightMargin=1.6*cm, topMargin=1.7*cm, bottomMargin=1.4*cm)
    story = [Spacer(1, 2.2*cm), Paragraph(f"Chapter {number}", title_style), Spacer(1, 8), Paragraph(title, title_style), Spacer(1, 18), Paragraph(scope, box), PageBreak()]
    for heading, text in [("Learning objective", scope), ("Beginner theory", theory), ("Real-world analogy", analogy), ("Mathematical view", math), ("Robot connection", robot), ("Practical implementation", "Notebook contains explained runnable code. Begin with small deterministic experiment, observe output, then change one variable."), ("Exercises", exercise), ("Common mistakes", mistakes), ("Summary", f"{title} is required before final RL robot can train, evaluate, and deploy safely.")]:
        story += [Paragraph(heading, h), Paragraph(text, body)]
        if heading == "Mathematical view":
            image_path = ASSETS / FIGURES[number] if number in FIGURES else plot_for(number)
            if image_path.exists():
                im = Image(str(image_path)); scale = min(15*cm/im.imageWidth, 8.5*cm/im.imageHeight); im.drawWidth, im.drawHeight = im.imageWidth*scale, im.imageHeight*scale
                story += [im, Paragraph("Figure. Visual aid for this chapter. Original GPT Image illustration where applicable; otherwise generated numerical plot.", ParagraphStyle("caption", parent=body, alignment=1, fontSize=8, textColor=colors.grey))]
    table = Table([["Notebook", "Code", "Purpose"], [f"Chapter {number}", "One runnable example", "Connect theory to testable numbers"]], colWidths=[3.4*cm, 5*cm, 5*cm])
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#0B3954")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.3,colors.grey),("PADDING",(0,0),(-1,-1),6)]))
    story += [h and Spacer(1,6), table, Paragraph("References: official Gymnasium, PyTorch, Stable-Baselines3, PyBullet, ROS 2, and NVIDIA Isaac Lab documentation as relevant; Sutton and Barto for RL foundations.", body)]
    doc.build(story, onFirstPage=lambda c,d: decorate(c,d,number,title), onLaterPages=lambda c,d: decorate(c,d,number,title))


def main() -> None:
    for number, row in DATA.items():
        title = row[0]
        for old_file in CHAPTERS.glob(f"{number:02d}_*.md"):
            old_file.unlink()
        for old_notebook in NOTEBOOKS.glob(f"{number:02d}_*.ipynb"):
            old_notebook.unlink()
        (CHAPTERS / f"{number:02d}_{slug(title)}_Expanded.md").write_text(markdown_for(number, row), encoding="utf-8")
        (NOTEBOOKS / f"{number:02d}_{slug(title)}.ipynb").write_text(json.dumps(notebook_for(number, title), indent=1), encoding="utf-8")
        pdf_for(number, row)
        print(f"Built chapter {number}")


if __name__ == "__main__": main()

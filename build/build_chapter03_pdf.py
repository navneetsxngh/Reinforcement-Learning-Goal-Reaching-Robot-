"""Build Chapter 3 expanded Markdown and A4 PDF."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(r"C:\Users\Lenovo\Desktop\Reinforcement Learning Project")
ASSETS = ROOT / "assets" / "chapter03"
MARKDOWN = ROOT / "Chapters" / "03_Python_Ecosystem_Expanded.md"
PDF = ROOT / "PDFs" / "03_Python_Ecosystem_Expanded.pdf"

SECTIONS = [
    ("Learning objective", "Understand tool roles before using them: Python, virtual environments, NumPy, Matplotlib, Gymnasium, Stable-Baselines3, PyTorch, TensorBoard, and PyBullet."),
    ("1. Python and virtual environments", "Python is language connecting every part of this project. A virtual environment is separate package box for one project. Jupyter kernel must use same Python inside that box. If terminal installs package but notebook cannot import it, kernel and installation Python usually differ. Print sys.executable first when debugging."),
    ("2. NumPy", "NumPy stores many numeric values efficiently. A robot observation can be float32 vector: position, heading, speed, goal distance. Shape (5,) means one vector with five values. Shape (32, 5) means batch of 32 observations. Shape mistakes are common: algorithm may expect batch but receive one observation."),
    ("3. Matplotlib", "Matplotlib turns numbers into plots. It can show robot path, reward per episode, success rate, value estimates, and sensor signals. Plot is debugging tool, not proof policy works. Always label axes and units. Use equal axes for 2D map so one meter looks equal horizontally and vertically."),
    ("4. Gymnasium", "Gymnasium provides common environment contract. reset returns initial observation and info. step accepts action and returns next observation, reward, terminated, truncated, info. This standard lets one algorithm work with many environments. Our Chapter 7 robot environment will follow this contract."),
    ("5. Stable-Baselines3", "Stable-Baselines3 supplies tested implementations of DQN, A2C, PPO, callbacks, logging, and evaluation. It does not design your task for you. Environment observation, action, rewards, and termination still decide what agent can learn. We use it later after custom environment is checked."),
    ("6. PyTorch", "PyTorch builds neural networks from tensors. Tensor is numeric array with added support for GPU computation and automatic gradients. Policy network receives observation tensor and produces action or action-distribution parameters. Critic estimates value. Chapter 3 only introduces purpose; neural-network training comes later."),
    ("7. TensorBoard", "TensorBoard reads saved training logs. It helps compare reward curves, episode length, losses, entropy, and success rate. A rising reward curve can hide collisions, so later evaluation will use several metrics and stored trajectories."),
    ("8. PyBullet", "PyBullet is physics simulator. It loads robot URDF models, applies gravity, simulates joints, contacts, friction, motors, and collision. It is a bridge between simple NumPy motion and more realistic robot behavior. Policy can learn wrong behavior if simulated friction or actuator limits are unrealistic."),
    ("9. Toolkit flow", "Python runs code. NumPy stores data. Matplotlib shows data. Gymnasium defines environment. Stable-Baselines3 trains agent. PyTorch runs neural networks. TensorBoard observes training. PyBullet simulates physical robot. Isaac Lab comes later when GPU-parallel, high-fidelity robot learning is useful."),
    ("10. Common mistakes", "Do not install packages into one Python then run another Jupyter kernel. Do not ignore array shape/dtype. Do not trust one pretty plot. Do not train before environment reset and step are tested. Do not install every robotics simulator on first day; add tool when chapter needs it."),
    ("Exercises", "Beginner: print sys.executable; make vector of five float32 values; plot straight path. Intermediate: make batch of ten observations; plot random reward curve; explain shape. Challenge: make trajectory with noise and explain which plot features may indicate sensor noise."),
    ("Summary", "This chapter built tool map and practical habits. Next chapter uses NumPy and Matplotlib again to derive differential-drive robot kinematics."),
]


def create_asset() -> Path:
    ASSETS.mkdir(parents=True, exist_ok=True)
    time = np.linspace(0, 4, 100)
    x = .5 * time
    y = np.sin(time)
    figure, axis = plt.subplots(figsize=(7, 3.8))
    axis.plot(x, y, color="#287271", linewidth=2, label="Robot path")
    axis.scatter(x[0], y[0], color="#2E8B57", s=70, label="Start")
    axis.scatter(x[-1], y[-1], color="#F28E2B", s=70, label="Goal")
    axis.set_xlabel("x position (m)")
    axis.set_ylabel("y position (m)")
    axis.set_title("NumPy data visualized with Matplotlib")
    axis.axis("equal")
    axis.grid(True, alpha=.3)
    axis.legend()
    figure.tight_layout()
    output = ASSETS / "trajectory_example.png"
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def write_markdown() -> None:
    lines = ["# Chapter 3 - Python Ecosystem", "", "## Beginner guide to tools used in reinforcement-learning robotics", "", "**Prerequisites:** Chapters 1 and 2. **Study time:** 3-4 hours.", ""]
    for heading, text in SECTIONS:
        lines += [f"## {heading}", "", text, ""]
    lines += ["## Notebook practice", "", "Run `../Notebooks/03_Python_Ecosystem.ipynb`. Every code cell has a Markdown explanation before it. Code checks interpreter, builds observation vectors/batches, plots a trajectory, and checks optional future-course packages.", "", "## Requirements", "", "`requirements.txt` now lists current notebook tools plus future packages: gymnasium, stable-baselines3, torch, tensorboard, pybullet. Install only when ready: `python -m pip install -r requirements.txt`.", "", "## References", "", "- NumPy Documentation: https://numpy.org/doc/\n- Matplotlib Documentation: https://matplotlib.org/stable/\n- Gymnasium Environment API: https://gymnasium.farama.org/api/env/\n- Stable-Baselines3 Documentation: https://stable-baselines3.readthedocs.io/\n- PyTorch Documentation: https://pytorch.org/docs/stable/\n- PyBullet Quickstart Guide: https://pybullet.org/wordpress/"]
    MARKDOWN.write_text("\n".join(lines) + "\n", encoding="utf-8")


def decorate(canvas, document) -> None:
    canvas.saveState(); canvas.setStrokeColor(colors.HexColor("#287271")); canvas.line(1.6*cm, A4[1]-1.35*cm, A4[0]-1.6*cm, A4[1]-1.35*cm)
    canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#555555")); canvas.drawString(1.6*cm, A4[1]-1.05*cm, "Chapter 3 - Python Ecosystem"); canvas.drawRightString(A4[0]-1.6*cm, .9*cm, f"Page {document.page}"); canvas.restoreState()


def write_pdf(asset: Path) -> None:
    styles = getSampleStyleSheet()
    title = ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=26, leading=31, alignment=1, textColor=colors.HexColor("#0B3954"))
    heading = ParagraphStyle("heading", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=colors.HexColor("#0B3954"), spaceBefore=12, spaceAfter=7)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=8)
    callout = ParagraphStyle("callout", parent=body, backColor=colors.HexColor("#E8F4F5"), borderColor=colors.HexColor("#287271"), borderWidth=.5, borderPadding=7)
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=1.6*cm, rightMargin=1.6*cm, topMargin=1.7*cm, bottomMargin=1.4*cm)
    story = [Spacer(1, 2*cm), Paragraph("Chapter 3", title), Spacer(1, 8), Paragraph("Python Ecosystem", title), Spacer(1, 18), Paragraph("Tools that turn reinforcement-learning ideas into working robot experiments", callout), PageBreak(), Paragraph("Table of contents", heading)]
    story += [Paragraph(heading_text, body) for heading_text, _ in SECTIONS]
    for heading_text, text in SECTIONS:
        story += [Paragraph(heading_text, heading), Paragraph(text, body)]
        if heading_text == "2. NumPy":
            table = Table([["Object", "Example shape", "Meaning"], ["One observation", "(5,)", "Five numeric features"], ["Batch", "(32, 5)", "32 observations, five features each"]], colWidths=[4*cm, 4*cm, 5*cm])
            table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0B3954")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), .3, colors.grey), ("PADDING", (0,0), (-1,-1), 6)])); story += [table, Spacer(1,8)]
        if heading_text == "3. Matplotlib":
            story += [Image(str(asset), width=15*cm, height=8.1*cm), Paragraph("Figure 1. Plot makes a simple robot trajectory visible before physics simulation is introduced.", ParagraphStyle("caption", parent=body, alignment=1, fontSize=8, textColor=colors.grey))]
        if heading_text == "9. Toolkit flow":
            story += [Paragraph("Python -> NumPy -> Gymnasium -> Stable-Baselines3/PyTorch -> TensorBoard; PyBullet supplies robot physics for later simulation.", callout)]
    story += [Paragraph("Before Chapter 4", heading), Paragraph("You should identify current Python kernel, explain array shape, create plot, and name role of every package. Next: differential-drive robot kinematics.", body)]
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)


def main() -> None:
    PDF.parent.mkdir(parents=True, exist_ok=True); write_markdown(); write_pdf(create_asset()); print(PDF)


if __name__ == "__main__": main()

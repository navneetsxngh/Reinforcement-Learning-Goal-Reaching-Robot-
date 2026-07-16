"""Build beginner-friendly Chapter 2 Markdown and PDF."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(r"C:\Users\Lenovo\Desktop\Reinforcement Learning Project")
ASSETS = ROOT / "assets" / "chapter02"
MARKDOWN = ROOT / "Chapters" / "02_Mathematics_of_Reinforcement_Learning_Expanded.md"
PDF = ROOT / "PDFs" / "02_Mathematics_of_Reinforcement_Learning_Expanded.pdf"


SECTIONS = [
    ("Learning objective", "Learn how RL describes a decision problem using an MDP, how future reward becomes return, and how value estimates improve. This chapter uses small numbers before neural networks or robot simulators."),
    ("1. Why mathematics helps", "Math is a precise language for asking: if robot is here and takes this action, what may happen next, and how good is that over time? It does not replace intuition. It prevents hidden assumptions. A differential-drive robot later uses same ideas with positions, wheel speeds, and sensor observations."),
    ("2. Markov Decision Process", "An MDP is written M = (S, A, P, R, gamma). S is possible states, such as robot location and heading. A is available actions, such as turning or moving forward. P is transition rule: probability of next state after action. R is reward rule. gamma is discount factor. Markov property means current state contains information needed to predict future. Position alone may be insufficient if current speed changes next position; include speed when it matters."),
    ("3. Return", "Reward is one immediate score. Return is sum of current and future rewards. G_t = R_(t+1) + gamma R_(t+2) + gamma^2 R_(t+3) + ... . G_t and R use reward points. gamma has no unit. For rewards 1, 1, 10 and gamma 0.9, return is 1 + 0.9*1 + 0.9^2*10 = 10.0. gamma near zero prefers immediate reward; gamma near one values distant goal more."),
    ("4. Bellman idea", "Bellman idea rewrites long return one step at a time: value now equals immediate reward plus discounted estimated value later. In deterministic world, Q(s,a) = r + gamma V(next_state). It is like route planning: score first road segment, then add expected quality of rest of route."),
    ("5. Policy evaluation and improvement", "Policy evaluation asks how good a fixed decision rule is. Policy improvement changes rule by selecting actions with better estimated values. Repeat evaluation and improvement, and policy can improve. Do not mix them: first measure current rule, then decide whether to change it."),
    ("6. Dynamic programming", "Dynamic programming knows environment model P and R. It repeatedly backs values up from next states. Value iteration chooses best action during each backup. Policy iteration alternates evaluation then improvement. This is excellent for small known worlds, but a real robot often does not know exact floor friction or transition probabilities."),
    ("7. Monte Carlo and TD", "Monte Carlo waits for complete episode, then learns from actual return. TD learning updates after one transition: V(s) = V(s) + alpha [r + gamma V(s_next) - V(s)]. alpha is unitless learning rate. Bracket is TD error, or surprise. Monte Carlo needs episode end; TD can learn while robot is still moving."),
    ("8. Robot connection", "For goal-reaching robot, state might include relative goal distance, bearing, and speed. Action could be linear and angular velocity. Transition is changed pose after small time step. Reward can reward safe progress. Same math remains; only state/action spaces become larger and often continuous."),
    ("9. Common mistakes", "Do not confuse transition probability with reward. Do not treat gamma as learning rate. Do not use gamma=1 for endless tasks without checking return. Do not claim value is immediate reward. Do not treat one value-iteration sweep as final answer."),
    ("10. Exercises", "Beginner: calculate return for rewards [-1, -1, 10] using gamma 0.9. Intermediate: add an obstacle state and collision reward. Challenge: change transition model so forward action succeeds 80 percent of time, then calculate expected backup."),
    ("Summary", "MDP defines decision world. Return values future reward. Bellman backup connects one step to future. Dynamic programming uses known model. Monte Carlo waits for full episode. TD learns from one transition. Chapter 3 turns this math into Python tools and standard RL libraries."),
]


def create_plot() -> Path:
    ASSETS.mkdir(parents=True, exist_ok=True)
    gamma = 0.9
    values = {"start": 0.0, "middle": 0.0, "goal": 0.0}
    history = []
    for _ in range(8):
        old = values.copy()
        values["middle"] = max(10.0 + gamma * old["goal"], -1.0 + gamma * old["middle"])
        values["start"] = max(-1.0 + gamma * old["middle"], -1.0 + gamma * old["start"])
        history.append((values["start"], values["middle"]))
    array = np.array(history)
    figure, axis = plt.subplots(figsize=(7, 3.6))
    axis.plot(array[:, 0], marker="o", label="V(start)")
    axis.plot(array[:, 1], marker="o", label="V(middle)")
    axis.set_xlabel("Value-iteration sweep")
    axis.set_ylabel("Estimated value (reward points)")
    axis.set_title("Value estimates propagate backward from goal")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    output = ASSETS / "value_iteration.png"
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def build_markdown() -> None:
    rows = ["# Chapter 2 - Mathematics of Reinforcement Learning", "", "## Beginner guide to MDPs, returns, Bellman backups, and learning updates", "", "**Prerequisites:** Chapter 1. **Study time:** 4-6 hours.", ""]
    for heading, body in SECTIONS:
        rows += [f"## {heading}", "", body, ""]
    rows += ["## Worked numerical example", "", "Tiny navigation world has states `start`, `middle`, `goal`. Forward from start gives reward -1 and reaches middle. Forward from middle gives +10 and reaches goal. With gamma 0.9, return from start is `-1 + 0.9*10 = 8.0` reward points.", "", "## Notebook", "", "Run [02_Mathematics_of_Reinforcement_Learning.ipynb](../Notebooks/02_Mathematics_of_Reinforcement_Learning.ipynb). Notebook includes Markdown explanation before every code cell, then executable examples for MDP definition, discounted return, Bellman backup, value iteration, and TD update.", "", "## References", "", "1. Sutton, R. S., and Barto, A. G. *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018. https://mitpress.mit.edu/9780262039246/reinforcement-learning/", "2. Gymnasium Documentation. *Environment API*. Accessed 15 July 2026. https://gymnasium.farama.org/api/env/"]
    MARKDOWN.write_text("\n".join(rows) + "\n", encoding="utf-8")


def page(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#287271"))
    canvas.line(1.6*cm, A4[1]-1.35*cm, A4[0]-1.6*cm, A4[1]-1.35*cm)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(1.6*cm, A4[1]-1.05*cm, "Chapter 2 - Mathematics of Reinforcement Learning")
    canvas.drawRightString(A4[0]-1.6*cm, 0.9*cm, f"Page {document.page}")
    canvas.restoreState()


def build_pdf(plot: Path) -> None:
    styles = getSampleStyleSheet()
    title = ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=26, leading=32, alignment=1, textColor=colors.HexColor("#0B3954"))
    heading = ParagraphStyle("heading", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=colors.HexColor("#0B3954"), spaceBefore=12, spaceAfter=7)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=8)
    box = ParagraphStyle("box", parent=body, backColor=colors.HexColor("#E8F4F5"), borderColor=colors.HexColor("#287271"), borderWidth=0.5, borderPadding=7)
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=1.6*cm, rightMargin=1.6*cm, topMargin=1.7*cm, bottomMargin=1.4*cm)
    story = [Spacer(1, 2*cm), Paragraph("Chapter 2", title), Spacer(1, 8), Paragraph("Mathematics of Reinforcement Learning", title), Spacer(1, 18), Paragraph("How robot decisions become numbers we can calculate", box), PageBreak(), Paragraph("Table of contents", heading)]
    story += [Paragraph(h, body) for h, _ in SECTIONS]
    for index, (section, text) in enumerate(SECTIONS):
        story += [Paragraph(section, heading), Paragraph(text, body)]
        if section == "3. Return":
            table = Table([["Future reward", "Discount factor", "Contribution"], ["1", "1", "1.00"], ["1", "0.9", "0.90"], ["10", "0.9^2", "8.10"]], colWidths=[4.2*cm, 4.2*cm, 4.2*cm])
            table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0B3954")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), .3, colors.grey), ("ALIGN", (0,0), (-1,-1), "CENTER"), ("PADDING", (0,0), (-1,-1), 6)]))
            story += [table, Spacer(1, 8), Paragraph("Total return = 10.0 reward points.", box)]
        if section == "6. Dynamic programming":
            image = Image(str(plot), width=15*cm, height=7.7*cm)
            story += [image, Paragraph("Figure 1. Value estimates move backward from a known goal through repeated Bellman backups.", ParagraphStyle("caption", parent=body, alignment=1, fontSize=8, textColor=colors.grey))]
        if section == "7. Monte Carlo and TD":
            story += [Paragraph("Worked TD update: current V(s)=2, reward=-1, next value=8, gamma=0.9, alpha=0.2. Target=-1+0.9*8=6.2. TD error=6.2-2=4.2. New value=2+0.2*4.2=2.84.", box)]
    story += [Paragraph("Key equations", heading), Paragraph("Return: G_t = R_(t+1) + gamma R_(t+2) + ...<br/>Bellman backup: Q(s,a) = r + gamma V(s_next)<br/>TD update: V(s) = V(s) + alpha [r + gamma V(s_next) - V(s)]", box), Paragraph("References", heading), Paragraph("Sutton and Barto (2018), *Reinforcement Learning: An Introduction*. Gymnasium Documentation, Environment API. Full links in expanded Markdown.", body)]
    doc.build(story, onFirstPage=page, onLaterPages=page)


def main() -> None:
    PDF.parent.mkdir(parents=True, exist_ok=True)
    build_markdown()
    build_pdf(create_plot())
    print(PDF)


if __name__ == "__main__":
    main()

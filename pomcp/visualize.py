"""Headless figures for the grid episode, history tree, and belief update."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np

from demo import MAP


COLORS = ("#4362a2", "#087c73", "#995161", "#77549b")
INK = "#273747"
CHOSEN = "#a9571c"
ACTIVE = "#fff0d2"


def plot_episode(grid, route, target, posterior, events, path):
    fig, (map_ax, chart) = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    board = [[int(char != "#") for char in row] for row in MAP]
    map_ax.imshow(board, cmap=ListedColormap(["#44515d", "#f1f4f3"]), vmin=0, vmax=1)
    for idx, (row, col) in enumerate(grid.targets):
        map_ax.scatter(col, row, marker="*" if idx == target else "D", s=170 if idx == target else 62,
                       color=COLORS[idx], edgecolor="white", zorder=4)
        map_ax.annotate(grid.labels[idx], (col, row), xytext=(10, 5), textcoords="offset points",
                        color=COLORS[idx], weight="bold")
    rows, cols = np.array(route).T
    map_ax.plot(cols, rows, "o-", color=INK, linewidth=1.8, markersize=4, label="Path")
    map_ax.scatter(cols[0], rows[0], s=70, facecolor="white", edgecolor=INK, zorder=5, label="Start")
    for turn, (action, _, _) in enumerate(events, 1):
        if action == "Listen":
            map_ax.scatter(cols[turn], rows[turn], s=118, facecolor="none", edgecolor=CHOSEN,
                           linewidth=2, zorder=5)
    map_ax.scatter([], [], s=88, facecolor="none", edgecolor=CHOSEN, label="Listen")
    map_ax.scatter([], [], marker="*", s=100, color=INK, label="True beacon")
    map_ax.set(title="Robot trajectory", xticks=range(len(MAP[0])), yticks=range(len(MAP)),
               xlabel="Column", ylabel="Row")
    map_ax.tick_params(length=0)
    map_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=8, frameon=False)

    for idx, label in enumerate(grid.labels):
        chart.step(range(len(route)), posterior[:, idx], where="post", marker="o", ms=3,
                   color=COLORS[idx], label=label)
    for turn, (action, _, _) in enumerate(events, 1):
        if action == "Listen":
            chart.axvline(turn, color=CHOSEN, linestyle=":", linewidth=1.1)
    chart.set(title="Target belief after each observation", xlabel="Real step", ylabel="Probability",
              xlim=(-0.12, len(events) + 0.12), ylim=(-0.03, 1.04))
    chart.xaxis.set_major_locator(MaxNLocator(integer=True))
    chart.grid(axis="y", alpha=0.23)
    chart.legend(ncol=len(grid.labels), loc="upper left", frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_tree(ax, frame):
    """Show all root actions and their simulated outcomes, plus one continuation."""
    root = frame.root

    def box(x, y, label, active=False):
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", facecolor=ACTIVE if active else "#edf2f6",
                          edgecolor=CHOSEN if active else "#aab8c5"), zorder=3)

    def link(parent, child, active=False):
        ax.plot(*zip(parent, child), color=CHOSEN if active else "#aab8c5", linewidth=1.4 if active else 1)

    outcomes = {action: dict(edge.observations) for action, edge in root.actions.items()}
    outcomes[frame.action].setdefault(frame.observation, None)
    width = sum(max(1, len(observations)) for observations in outcomes.values())
    top = ((width - 1) / 2, 2.85)
    box(*top, f"Current history\nN = {root.visits}")
    column = 0
    for action, edge in root.actions.items():
        selected = action == frame.action
        observations = sorted(outcomes[action].items())
        span = max(1, len(observations))
        act = (column + (span - 1) / 2, 1.95)
        link(top, act, selected)
        value = f"{edge.value:.2f}" if edge.visits else "–"
        box(*act, f"{action}\nN = {edge.visits}\nV = {value}", selected)
        for offset, (observation, node) in enumerate(observations):
            matched = selected and observation == frame.observation
            outcome = (column + offset, 0.96)
            link(act, outcome, matched)
            count = len(node.particles) if node else 0
            box(*outcome, f"{observation}\nB: {count}", matched)
            tried = [(name, child) for name, child in node.actions.items() if child.visits] if node else []
            if matched and tried:
                name, child = max(tried, key=lambda item: item[1].value)
                continuation = (outcome[0], 0.12)
                link(outcome, continuation)
                box(*continuation, f"Best simulated\n{name} · V = {child.value:.2f}")
        column += span
    ax.set(xlim=(-0.55, width - 0.45), ylim=(-0.16, 3.18),
           title="History tree excerpt  ·  orange marks the realized branch")
    ax.axis("off")


def plot_planning(grid, frame, path):
    fig, (tree, bars) = plt.subplots(1, 2, figsize=(12, 4.3), width_ratios=(2.1, 1),
                                    layout="constrained")
    fig.suptitle(f"Step {frame.turn}  |  {frame.action} → {frame.observation}", fontsize=14, weight="bold")
    draw_tree(tree, frame)
    locations = np.arange(len(grid.labels))
    bars.bar(locations - 0.17, frame.before, width=0.34, color="#b9c8d8", label="Prior")
    bars.bar(locations + 0.17, frame.after, width=0.34, color="#087c73", label="Posterior")
    bars.set(title="Belief update", xlabel="Beacon location", ylabel="Probability",
             xticks=locations, xticklabels=grid.labels, ylim=(0, 1.05))
    bars.grid(axis="y", alpha=0.23)
    bars.set_axisbelow(True)
    bars.legend(frameon=False)
    reused, filtered, replayed = frame.sources
    bars.text(0.5, -0.21, f"Particles: tree {reused}  ·  rejection {filtered}  ·  replay {replayed}",
              ha="center", transform=bars.transAxes, fontsize=8.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)

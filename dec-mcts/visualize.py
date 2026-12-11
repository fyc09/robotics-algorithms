"""Matplotlib figures. The planner and simulation do not depend on Matplotlib."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
import numpy as np


COLORS = ("#08766e", "#a33555", "#4c51a3")
CHOSEN = "#dd8427"


def plot_exploration(grid, routes, initial, coverage, target):
    fig, (map_ax, progress) = plt.subplots(1, 2, figsize=(11, 4.7),
                                          width_ratios=(1.5, 1), layout="constrained")
    image = np.zeros((grid.height, grid.width))
    for cell in grid.free:
        bit = 1 << cell
        image[grid.rc(cell)] = 3 if initial & bit else 2 if grid.seen & bit else 1
    map_ax.imshow(image, cmap=ListedColormap(["#343d48", "#f5f2e9", "#c8e7e5", "#8ac9c8"]),
                  vmin=0, vmax=3)
    for index, route in enumerate(routes):
        rows, cols = zip(*(grid.rc(cell) for cell in route))
        color = COLORS[index % len(COLORS)]
        map_ax.plot(cols, rows, "o-", color=color, ms=3, lw=1.65, label=f"R{index + 1}")
        map_ax.scatter(cols[0], rows[0], s=75, facecolors="white", edgecolors=color, zorder=4)
        map_ax.scatter(cols[-1], rows[-1], s=75, marker="s", color=color, zorder=4)
    map_ax.set(xticks=range(grid.width), yticks=range(grid.height), title="Executed trajectories")
    map_ax.tick_params(length=0, labelsize=8)
    map_ax.set_xticks(np.arange(grid.width + 1) - 0.5, minor=True)
    map_ax.set_yticks(np.arange(grid.height + 1) - 0.5, minor=True)
    map_ax.grid(which="minor", color="white", alpha=0.4, linewidth=0.7)
    map_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(routes), frameon=False)
    map_ax.set_xlabel("Open circle: start  |  Square: finish  |  Teal cells: observed", fontsize=9)

    steps = np.arange(len(coverage))
    progress.plot(steps, coverage, "o-", ms=3.5, color="#08766e")
    progress.axhline(len(grid.free), ls="--", color="#747e87", lw=1, label="Total free cells")
    progress.set(title="Team coverage", xlabel="Executed steps", ylabel="Observed free cells",
                 xlim=(0, steps[-1]), ylim=(0, len(grid.free) * 1.05))
    progress.grid(axis="y", alpha=0.25)
    progress.legend(loc="lower right", frameon=False)
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_tree(ax, robot, max_mean):
    nodes, edges = {}, []
    next_leaf = 0

    def place(node):
        nonlocal next_leaf
        if node.children:
            children = [place(child) for child in node.children]
            x = (children[0][0] + children[-1][0]) / 2
        else:
            children = []
            x = next_leaf
            next_leaf += 1
        point = (x, len(node.path))
        nodes[node.path] = point
        edges.extend((point, child) for child in children)
        return point

    place(robot.tree.root)
    ax.add_collection(LineCollection(edges, color="#88959d", linewidth=0.65, alpha=0.6))
    means = [node.mean for node in robot.tree.nodes]
    points = [nodes[node.path] for node in robot.tree.nodes]
    dots = ax.scatter(*zip(*points), c=means, cmap="viridis", vmin=0, vmax=max_mean,
                      s=11, zorder=2)
    if robot.origins:
        ax.scatter(*zip(*(nodes[path] for path in robot.origins.values())), s=47,
                   facecolors="none", edgecolors="#28384c", lw=0.9, zorder=3)
        ax.scatter(*nodes[robot.origins[robot.best()]], s=83, facecolors="none",
                   edgecolors=CHOSEN, lw=1.8, zorder=4)
    depth = max(y for _, y in points)
    ax.margins(x=0.035)
    ax.set(ylim=(depth + 0.4, -0.4), yticks=range(depth + 1), xticks=[], ylabel="Depth")
    return dots


def plot_planning(grid, starts, robots, target):
    fig, axes = plt.subplots(len(robots), 2, figsize=(12, 2.65 * len(robots) + 0.95),
                             width_ratios=(1.62, 1), squeeze=False, layout="constrained")
    fig.suptitle("Last planning round  |  rings mark candidate origins  |  orange marks argmax q",
                 fontsize=13)
    compass = {(-1, 0): "N", (1, 0): "S", (0, -1): "W", (0, 1): "E"}
    max_mean = max(0.1, *(node.mean for robot in robots for node in robot.tree.nodes))
    max_probability = max(max(robot.current.q) for robot in robots)
    tree_axes = []
    for index, (start, robot, (tree_ax, bars)) in enumerate(zip(starts, robots, axes)):
        tree_axes.append(tree_ax)
        dots = draw_tree(tree_ax, robot, max_mean)
        tree_ax.set_title(f"R{index + 1}  |  {len(robot.tree.nodes)} nodes, {robot.tree.t} rollouts", loc="left")
        labels = []
        for path in robot.current.paths:
            coords = [grid.rc(cell) for cell in (start, *path)]
            labels.append(" ".join(compass[(b[0] - a[0], b[1] - a[1])]
                                   for a, b in zip(coords, coords[1:])) or "Empty")
        order = np.argsort(-np.asarray(robot.current.q), kind="stable")
        q = np.asarray(robot.current.q)[order]
        colors = [CHOSEN] + [COLORS[index % len(COLORS)]] * (len(order) - 1)
        patches = bars.barh(range(len(order)), q, color=colors)
        bars.bar_label(patches, fmt="%.3f", padding=4, fontsize=8)
        bars.set(yticks=range(len(order)), yticklabels=[labels[i] for i in order],
                 xlabel="Probability q", xlim=(0, max(0.3, max_probability * 1.2)))
        bars.invert_yaxis()
        bars.grid(axis="x", alpha=0.22)
        bars.set_axisbelow(True)
    fig.colorbar(dots, ax=tree_axes, label="Discounted mean reward", shrink=0.78)
    fig.savefig(target, dpi=150)
    plt.close(fig)

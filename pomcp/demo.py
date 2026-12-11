"""A robot searches a 2-D grid for a hidden beacon using a noisy receiver."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pomcp import History, POMCP


MAP = (
    ".........",
    ".A..#..B.",
    "..#.#.#..",
    "....S....",
    "..#.#.#..",
    ".C..#..D.",
    ".........",
)
MOVES = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}


class Grid:
    actions = (*MOVES, "Listen")
    accuracy = 0.86

    def __init__(self):
        self.free = {(r, c) for r, row in enumerate(MAP) for c, char in enumerate(row) if char != "#"}
        labels = {char: (r, c) for r, row in enumerate(MAP) for c, char in enumerate(row)
                  if char not in ".#"}
        self.start = labels.pop("S")
        self.labels = tuple(sorted(labels))
        self.targets = tuple(labels[key] for key in self.labels)

    def initial(self, rng):
        return self.start, int(rng.integers(len(self.targets)))

    def terminal(self, state):
        position, target = state
        return position == self.targets[target]

    def step(self, state, action, rng):
        position, target = state
        if action == "Listen":
            heard = target
            if rng.random() >= self.accuracy:
                alternatives = [i for i in range(len(self.targets)) if i != target]
                heard = alternatives[rng.integers(len(alternatives))]
            return state, self.labels[heard], -0.5
        dr, dc = MOVES[action]
        destination = position[0] + dr, position[1] + dc
        successor = (destination if destination in self.free else position), target
        if self.terminal(successor):
            return successor, "Found", 10.0
        return successor, "Quiet", -0.35

    def probabilities(self, belief):
        return np.bincount([target for _, target in belief], minlength=len(self.targets)) / len(belief)


@dataclass
class Decision:
    turn: int
    root: History
    action: str
    observation: str
    before: np.ndarray
    after: np.ndarray
    sources: tuple


def explore(grid, seed=7, turns=18, simulations=2200, particles=512):
    world_seed, planning_seed = np.random.SeedSequence(seed).spawn(2)
    world = np.random.default_rng(world_seed)
    planner = POMCP(grid.actions, grid.initial, grid.step, np.random.default_rng(planning_seed),
                    terminal=grid.terminal, particles=particles)
    state = grid.initial(world)
    route = [state[0]]
    posterior = [grid.probabilities(planner.belief)]
    events = []
    frame = None
    for turn in range(1, turns + 1):
        action = planner.search(simulations)
        state, observation, reward = grid.step(state, action, world)
        # Freeze the first sensing decision (or the first move as a fallback).
        snapshot = frame is None or (action == "Listen" and frame.action != "Listen")
        if snapshot:
            root = deepcopy(planner.root)
        sources = planner.advance(action, observation)
        posterior.append(grid.probabilities(planner.belief))
        route.append(state[0])
        events.append((action, observation, reward))
        if snapshot:
            frame = Decision(turn, root, action, observation, posterior[-2], posterior[-1], sources)
        if grid.terminal(state):
            break
    return route, state[1], np.array(posterior), events, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--turns", type=int, default=18)
    parser.add_argument("--simulations", type=int, default=2200)
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("output"))
    args = parser.parse_args()
    if args.seed < 0 or min(args.turns, args.particles) < 1 or args.simulations < 2:
        parser.error("seed must be nonnegative, turns/particles positive, simulations at least 2")

    from visualize import plot_episode, plot_planning

    grid = Grid()
    route, target, posterior, events, frame = explore(
        grid, args.seed, args.turns, args.simulations, args.particles
    )
    args.out.mkdir(parents=True, exist_ok=True)
    plot_episode(grid, route, target, posterior, events, args.out / "episode.png")
    plot_planning(grid, frame, args.out / "planning.png")
    print(f"Belief order: {', '.join(grid.labels)}")
    for turn, (action, observation, reward) in enumerate(events, 1):
        print(f"{turn:2d} {action:6s} {observation:5s} r={reward:5.2f}  belief={posterior[turn].round(3)}")
    found = events[-1][1] == "Found"
    print(f"Beacon {grid.labels[target]} {'found' if found else 'not reached'} in {len(events)} steps")
    print(f"Figures: {args.out.resolve()}")


if __name__ == "__main__":
    main()

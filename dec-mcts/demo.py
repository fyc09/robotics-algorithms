"""Explore a 2-D grid, execute one action, update the map, and replan."""

import argparse
from functools import partial
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

from dec_mcts import Robot, Tree


MAP = (
    "...............",
    "..####...###...",
    "...............",
    "....#..#.......",
    "....#..#...#...",
    ".......#...#...",
    ".##........#...",
    "......###......",
    "..#........##..",
    "..#............",
    "...............",
)
STARTS = ((4, 5), (5, 5), (6, 5))


class Grid:
    def __init__(self, rows, horizon):
        self.height, self.width = len(rows), len(rows[0])
        self.horizon = horizon
        self.free = {r * self.width + c for r, row in enumerate(rows)
                     for c, char in enumerate(row) if char == "."}
        self.neighbors = {}
        self.sensor = {}
        for cell in self.free:
            r, c = self.rc(cell)
            adjacent = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
            self.neighbors[cell] = tuple(
                rr * self.width + cc for rr, cc in adjacent
                if 0 <= cc < self.width and rr * self.width + cc in self.free
            )
            self.sensor[cell] = (1 << cell) | sum(1 << n for n in self.neighbors[cell])
        self.seen = 0

    def rc(self, cell):
        return divmod(cell, self.width)

    def observe(self, path):
        mask = 0
        for cell in path:
            mask |= self.sensor[cell]
        return mask

    def actions(self, start, path):
        if len(path) < self.horizon:
            return self.neighbors[path[-1] if path else start]
        return ()

    def utility(self, joint):
        observed = 0
        for path in joint:
            observed |= self.observe(path)
        return (observed & ~self.seen).bit_count() / (5 * self.horizon)

    def rollout(self, start, path, peers, rng):
        covered = self.seen | self.observe(path)
        for peer in peers:
            covered |= self.observe(peer)
        while moves := self.actions(start, path):
            if rng.random() < 0.25:
                cell = moves[rng.integers(len(moves))]
            else:
                # Prefer new coverage conditional on the sampled peer paths.
                gains = [(self.sensor[cell] & ~covered).bit_count() for cell in moves]
                best_gain = max(gains)
                ties = [cell for cell, gain in zip(moves, gains) if gain == best_gain]
                cell = ties[rng.integers(len(ties))]
            covered |= self.sensor[cell]
            path += (cell,)
        return path


def plan(grid, positions, rng, loss, periods=(2, 4, 8, 16, 32)):
    """Simulate independent robot clocks and delayed, lossy point-to-point links."""
    seeds = rng.integers(2**32, size=len(positions))
    robots = [Robot(Tree(partial(grid.actions, start), partial(grid.rollout, start),
                         grid.utility, np.random.default_rng(seed), robot_id=robot_id),
                    team_size=len(positions), periods=periods)
              for robot_id, (start, seed) in enumerate(zip(positions, seeds))]
    inboxes = [[] for _ in robots]
    clocks = [(rng.random(), sender) for sender in range(len(robots))]
    clocks.sort()
    while clocks:
        now, sender = heappop(clocks)

        def transmit(version, distribution):
            for receiver, inbox in enumerate(inboxes):
                if receiver != sender and rng.random() >= loss:
                    arrival = now + rng.uniform(0, 2.5)
                    heappush(inbox, (arrival, sender, version, distribution))

        def receive():
            inbox = inboxes[sender]
            while inbox and inbox[0][0] <= now:
                yield heappop(inbox)[1:]

        robot = robots[sender]
        robot.step(transmit, receive)
        if robot.iteration < robot.budget:
            heappush(clocks, (now + rng.uniform(0.7, 1.3), sender))
    return robots


def explore(grid, positions, turns, seed, loss):
    rng = np.random.default_rng(seed)
    routes = [[position] for position in positions]
    grid.seen = initial = grid.observe(positions)
    coverage = [initial.bit_count()]
    for _ in range(turns):
        robots = plan(grid, positions, rng, loss)
        planned_starts = positions
        plans = [robot.best() for robot in robots]
        positions = [path[0] if path else start for path, start in zip(plans, positions)]
        for route, position in zip(routes, positions):
            route.append(position)
        grid.seen |= grid.observe(positions)
        coverage.append(grid.seen.bit_count())
    return routes, initial, coverage, planned_starts, robots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--loss", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("output"))
    args = parser.parse_args()
    if min(args.turns, args.horizon) < 1 or args.seed < 0 or not 0 <= args.loss <= 1:
        parser.error("turns/horizon must be positive, seed nonnegative, and loss in [0, 1]")

    from visualize import plot_exploration, plot_planning

    grid = Grid(MAP, args.horizon)
    positions = [r * grid.width + c for r, c in STARTS]
    routes, initial, coverage, starts, robots = explore(
        grid, positions, args.turns, args.seed, args.loss
    )
    args.out.mkdir(parents=True, exist_ok=True)
    plot_exploration(grid, routes, initial, coverage, args.out / "exploration.png")
    plot_planning(grid, starts, robots, args.out / "planning.png")
    print(f"Coverage: {coverage[0]} -> {coverage[-1]} / {len(grid.free)} free cells")
    print(f"Per-step coverage: {coverage}")
    print(f"Figures: {args.out.resolve()}")


if __name__ == "__main__":
    main()

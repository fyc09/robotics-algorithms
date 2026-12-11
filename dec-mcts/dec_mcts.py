"""Best et al., Dec-MCTS, Section 4. Paths contain actions in execution order."""

from dataclasses import dataclass, field
from itertools import product
from math import fsum, log, prod, sqrt

import numpy as np


def marginal(g, path, peers):
    """Eq. (1), with the empty sequence as the no-reward action."""
    return g((path, *peers)) - g(((), *peers))


@dataclass
class Node:
    path: tuple
    untried: list
    children: list = field(default_factory=list)
    first_rollout: tuple | None = None
    last: int = 0
    weight: float = 0.0
    total: float = 0.0

    @property
    def mean(self):
        # Eq. (6): both terms age by the same factor, so their ratio is unchanged.
        return self.total / self.weight

    def count(self, t, gamma):
        return self.weight * gamma ** (t - self.last)

    def record(self, reward, t, gamma):
        # Eqs. (4), (6): age by global rollout time, including visits elsewhere.
        self.weight = self.count(t, gamma) + 1
        self.total = self.total * gamma ** (t - self.last) + reward
        self.last = t


def duct_child(node, t, gamma, cp):
    counts = [child.count(t, gamma) for child in node.children]
    # Eq. (5) counts child selections. It excludes the parent's first rollout.
    parent_count = fsum(counts)
    # A discounted count can fall below one when this subtree is stale.
    log_parent = log(max(1.0, parent_count))

    def bound(pair):
        child, count = pair
        if not log_parent:
            return child.mean
        bonus = 2 * cp * sqrt(log_parent / count) if count else float("inf")
        return child.mean + bonus  # Eqs. (3), (7)

    return max(zip(node.children, counts), key=bound)[0]  # Eq. (2)


class Tree:
    def __init__(self, actions, rollout, g, rng, gamma=0.98, cp=0.38, robot_id=0):
        self.actions, self.rollout, self.rng = actions, rollout, rng
        self.robot_id = robot_id

        # Helpers pass the local path first. Give the objective robot-ID order.
        def ordered_utility(joint):
            local, *peers = joint
            return g((*peers[:robot_id], local, *peers[robot_id:]))

        self.g = ordered_utility
        self.gamma, self.cp = gamma, cp
        self.root = Node((), list(actions(())))
        self.nodes = [self.root]
        self.t = 0

    def grow(self, peers, samples):
        """Algorithm 2. Feasible actions and rollout enforce the action budget."""
        for _ in range(samples):
            node = self.root
            ancestry = [node]
            while not node.untried and node.children:  # line 3
                node = duct_child(node, self.t, self.gamma, self.cp)
                ancestry.append(node)
            if node.untried:  # line 4
                action = node.untried.pop(self.rng.integers(len(node.untried)))
                path = node.path + (action,)
                child = Node(path, list(self.actions(path)))
                node.children.append(child)
                self.nodes.append(child)
                node = child
                ancestry.append(node)

            # Lines 5–7. Eq. (9) allows independent draws from peer marginals.
            joint = tuple(d.paths[self.rng.choice(len(d.paths), p=d.q)] if d else ()
                          for d in peers)
            path = self.rollout(node.path, joint, self.rng)
            if node.first_rollout is None:
                node.first_rollout = path
            reward = marginal(self.g, path, joint)
            self.t += 1
            for visited in ancestry:  # line 8
                visited.record(reward, self.t, self.gamma)

    def candidate_nodes(self, limit):
        """Section 4.4: rank nodes, then use their original rollout completions."""
        distinct = {}
        for node in sorted(self.nodes[1:], key=lambda item: item.mean, reverse=True):
            distinct.setdefault(node.first_rollout, node)
            if len(distinct) == limit:
                break
        return tuple(distinct.values())


@dataclass(frozen=True)
class Distribution:
    paths: tuple
    q: tuple

    @classmethod
    def uniform(cls, paths):
        return cls(paths, (1 / len(paths),) * len(paths))

    def best(self):
        return self.paths[int(np.argmax(self.q))]


def conditional_values(paths, peers, g):
    """Algorithm 3 line 4, exact sums over the product of peer supports."""
    values = np.zeros(len(paths))
    supports = [zip(d.paths, d.q) if d else [((), 1.0)] for d in peers]
    for items in product(*supports):
        joint = tuple(path for path, _ in items)
        weight = prod(q for _, q in items)
        baseline = g(((), *joint))
        values += weight * np.fromiter(
            (g((path, *joint)) - baseline for path in paths), float, len(paths)
        )
    return values


def update_distribution(current, peers, g, beta, alpha):
    """Algorithm 3 lines 2–7. Take a gradient step from a single snapshot."""
    q = np.asarray(current.q)
    conditional = conditional_values(current.paths, peers, g)
    expected = q @ conditional  # line 3 by total expectation
    log_q = np.log(q)
    entropy = -(q @ log_q)  # Eq. (11), for the local marginal
    gradient = (expected - conditional) / beta + entropy + log_q
    step = alpha
    updated = q * (1 - step * gradient)  # line 5
    # Keep log(q) defined, even when a low beta makes the nominal step too large.
    while np.any(updated <= 0):
        step *= 0.5
        updated = q * (1 - step * gradient)
    return Distribution(current.paths, tuple(updated / updated.sum()))  # line 6


class Robot:
    """Algorithm 1 as a local step; the caller supplies transmit/receive hooks."""

    def __init__(self, tree, *, team_size=1, periods=(2, 4, 8, 16, 32), samples=4, limit=6,
                 beta=0.16, cooling=0.94, beta_min=0.025, alpha=0.08):
        self.tree = tree
        self.other_ids = [sender for sender in range(team_size) if sender != tree.robot_id]
        self.samples, self.limit = samples, limit
        self.beta_start, self.cooling, self.beta_min = beta, cooling, beta_min
        self.alpha, self.beta = alpha, beta
        self.boundaries = set(np.cumsum((0, *periods[:-1])))
        self.budget, self.iteration = sum(periods), 0
        self.current = Distribution.uniform(((),))
        self.origins = {}
        self.peers = {}  # sender -> (message version, distribution)

    def step(self, transmit, receive):
        if self.iteration >= self.budget:
            return False
        if self.iteration in self.boundaries:  # line 3
            nodes = self.tree.candidate_nodes(self.limit)
            self.origins = {node.first_rollout: node.path for node in nodes}
            # At n=0 the empty tree has no candidates. Use the default policy.
            paths = tuple(sorted(self.origins)) or ((),)
            if paths != self.current.paths:
                self.current = Distribution.uniform(paths)
                self.beta = self.beta_start

        # Keep a slot for every peer, including unheard peers with the empty default.
        peers = tuple(self.peers.get(sender, (0, None))[1] for sender in self.other_ids)
        self.tree.grow(peers, self.samples)  # line 5
        self.current = update_distribution(  # line 6
            self.current, peers, self.tree.g, self.beta, self.alpha
        )
        self.iteration += 1
        transmit(self.iteration, self.current)  # line 7
        for sender, version, distribution in receive():  # line 8, Section 4.5
            if sender not in self.peers or version > self.peers[sender][0]:
                self.peers[sender] = (version, distribution)
        self.beta = max(self.beta_min, self.cooling * self.beta)  # line 9
        return True

    def best(self):
        return self.current.best()  # line 10

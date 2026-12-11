"""Silver and Veness (2010), Section 3 and Algorithm 1."""

from dataclasses import dataclass, field
from math import log, sqrt


@dataclass
class Action:
    visits: int = 0
    value: float = 0.0
    observations: dict = field(default_factory=dict)


@dataclass
class History:
    visits: int = 0
    actions: dict = field(default_factory=dict)
    particles: list = field(default_factory=list)


class POMCP:
    """Planner calls only I(rng) and G(state, action, rng) for model samples."""

    def __init__(self, actions, initial, step, rng, *, terminal=None, particles=512,
                 gamma=0.94, epsilon=0.34, c=5.0, rollout_policy=None, prior=None):
        self.actions = tuple(actions)
        if not self.actions or particles < 1 or not 0 < gamma < 1 or not 0 < epsilon <= 1:
            raise ValueError("Need actions, positive particle count, 0 < gamma < 1, 0 < epsilon <= 1")
        self.initial, self.step, self.rng = initial, step, rng
        self.terminal = terminal if terminal is not None else lambda state: False
        self.gamma, self.epsilon, self.c = gamma, epsilon, c
        self.rollout_policy, self.prior = rollout_policy, prior
        self.k = particles
        self.history = ()
        self.root = History()
        self.belief = tuple(self.initial(rng) for _ in range(particles))

    def search(self, simulations):
        """SEARCH. Sample the root state, run PO-UCT, then act greedily by value."""
        if simulations < 2:
            raise ValueError("Use at least two simulations so a fresh root can select an action")
        for _ in range(simulations):
            if self.history:
                state = self.belief[self.rng.integers(self.k)]
            else:
                state = self.initial(self.rng)
            self.simulate(state, self.root, self.history, 0)
        tried = [action for action, edge in self.root.actions.items() if edge.visits]
        if not tried:
            raise RuntimeError("No root action was evaluated")
        return max(tried, key=lambda action: self.root.actions[action].value)

    def simulate(self, state, node, history, depth):
        """SIMULATE. Nodes are indexed by histories, never by hidden states."""
        # B(h) is a bag: repeated samples contribute repeated probability mass.
        node.particles.append(state)
        if self.gamma**depth < self.epsilon or self.terminal(state):
            return 0.0
        if not node.actions:  # First visit: expand this history, then leave the tree.
            for action in self.actions:
                visits, value = self.prior(history, action) if self.prior else (0, 0.0)
                node.actions[action] = Action(visits, value)
            node.visits = sum(edge.visits for edge in node.actions.values())
            return self.rollout(state, history, depth)

        unvisited = [action for action, edge in node.actions.items() if edge.visits == 0]
        if unvisited:
            action = unvisited[self.rng.integers(len(unvisited))]
        else:
            log_n = log(node.visits)
            def ucb(item):
                _, edge = item
                return edge.value + self.c * sqrt(log_n / edge.visits)

            action, _ = max(node.actions.items(), key=ucb)
        edge = node.actions[action]
        successor, observation, reward = self.step(state, action, self.rng)
        if observation not in edge.observations:
            edge.observations[observation] = History()
        child = edge.observations[observation]
        total = reward + self.gamma * self.simulate(
            successor, child, history + ((action, observation),), depth + 1
        )
        node.visits += 1
        edge.visits += 1
        edge.value += (total - edge.value) / edge.visits
        return total

    def rollout(self, state, history, depth):
        """ROLLOUT. The policy sees the simulated history, not the state."""
        if self.gamma**depth < self.epsilon or self.terminal(state):
            return 0.0
        action = (self.rollout_policy(history, self.rng) if self.rollout_policy
                  else self.actions[self.rng.integers(len(self.actions))])
        successor, observation, reward = self.step(state, action, self.rng)
        return reward + self.gamma * self.rollout(
            successor, history + ((action, observation),), depth + 1
        )

    def advance(self, action, observation, *, max_attempts=20_000):
        """Prune to hao. Reuse its particles, then fill by sample rejection (§3.2)."""
        edge = self.root.actions.get(action)
        child = edge.observations.get(observation) if edge else None
        pool = [] if child is None else child.particles
        if len(pool) > self.k:
            indices = self.rng.choice(len(pool), self.k, replace=False)
            pool = [pool[i] for i in indices]
        belief = list(pool)
        reused = len(belief)
        history = self.history + ((action, observation),)
        rejection_budget = max_attempts // 2

        # Ordinary filter: sample s ~ old belief and keep s' only if o' == o.
        for _ in range(rejection_budget):
            if len(belief) == self.k:
                break
            state = self.belief[self.rng.integers(self.k)]
            successor, sampled, _ = self.step(state, action, self.rng)
            if sampled == observation:
                belief.append(successor)
        filtered = len(belief) - reused

        # If prior particles lost support, replay the real history from I.
        for _ in range(max_attempts - rejection_budget):
            if len(belief) == self.k:
                break
            state = self.initial(self.rng)
            for past_action, expected in history:
                if self.terminal(state):
                    break
                state, sampled, _ = self.step(state, past_action, self.rng)
                if sampled != expected:
                    break
            else:
                belief.append(state)
        if len(belief) != self.k:
            raise RuntimeError("Particle filter exhausted its budget for the observed history")

        self.history, self.belief = history, tuple(belief)
        self.root = child if child is not None else History()
        self.root.particles = belief
        return reused, filtered, self.k - reused - filtered

import unittest

import numpy as np

from demo import Grid, explore
from pomcp import Action, History, POMCP


class POMCPTest(unittest.TestCase):
    def test_rollout_cutoff_and_history_policy(self):
        seen = []

        def policy(history, rng):
            seen.append(history)
            return "a"

        planner = POMCP(("a",), lambda rng: 0, lambda s, a, rng: (s + 1, s + 1, 2),
                        np.random.default_rng(0), gamma=0.5, epsilon=0.25, rollout_policy=policy)
        self.assertEqual(planner.rollout(0, (), 0), 2 + 1 + 0.5)
        self.assertEqual(seen, [(), (("a", 1),), (("a", 1), ("a", 2))])

    def test_ucb_and_incremental_mean(self):
        planner = POMCP(("a", "b"), lambda rng: 0, lambda s, a, rng: (1, "o", 3),
                        np.random.default_rng(5), terminal=lambda s: s == 1, c=2)
        node = History(11, {"a": Action(10, 2.0), "b": Action(1, 1.0)})
        result = planner.simulate(0, node, (), 0)
        self.assertEqual(result, 3)
        self.assertEqual(node.visits, 12)
        self.assertEqual((node.actions["b"].visits, node.actions["b"].value), (2, 2.0))
        self.assertEqual(node.actions["b"].observations["o"].particles, [1])
        self.assertEqual(node.particles, [0])

    def test_expansion_and_final_choice_by_value(self):
        rewards = {"costly": -3, "best": -1, "worse": -2}
        planner = POMCP(rewards, lambda rng: 0, lambda s, a, rng: (1, "o", rewards[a]),
                        np.random.default_rng(0), terminal=lambda s: s == 1)
        planner.simulate(0, planner.root, (), 0)
        self.assertEqual(planner.root.visits, 0)
        self.assertEqual(tuple(planner.root.actions), tuple(rewards))
        self.assertTrue(all(not edge.observations for edge in planner.root.actions.values()))
        # Unvisited actions have zero estimates. The returned action must have been tried.
        chosen = planner.search(2)
        tried = [a for a, edge in planner.root.actions.items() if edge.visits]
        self.assertEqual(chosen, max(tried, key=rewards.get))
        self.assertEqual(planner.search(2), "best")

    def test_action_priors_are_used_as_pseudocounts(self):
        planner = POMCP(("a",), lambda rng: 0, lambda s, a, rng: (1, "o", 7),
                        np.random.default_rng(0), terminal=lambda s: s == 1,
                        prior=lambda history, action: (3, 1))
        planner.search(2)
        self.assertEqual(planner.root.visits, 4)
        self.assertEqual(planner.root.actions["a"].value, (3 * 1 + 7) / 4)

    def test_root_samples_initial_then_fixed_belief(self):
        initial_draws = []

        def initial(rng):
            initial_draws.append(0)
            return 0

        planner = POMCP(("a",), initial, lambda s, a, rng: (s + 1, "o", 0),
                        np.random.default_rng(0), particles=4, epsilon=1)
        planner.search(8)
        self.assertEqual(len(initial_draws), 12)
        planner.advance("a", "o")
        self.assertEqual(planner.belief, (1, 1, 1, 1))
        planner.search(8)
        self.assertEqual(len(initial_draws), 12)
        self.assertTrue(all(state == 1 for state in planner.root.particles))

    def test_pruning_keeps_real_observation_subtree_and_duplicates(self):
        planner = POMCP(("a",), lambda rng: 0, lambda s, a, rng: (2, "real", 0),
                        np.random.default_rng(0), particles=4)
        observed = History(9, {"a": Action(9, 2)}, [2, 2, 3, 3])
        planner.root.actions["a"] = Action(9, 2, {"real": observed, "other": History(particles=[4])})
        self.assertEqual(planner.advance("a", "real"), (4, 0, 0))
        self.assertIs(planner.root, observed)
        self.assertEqual(planner.root.actions["a"].visits, 9)
        self.assertEqual(planner.belief, (2, 2, 3, 3))

    def test_rejection_posterior_matches_bayes(self):
        grid = Grid()
        planner = POMCP(grid.actions, grid.initial, grid.step, np.random.default_rng(18),
                        particles=4000)
        # With a uniform prior, a symmetric sensor gives posterior [p, (1-p)/3, ...].
        self.assertEqual(planner.advance("Listen", "A", max_attempts=60_000), (0, 4000, 0))
        expected = [grid.accuracy, *([(1 - grid.accuracy) / 3] * 3)]
        np.testing.assert_allclose(grid.probabilities(planner.belief), expected, atol=0.025)

    def test_tree_branch_posterior_matches_bayes(self):
        grid = Grid()
        planner = POMCP(("Listen",), grid.initial, grid.step, np.random.default_rng(12),
                        particles=1500, epsilon=1)
        planner.search(12_000)
        self.assertEqual(planner.advance("Listen", "A"), (1500, 0, 0))
        expected = [grid.accuracy, *([(1 - grid.accuracy) / 3] * 3)]
        np.testing.assert_allclose(grid.probabilities(planner.belief), expected, atol=0.025)

    def test_replay_recovers_depleted_support_and_failure_is_atomic(self):
        def step(state, action, rng):
            time, hidden = state
            return (time + 1, hidden), (time, hidden), 0

        planner = POMCP(("a",), lambda rng: (0, 1), step, np.random.default_rng(0), particles=3)
        planner.advance("a", (0, 1))
        planner.belief = ((1, 0),) * 3
        self.assertEqual(planner.advance("a", (1, 1), max_attempts=20), (0, 0, 3))
        self.assertEqual(planner.belief, ((2, 1),) * 3)
        root = planner.root
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            planner.advance("a", (2, 2), max_attempts=20)
        self.assertIs(planner.root, root)
        self.assertEqual(len(planner.history), 2)

    def test_demo_reaches_hidden_beacon(self):
        grid = Grid()
        route, target, posterior, events, frame = explore(grid)
        self.assertEqual(route[-1], grid.targets[target])
        self.assertEqual(events[-1][1], "Found")
        self.assertEqual(frame.action, "Listen")
        self.assertEqual(sum(frame.sources), 512)
        self.assertGreater(frame.sources[0], 0)
        self.assertGreater(frame.after[target], frame.before[target])
        np.testing.assert_allclose(posterior.sum(axis=1), 1)
        self.assertEqual(posterior[-1, target], 1)


if __name__ == "__main__":
    unittest.main()

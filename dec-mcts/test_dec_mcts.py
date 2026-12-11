import unittest
from math import log, sqrt

import numpy as np

from dec_mcts import (Distribution, Node, Robot, Tree, conditional_values,
                      duct_child, marginal, update_distribution)
from demo import Grid, explore, plan


def unique(joint):
    return len(set().union(*joint))


def tiny_tree():
    return Tree(lambda path: (1, 2) if not path else (),
                lambda path, peers, rng: path, unique, np.random.default_rng(3), gamma=0.8)


class DecMCTSTest(unittest.TestCase):
    def test_discounted_history_ages_across_other_branches(self):
        node = Node((1,), [])
        node.record(2, 1, 0.8)
        node.record(4, 4, 0.8)
        self.assertAlmostEqual(node.count(7, 0.8), 0.8**6 + 0.8**3)
        self.assertAlmostEqual(node.mean, (2 * 0.8**3 + 4) / (0.8**3 + 1))

    def test_duct_uses_sum_of_child_counts(self):
        first = Node((1,), [], last=4, weight=5, total=5)
        second = Node((2,), [], last=4, weight=1, total=0.1)
        parent = Node((), [], [first, second], last=4, weight=100, total=6)
        cp = 0.38
        self.assertGreater(1 + 2 * cp * sqrt(log(6) / 5), 0.1 + 2 * cp * sqrt(log(6)))
        self.assertLess(1 + 2 * cp * sqrt(log(100) / 5), 0.1 + 2 * cp * sqrt(log(100)))
        self.assertIs(duct_child(parent, 4, 0.8, cp), first)
        self.assertIs(duct_child(parent, 20, 0.8, cp), first)  # log count below zero

    def test_grow_samples_peers_and_revisits_terminal_nodes(self):
        tree = tiny_tree()
        peers = (Distribution(((1,), (2,)), (1.0, 0.0)),)
        tree.grow(peers, 2)
        children = {node.path: node for node in tree.root.children}
        self.assertEqual(children[(1,)].mean, 0)
        self.assertEqual(children[(2,)].mean, 1)
        tree.grow(peers, 6)
        self.assertEqual((len(tree.nodes), tree.t), (3, 8))
        self.assertAlmostEqual(tree.root.weight, sum(0.8**u for u in range(8)))

    def test_support_ranks_internal_nodes_and_keeps_first_completion(self):
        tree = Tree(lambda path: (1,) if len(path) < 2 else (),
                    lambda path, peers, rng: path + (1,) * (2 - len(path)),
                    unique, np.random.default_rng(0))
        tree.grow((), 4)
        nodes = tree.candidate_nodes(6)
        self.assertEqual(len(nodes), 1)  # Both prefixes produced the same full path.
        self.assertEqual(nodes[0].path, (1,))
        self.assertEqual(nodes[0].first_rollout, (1, 1))

    def test_marginal_and_exact_algorithm_3_step(self):
        paths = ((1, 2), (2, 3))
        peers = (Distribution(((1,), (2, 3)), (0.25, 0.75)),
                 Distribution(((2,), (3,)), (0.4, 0.6)))
        self.assertEqual(marginal(unique, paths[0], ((2,),)), 1)
        np.testing.assert_allclose(conditional_values(paths, peers, unique), [0.9, 0.25])
        beta, alpha = 0.25, 0.08
        current = Distribution(paths, (0.4, 0.6))
        entropy = -(0.4 * log(0.4) + 0.6 * log(0.6))
        expected = [0.4 * (1 - alpha * ((0.51 - 0.9) / beta + entropy + log(0.4))),
                    0.6 * (1 - alpha * ((0.51 - 0.25) / beta + entropy + log(0.6)))]
        q = update_distribution(current, peers, unique, beta, alpha).q
        np.testing.assert_allclose(q, np.array(expected) / sum(expected))

    def test_entropy_and_positive_step(self):
        skew = Distribution(((1,), (2,)), (0.9, 0.1))
        updated = update_distribution(skew, (), unique, 0.1, 0.08)
        self.assertGreater(updated.q[1], skew.q[1])
        uniform = Distribution.uniform(((1,), (1, 2, 3)))
        updated = update_distribution(uniform, (), unique, 1e-6, 0.08)
        self.assertTrue(all(p > 0 for p in updated.q))
        self.assertAlmostEqual(sum(updated.q), 1)
        self.assertEqual(updated.best(), (1, 2, 3))

    def test_robot_resets_on_support_change_and_ignores_stale_messages(self):
        robot = Robot(tiny_tree(), team_size=2, periods=(1, 1, 1), samples=2, alpha=0)
        newest = Distribution.uniform(((2,),))
        stale = Distribution.uniform(((1,),))
        sent = []
        transmit = lambda version, q: sent.append((version, q))
        robot.step(transmit, lambda: [(1, 8, newest), (1, 7, stale)])
        self.assertEqual(robot.peers[1], (8, newest))
        self.assertEqual(sent[0][1].paths, ((),))
        self.assertTrue(all(node.mean == 1 for node in robot.tree.nodes))
        robot.step(transmit, lambda: [])
        self.assertEqual(robot.current, Distribution.uniform(((1,), (2,))))
        self.assertAlmostEqual(robot.beta, robot.beta_start * robot.cooling)
        robot.step(transmit, lambda: [])
        self.assertAlmostEqual(robot.beta, robot.beta_start * robot.cooling**2)
        self.assertEqual(robot.peers[1], (8, newest))
        self.assertFalse(robot.step(transmit, lambda: []))

    def test_objective_preserves_robot_identity_before_communication(self):
        def weighted(joint):
            first, second = joint
            return sum(first) + 4 * sum(second)

        tree = Tree(lambda path: (1,) if not path else (),
                    lambda path, peers, rng: path, weighted, np.random.default_rng(0), robot_id=1)
        robot = Robot(tree, team_size=2, periods=(1, 1), samples=1)
        for _ in range(2):
            robot.step(lambda *args: None, lambda: [])
        self.assertEqual(robot.best(), (1,))
        self.assertEqual(tree.root.mean, 4)

    def test_grid_online_and_network_loss(self):
        grid = Grid((".......", "...#...", "......."), 3)
        starts = [0, 6]
        for loss in (0, 1):
            robots = plan(grid, starts, np.random.default_rng(6), loss, periods=(2, 4))
            for start, robot in zip(starts, robots):
                self.assertEqual(bool(robot.peers), loss == 0)
                self.assertEqual(robot.tree.t, 24)
                self.assertAlmostEqual(sum(robot.current.q), 1)
                for path in robot.current.paths:
                    self.assertEqual(len(path), 3)
                    self.assertTrue(all(cell in grid.neighbors[prev]
                                        for prev, cell in zip((start, *path), path)))
        routes, initial, coverage, _, _ = explore(grid, starts, 2, 6, 0.2)
        self.assertTrue(all(len(route) == 3 for route in routes))
        self.assertEqual(grid.seen, grid.observe(routes[0]) | grid.observe(routes[1]))
        self.assertGreater(grid.seen.bit_count(), initial.bit_count())
        self.assertEqual(coverage, sorted(coverage))


if __name__ == "__main__":
    unittest.main()

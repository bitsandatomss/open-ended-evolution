"""Regression tests for the uninterrupted population protocol."""
import json
import unittest

import numpy as np

from oee.assay import additive_rule
from oee.population import blocks, cells, distance, initial_grid, population
from oee.population_search import rank
from oee.rules import Rule


class TestWorld(unittest.TestCase):
    def test_both_seams_and_ring(self):
        grid = np.zeros((12, 12), dtype=np.uint8)
        grid[cells((11, 11), 12)] = [[1, 2], [2, 1]]
        self.assertEqual(blocks(grid), {(11, 11): "1221"})
        self.assertEqual(distance((11, 11), (1, 1), 12), 2)
        for y in (10, 11, 0, 1):
            for x in (10, 11, 0, 1):
                if y in (10, 1) or x in (10, 1):
                    extra = grid.copy()
                    extra[y, x] = 1
                    self.assertEqual(blocks(extra), {})

    def test_founder_identity(self):
        for seed in range(12):
            grid, positions = initial_grid(32, 8, seed)
            self.assertEqual(blocks(grid), dict.fromkeys(positions, "1111"))
            self.assertEqual(np.count_nonzero(grid), 32)

    def test_stable_population_cannot_score_births(self):
        life = Rule.from_bs({3}, {2, 3})
        result = population(life, side=32, founders=2, steps=20, window=5)
        self.assertEqual(result['summary']['branches'], 0)
        self.assertEqual(result['main']['cell_updates'], 20 * 32**2)
        self.assertEqual(result['replays']['rollouts'], 0)
        self.assertTrue(all(s['counts'] == {'1111': 2} for s in result['series']))

    def test_forks_cannot_change_trajectory(self):
        args = dict(side=36, steps=27, window=9, founders=4)
        control = population(additive_rule(), replay_limit=0, **args)
        tested = population(additive_rule(), **args)
        self.assertEqual(control['trajectory_sha256'], tested['trajectory_sha256'])
        self.assertEqual(control['series'], tested['series'])
        self.assertEqual(control['replays']['rollouts'], 0)
        self.assertTrue(control['summary']['truncated'])
        self.assertEqual(rank(control), (-1, -1, -1))
        self.assertFalse(tested['summary']['truncated'])
        self.assertGreater(tested['summary']['rooted_branches'], 0)
        self.assertGreater(tested['replays']['rollouts'], 0)
        self.assertEqual(tested['replays']['cell_updates'], tested['replays']['steps'] * 36**2)
        json.dumps(tested, allow_nan=False)
        for event in tested['events']:
            self.assertNotEqual(event['pos'], event['control'])
            self.assertGreaterEqual(event['supported_sites'], 2)
            self.assertLess(event['t'], event['end'])
            for child in event['children']:
                self.assertGreaterEqual(distance(event['pos'], child['pos'], 36), 2)

    def test_cannot_score_vacuum_or_nonquiescent(self):
        result = population(Rule.from_bs(set(), set()), steps=15)
        self.assertFalse(result['events'])
        self.assertEqual(result['series'][-1]['active'], 0)
        with self.assertRaises(ValueError):
            population(Rule.from_bs({0}, set()))
        with self.assertRaises(ValueError):
            population(additive_rule(), window=0)

    def test_replay_rechecks_transmission_and_rejects_tampering(self):
        from oee.replay import render
        result = population(additive_rule(), side=36, steps=27, window=9)
        self.assertTrue(result['summary']['transmitted_events'])
        self.assertGreaterEqual(result['summary']['faithful_depth'], 1)
        self.assertIn('In-world transmission', render(result))
        result['trajectory_sha256'] = 'invalid'
        with self.assertRaises(ValueError):
            render(result)

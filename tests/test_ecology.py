import unittest
from dataclasses import replace

import numpy as np

from oee.assay import additive_rule
from oee.ecology import metrics
from oee.habitat import Habitat
from oee.population import population
from oee.replay import render


class TestEcology(unittest.TestCase):
    def test_consumption_recovery_and_mass_balance(self):
        h = Habitat(1, 2)
        full = np.ones((4, 4), dtype=np.uint8)
        grid = full.copy()
        stock = h.initial(grid)
        for alive in (True, False, False, True):
            m = {}
            before = stock.copy()
            grid, after = h.advance(grid, full, stock, m)
            np.testing.assert_array_equal(before, stock)
            self.assertEqual(m["stock"], int(stock.sum()) + m["renewed"] - m["spent"])
            self.assertEqual(bool(grid.any()), alive)
            self.assertTrue(np.all((after >= 0) & (after <= 2)))
            stock = after

    def test_periodic_crowding(self):
        grid = np.zeros((8, 8), dtype=np.uint8)
        grid[-1, -1] = grid[0, -1] = 1
        proposal = np.zeros_like(grid)
        proposal[0, 0] = 2
        h = Habitat(capacity=1)
        out, _ = h.advance(grid, proposal, h.initial(grid))
        self.assertEqual(out[0, 0], 0)
        out, _ = replace(h, capacity=2).advance(grid, proposal, h.initial(grid))
        self.assertEqual(out[0, 0], 2)

    def test_unconstrained_equivalence_and_replay(self):
        opts = dict(side=36, steps=18, window=9)
        baseline = population(additive_rule(), **opts)
        abundant = population(additive_rule(), habitat=Habitat(30, 1), **opts)
        for k in ('trajectory_sha256', 'events', 'contrasts', 'competition'):
            self.assertEqual(baseline[k], abundant[k])
        render(abundant)
        abundant['stock_sha256'] = 'tampered'
        with self.assertRaises(ValueError):
            render(abundant)

    def test_patch_transmission_and_fork_isolation(self):
        opts = dict(side=30, founders=12, steps=15, window=1, seed=201,
                    habitat=Habitat(2, 2, patches=True))
        data = population(None, **opts)
        zero = population(None, **opts, replay_limit=0)
        for k in ('trajectory_sha256', 'stock_sha256', 'series'):
            self.assertEqual(data[k], zero[k])
        self.assertTrue(metrics(zero)['truncated'])
        self.assertGreater(metrics(data)['late_transmissions'], 0)
        self.assertGreater(metrics(data)['faithful_depth'], 10)
        self.assertIn('east-contact-v1', render(data))
        with self.assertRaises(ValueError):
            population(additive_rule(), **opts)

    def test_resources_with_actual_denials(self):
        d = population(additive_rule(), side=24, founders=4, steps=20,
                       window=4, habitat=Habitat(2, 3, 4))
        self.assertGreater(metrics(d)['hungry'], 0)
        self.assertGreater(metrics(d)['crowded'], 0)
        for a, b in zip(d['series'], d['series'][1:]):
            self.assertEqual(a['stock'] + b['renewed'] - b['spent'], b['stock'])
        render(d)

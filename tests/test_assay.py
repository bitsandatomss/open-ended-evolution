import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from oee.assay import Assay, additive_rule, key, sample, variants
from oee.evaluation import Evaluator
from oee.lab import check_holdout, discover, load_rule, reachable
from oee.rules import Rule


class TestAssay(unittest.TestCase):
    def test_highlife_first_event_and_live_controls(self):
        rule = load_rule("highlife")
        tile = sample("highlife")
        for limit in (12, 16):
            assay = Assay(limit, 3)
            lineage = assay.lineage(rule, tile)
            self.assertEqual(lineage["depth"], 3)
            for event in lineage["events"]:
                self.assertEqual(event["steps"], 12)
                self.assertEqual(len(event["locations"]), 2)
                self.assertEqual(event["removed_per_arm"], 12)
                self.assertTrue(all(event["checks"].values()))
            side = 5 + 2 * (limit + 2)
            self.assertEqual(assay.budget.cell_updates, 3 * 12 * 7 * side**2)
            self.assertEqual(assay.budget.rollouts, 12)

    def test_no_single_oscillator_or_preexisting_twins(self):
        life = Rule.from_bs({3}, {2, 3})
        tile = sample("block")
        result = Assay().evaluate(life, tile)
        self.assertEqual(result["base"]["depth"], 0)
        self.assertIsNone(result["retention_rate"])
        with self.assertRaises(ValueError):
            Assay().evaluate(life, np.array([[1, 1, 0, 1, 1]], dtype=np.uint8))

    def test_multistate_edit_and_specificity(self):
        tile = sample("block")
        edits = list(variants(tile, 3))
        self.assertEqual(len(edits), 1)
        self.assertNotEqual(key(tile), key(edits[0]))
        self.assertEqual(key(edits[0]), key(np.rot90(edits[0])))
        result = Assay().evaluate(additive_rule(), tile)
        self.assertEqual(result["retention_rate"], 1)
        pair = result["pairs"][0]
        self.assertTrue(all(pair["reference_specific"]))
        for event in pair["mutant"]["events"]:
            self.assertEqual(key(np.array(event["child"], dtype=np.uint8)), key(edits[0]))

    def test_negative_specificity(self):
        tile = sample("block")
        result = Assay().lineage(additive_rule(), tile, forbidden=tile)
        self.assertTrue(result["complete"])
        self.assertFalse(any(e["specific"] for e in result["events"]))

    def test_quiescence_and_early_stop_accounting(self):
        rule = Rule.from_bs({0}, set())
        evaluator = Evaluator()
        self.assertFalse(evaluator.quiescent(rule))
        self.assertEqual(evaluator.budget.steps, 1)
        with self.assertRaises(ValueError):
            Assay().evaluate(rule, sample("block"))
        assay = Assay()
        assay.evaluate(Rule.from_bs(set(), set()), sample("block"))
        self.assertEqual(assay.budget.steps, 1)

    def test_holdout_overlap(self):
        with self.assertRaises(ValueError):
            check_holdout(sample("block"), sample("elbow"), 2)
        check_holdout(sample("block"), sample("large"), 2)

    def test_guided_search_replay(self):
        self.assertEqual(len(reachable(3)), 134)
        assay = Assay(4, 2)
        result = discover(assay, sample("block"), 2, 14, 4, "guided")
        self.assertEqual(assay.budget.evaluations, 14)
        self.assertEqual(len({r["digest"] for r in result["history"]}), 14)
        self.assertIsNotNone(result["history"][-1]["prediction"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            path.write_text(json.dumps(result, allow_nan=False))
            replay = Assay(4, 2).evaluate(load_rule(path), sample("block"))
            self.assertEqual(replay, result["evidence"])

    def test_uninterrupted_census(self):
        from oee.assay import census
        data = census(additive_rule(), sample("block"), steps=6)
        self.assertEqual(data["budget"]["rollouts"], 3)
        self.assertEqual(data["budget"]["steps"], 18)
        self.assertEqual(data["series"]["mixed"][0],
                         dict(step=0, original=1, edited=1, active=8))
        self.assertEqual(data["series"]["original"][0]["edited"], 0)
        self.assertEqual(data["series"]["edited"][0]["original"], 0)
        self.assertEqual(len(data["series"]["mixed"]), 7)

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from oee.benchmark import BenchmarkConfig, run_benchmark
from oee.causality import Budget, CausalConfig, CausalReplicationTester
from oee.controls import run_controls
from oee.engine import Engine
from oee.evaluation import Evaluator, make_seeds
from oee.patterns import pattern_state
from oee.rules import Rule
from oee.search import run_search
from oee.tessellation import square


class TestRulesAndEngine(unittest.TestCase):
    def test_rule_roundtrip(self):
        rule = Rule.from_bs({3, 6}, {2, 3})
        clone = Rule.from_bytes(rule.to_bytes())
        self.assertEqual(rule.digest, clone.digest)
        np.testing.assert_array_equal(rule.table, clone.table)

    def test_orbit_count_equivalence(self):
        tess = square(24, 24)
        count = Rule.from_bs({3, 6}, {2, 3})
        orbit = Rule("orbit", 2, count.expanded_orbit_table(tess), "orbit")
        seed = pattern_state("highlife_replicator", tess)
        config = CausalConfig(horizon=12, max_generations=2)
        a = CausalReplicationTester(Engine(tess, count), config).test_seed(
            seed, Budget()
        )
        b = CausalReplicationTester(Engine(tess, orbit), config).test_seed(
            seed, Budget()
        )
        self.assertEqual(a.depth, 2)
        self.assertEqual(a.depth, b.depth)
        self.assertAlmostEqual(a.score, b.score, places=6)

    def test_quiescent_gate(self):
        ev = Evaluator(track="scratch", shape=24)
        bad = ev.evaluate(Rule.from_bs({0, 3}, {2, 3}))
        self.assertFalse(bad.valid)
        self.assertIn("quiescent", bad.reason)


class TestControls(unittest.TestCase):
    def test_controls_all_pass(self):
        rows = run_controls()
        failed = [r["name"] for r in rows if not r["passed"]]
        self.assertEqual(failed, [])

    def test_highlife_ablation_is_causal(self):
        tess = square(24, 24)
        seed = pattern_state("highlife_replicator", tess)
        result = CausalReplicationTester(
            Engine(tess, Rule.from_bs({3, 6}, {2, 3})),
            CausalConfig(horizon=12, max_generations=2),
        ).test_seed(seed, Budget())
        self.assertGreaterEqual(result.depth, 2)
        gen = result.generations[0]
        self.assertAlmostEqual(gen.causal_effect, 1.0)
        self.assertLess(gen.ablate_presence, 0.5)
        self.assertGreaterEqual(gen.control_presence, 0.75)

    def test_mutation_robustness_controls(self):
        rows = {r["name"]: r for r in run_controls()}
        self.assertEqual(rows["highlife_mutation"]["depth"], 1)
        self.assertGreaterEqual(rows["b1_mutation_robust"]["depth"], 2)
        self.assertTrue(rows["highlife_mutation"]["passed"])
        self.assertTrue(rows["b1_mutation_robust"]["passed"])


class TestSeeds(unittest.TestCase):
    def test_heldout_shifts_positions(self):
        tess = square(32, 32)
        a = make_seeds("compact", tess, seed=0)
        b = make_seeds("compact", tess, seed=101)
        self.assertEqual(len(a), len(b))
        self.assertTrue(any(not np.array_equal(x, y) for x, y in zip(a, b)))
        self.assertEqual(int(a[0].sum()), int(b[0].sum()))


class TestSearch(unittest.TestCase):
    def test_all_methods_smoke(self):
        methods = [
            "uniform",
            "random_walk",
            "hill",
            "evolution",
            "novelty",
            "rl",
            "rl_surrogate",
            "rl_adversarial",
        ]
        for method in methods:
            ev = Evaluator(track="scratch", shape=20)
            result = run_search(
                method, ev, budget_evals=5, seed=0,
                refit_epochs=10, final_epochs=10,
            )
            self.assertEqual(result.method, method)
            self.assertLessEqual(ev.budget.evaluations, 5)
            self.assertGreaterEqual(result.best_score, 0.0)

    def test_refine_retains_positive_control(self):
        ev = Evaluator(track="refine", shape=24)
        result = run_search("hill", ev, budget_evals=4, seed=0)
        self.assertGreaterEqual(result.best_eval.depth, 2)


class TestBenchmarkPipeline(unittest.TestCase):
    def test_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BenchmarkConfig(
                budget=4,
                repeats=1,
                methods=("uniform", "evolution"),
                include_controls=False,
                output_dir=tmp,
                heldout_shape=28,
                heldout_seeds=(101,),
                plots=False,
            )
            payload = run_benchmark(cfg, verbose=False)
            out = Path(payload["output_dir"])
            self.assertTrue((out / "benchmark.json").exists())
            self.assertTrue((out / "REPORT.md").exists())
            data = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data["runs"]), 2)
            self.assertIn("summary", data)
            self.assertTrue(data["runs"][0]["heldout"]["runs"])

    def test_mutation_pass_through(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BenchmarkConfig(
                budget=3,
                repeats=1,
                methods=("uniform",),
                include_controls=False,
                output_dir=tmp,
                heldout_shape=24,
                heldout_seeds=(101,),
                plots=False,
                mutation=1,
            )
            payload = run_benchmark(cfg, verbose=False)
            data = json.loads(
                (Path(payload["output_dir"]) / "benchmark.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(data["config"]["mutation"], 1)
            self.assertIn("sustained lineage must survive", (Path(payload["output_dir"]) / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from core.scenario import DynamicScenario
from solvers.average_solver import SimpleAverageSolver
from solvers.nsga2_quality_first_solver import RestartedNSGA2Solver
from solvers.nsga2_quantity_first_solver import NSGA2Solver
from solvers.nsga2_v2_solver import NSGA2V2Solver
from solvers.priority_solver import PrioritySolver
from utils.config_loader import ConfigLoader


class SolverSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        loader = ConfigLoader("config/scenarios")
        config = loader.load_scenario("baby_sleep")
        cls.scenario = DynamicScenario.from_config(config)

    def _assert_valid_result(self, result):
        self.assertIsInstance(result, dict)
        self.assertIn("solution", result)
        self.assertIn("satisfactions", result)
        self.assertIn("avg_satisfaction", result)
        self.assertIn("min_satisfaction", result)

        self.assertEqual(len(result["solution"]), self.scenario.get_device_count())
        self.assertGreaterEqual(result["avg_satisfaction"], 0.0)
        self.assertLessEqual(result["avg_satisfaction"], 1.0)
        self.assertGreaterEqual(result["min_satisfaction"], 0.0)
        self.assertLessEqual(result["min_satisfaction"], 1.0)

        for uid in self.scenario.get_active_users():
            self.assertIn(uid, result["satisfactions"])

    def _assert_cache_stats_valid(self, result):
        self.assertIn("cache_stats", result)
        cache_stats = result["cache_stats"]
        self.assertIn("cache_calls", cache_stats)
        self.assertIn("cache_hits", cache_stats)
        self.assertIn("cache_misses", cache_stats)
        self.assertIn("cache_hit_rate", cache_stats)
        self.assertIn("estimated_saved_ratio", cache_stats)
        self.assertGreaterEqual(cache_stats["cache_calls"], 0)
        self.assertGreaterEqual(cache_stats["cache_hits"], 0)
        self.assertGreaterEqual(cache_stats["cache_misses"], 0)
        self.assertGreaterEqual(cache_stats["cache_hit_rate"], 0.0)
        self.assertLessEqual(cache_stats["cache_hit_rate"], 1.0)
        self.assertGreaterEqual(cache_stats["estimated_saved_ratio"], 0.0)
        self.assertLessEqual(cache_stats["estimated_saved_ratio"], 1.0)

    def test_all_solvers_smoke(self):
        solvers = [
            SimpleAverageSolver(),
            PrioritySolver(),
            NSGA2Solver(pop_size=12, max_gen=20),
            RestartedNSGA2Solver(pop_size=12, max_gen=20, restarts=2, base_seed=2026),
            NSGA2V2Solver(pop_size=16, max_gen=24, seed_baselines=True),
        ]

        for solver in solvers:
            np.random.seed(2026)
            result = solver.solve(self.scenario)
            self._assert_valid_result(result)
            if isinstance(solver, (NSGA2Solver, RestartedNSGA2Solver, NSGA2V2Solver)):
                self._assert_cache_stats_valid(result)


if __name__ == "__main__":
    unittest.main()

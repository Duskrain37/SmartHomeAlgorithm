import unittest

import numpy as np

from core.scenario import DynamicScenario
from solvers.nsga2_quality_first_solver import RestartedNSGA2Solver
from solvers.nsga2_quantity_first_solver import NSGA2Solver
from solvers.nsga2_v2_solver import NSGA2V2Solver
from utils.config_loader import ConfigLoader


class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        loader = ConfigLoader("config/scenarios")
        config = loader.load_scenario("baby_sleep")
        cls.scenario = DynamicScenario.from_config(config)

    def _solve_with_seed(self, solver, seed=2026):
        np.random.seed(seed)
        return solver.solve(self.scenario)

    def test_seed_reproducibility_nsga2(self):
        solver = NSGA2Solver(pop_size=16, max_gen=24)
        r1 = self._solve_with_seed(solver, 2026)
        r2 = self._solve_with_seed(solver, 2026)
        self.assertAlmostEqual(r1["avg_satisfaction"], r2["avg_satisfaction"], places=10)
        self.assertAlmostEqual(r1["min_satisfaction"], r2["min_satisfaction"], places=10)

    def test_seed_reproducibility_nsga2_v2(self):
        solver = NSGA2V2Solver(pop_size=16, max_gen=24, seed_baselines=True)
        r1 = self._solve_with_seed(solver, 2026)
        r2 = self._solve_with_seed(solver, 2026)
        self.assertAlmostEqual(r1["avg_satisfaction"], r2["avg_satisfaction"], places=10)
        self.assertAlmostEqual(r1["min_satisfaction"], r2["min_satisfaction"], places=10)

    def test_quality_floor_guardrail(self):
        baselines = [
            NSGA2Solver(pop_size=16, max_gen=24),
            RestartedNSGA2Solver(pop_size=16, max_gen=24, restarts=2, base_seed=2026),
            NSGA2V2Solver(pop_size=16, max_gen=24, seed_baselines=True),
        ]
        for solver in baselines:
            result = self._solve_with_seed(solver, 2026)
            self.assertGreaterEqual(result["avg_satisfaction"], 0.85)
            self.assertGreaterEqual(result["min_satisfaction"], 0.70)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from core.device import Device
from core.scenario import DynamicScenario
from core.user import User


class ModelLayerTests(unittest.TestCase):
    def setUp(self):
        self.devices = [
            Device("temperature", 18, 30, unit="°C", priority=1.0),
            Device("light", 0, 100, unit="%", priority=0.8),
        ]
        self.users = [
            User(
                user_id="u1",
                role="adult",
                preferences={"temperature": 24, "light": 40},
                sensitivity=2.0,
                weight=1.0,
                active=True,
            ),
            User(
                user_id="u2",
                role="adult",
                preferences={"temperature": 22, "light": 60},
                sensitivity=2.4,
                weight=1.2,
                active=True,
            ),
        ]
        self.scenario = DynamicScenario(
            scenario_name="test_scenario",
            devices=self.devices,
            users=self.users,
            description="unit test",
        )

    def test_device_clip_value(self):
        d = Device("volume", 0, 100)
        self.assertEqual(d.clip_value(-5), 0)
        self.assertEqual(d.clip_value(150), 100)
        self.assertEqual(d.clip_value(42), 42)

    def test_user_satisfaction_in_bounds(self):
        user = self.users[0]
        device = self.devices[0]
        for val in [18, 21, 24, 27, 30]:
            sat = user.calculate_satisfaction(val, device)
            self.assertGreaterEqual(sat, 0.0)
            self.assertLessEqual(sat, 1.0)

    def test_scenario_solution_vector_dimension(self):
        solution = np.array([23.0, 50.0])
        vec = self.scenario.evaluate_solution_vector(solution)
        self.assertEqual(len(vec), self.scenario.get_user_count())


if __name__ == "__main__":
    unittest.main()

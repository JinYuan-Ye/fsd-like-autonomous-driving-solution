import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsd_carla_bev_apf.planning import APFPlanner, PurePursuitController
from fsd_carla_bev_apf.types import Obstacle


class ApfPlannerTest(unittest.TestCase):
    def test_apf_reaches_toward_goal_and_avoids_center_obstacle(self):
        planner = APFPlanner(step_size=0.8, max_steps=80, influence_radius=6.0, repulsive_gain=20.0)
        path = planner.plan((0.0, 0.0), (20.0, 0.0), [Obstacle(8.0, 0.0, radius=1.5)])

        self.assertGreater(len(path), 5)
        self.assertGreater(path[-1][0], 15.0)
        min_distance = min(math.hypot(x - 8.0, y) for x, y in path)
        self.assertGreater(min_distance, 1.2)

    def test_controller_outputs_bounded_command(self):
        controller = PurePursuitController(target_speed_mps=5.0)
        command = controller.control([(0.0, 0.0), (5.0, 1.0), (10.0, 1.0)], current_speed_mps=2.0)

        self.assertGreaterEqual(command.throttle, 0.0)
        self.assertLessEqual(command.throttle, 0.7)
        self.assertGreaterEqual(command.brake, 0.0)
        self.assertLessEqual(command.brake, 0.8)
        self.assertGreaterEqual(command.steer, -1.0)
        self.assertLessEqual(command.steer, 1.0)


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsd_carla_bev_apf.perception import DepthToBevProjector, DualCameraBevBuilder
from fsd_carla_bev_apf.prediction import TemporalOccupancyPredictor
from fsd_carla_bev_apf.types import CameraFrame


class BevPredictionTest(unittest.TestCase):
    def test_dual_depth_frames_build_fused_bev(self):
        projector = DepthToBevProjector(width=30, height=30, resolution=1.0, origin_x=0.0, origin_y=-15.0, sample_stride=1)
        builder = DualCameraBevBuilder(projector)
        intrinsics = ((10.0, 0.0, 1.0), (0.0, 10.0, 1.0), (0.0, 0.0, 1.0))
        depth = [[0.0, 10.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 0.0]]

        grid = builder.build(
            [
                CameraFrame("left", 3, 3, 0.0, depth, intrinsics),
                CameraFrame("right", 3, 3, 0.0, depth, intrinsics),
            ]
        )

        self.assertGreaterEqual(len(grid.occupied_points()), 2)

    def test_temporal_predictor_estimates_forward_velocity(self):
        predictor = TemporalOccupancyPredictor(history=3, dt=0.1)
        grid_a = DepthToBevProjector(width=20, height=20, resolution=1.0, origin_x=0.0, origin_y=-10.0).project_points([(5, 0)])
        grid_b = DepthToBevProjector(width=20, height=20, resolution=1.0, origin_x=0.0, origin_y=-10.0).project_points([(6, 0)])

        predictor.update(grid_a)
        states = predictor.update(grid_b)

        self.assertTrue(states)
        self.assertGreater(states[0].obstacle.vx, 0.0)


if __name__ == "__main__":
    unittest.main()

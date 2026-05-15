from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from fsd_carla_bev_apf.perception import DualCameraBevBuilder
from fsd_carla_bev_apf.planning import APFPlanner, PurePursuitController
from fsd_carla_bev_apf.prediction import TemporalOccupancyPredictor
from fsd_carla_bev_apf.types import CameraFrame, ControlCommand, Point2D


@dataclass
class PipelineOutput:
    path: list[Point2D]
    command: ControlCommand


class FsdCarlaPipeline:
    """End-to-end prototype pipeline used by the CARLA runner."""

    def __init__(
        self,
        bev_builder: DualCameraBevBuilder,
        predictor: TemporalOccupancyPredictor,
        planner: APFPlanner,
        controller: PurePursuitController,
        local_goal: Point2D = (35.0, 0.0),
    ) -> None:
        self.bev_builder = bev_builder
        self.predictor = predictor
        self.planner = planner
        self.controller = controller
        self.local_goal = local_goal

    def step(self, frames: Sequence[CameraFrame], current_speed_mps: float) -> PipelineOutput:
        bev = self.bev_builder.build(frames)
        motion = self.predictor.update(bev)
        path = self.planner.plan((0.0, 0.0), self.local_goal, motion)
        command = self.controller.control(path, current_speed_mps)
        return PipelineOutput(path=path, command=command)


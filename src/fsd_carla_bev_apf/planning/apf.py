from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

from fsd_carla_bev_apf.types import ControlCommand, MotionState, Obstacle, Point2D


class APFPlanner:
    """Artificial potential field planner for local obstacle avoidance."""

    def __init__(
        self,
        attractive_gain: float = 1.2,
        repulsive_gain: float = 18.0,
        influence_radius: float = 8.0,
        step_size: float = 0.8,
        max_steps: int = 90,
        goal_tolerance: float = 1.0,
    ) -> None:
        self.attractive_gain = attractive_gain
        self.repulsive_gain = repulsive_gain
        self.influence_radius = influence_radius
        self.step_size = step_size
        self.max_steps = max_steps
        self.goal_tolerance = goal_tolerance

    def plan(self, start: Point2D, goal: Point2D, obstacles: Iterable[Obstacle | MotionState]) -> List[Point2D]:
        path = [start]
        position = start
        obstacle_list = [self._normalize_obstacle(item) for item in obstacles]
        for _ in range(self.max_steps):
            force = self._force(position, goal, obstacle_list)
            norm = math.hypot(force[0], force[1])
            if norm < 1e-6:
                break
            position = (
                position[0] + self.step_size * force[0] / norm,
                position[1] + self.step_size * force[1] / norm,
            )
            path.append(position)
            if _distance(position, goal) <= self.goal_tolerance:
                path.append(goal)
                break
        return _smooth_path(path)

    def _force(self, position: Point2D, goal: Point2D, obstacles: Sequence[Obstacle]) -> Point2D:
        fx = self.attractive_gain * (goal[0] - position[0])
        fy = self.attractive_gain * (goal[1] - position[1])
        for obstacle in obstacles:
            ox = obstacle.x + obstacle.vx * 0.5
            oy = obstacle.y + obstacle.vy * 0.5
            dx = position[0] - ox
            dy = position[1] - oy
            distance = max(0.1, math.hypot(dx, dy) - obstacle.radius)
            if distance < self.influence_radius:
                scale = self.repulsive_gain * (1.0 / distance - 1.0 / self.influence_radius) / (distance * distance)
                norm = max(0.1, math.hypot(dx, dy))
                fx += scale * dx / norm
                fy += scale * dy / norm
                tangent = 0.18 * scale
                side = 1.0 if oy >= 0.0 else -1.0
                fx += tangent * (-dy / norm) * side
                fy += tangent * (dx / norm) * side
        return fx, fy

    @staticmethod
    def _normalize_obstacle(item: Obstacle | MotionState) -> Obstacle:
        return item.obstacle if isinstance(item, MotionState) else item


class PurePursuitController:
    """Convert a local path into a CARLA-like throttle/brake/steer command."""

    def __init__(self, wheel_base: float = 2.8, lookahead: float = 4.0, target_speed_mps: float = 5.0) -> None:
        self.wheel_base = wheel_base
        self.lookahead = lookahead
        self.target_speed_mps = target_speed_mps

    def control(self, path: Sequence[Point2D], current_speed_mps: float) -> ControlCommand:
        if len(path) < 2:
            return ControlCommand(throttle=0.0, brake=0.5, steer=0.0)
        target = self._lookahead_point(path)
        alpha = math.atan2(target[1], max(0.1, target[0]))
        steer = math.atan2(2.0 * self.wheel_base * math.sin(alpha), self.lookahead)
        steer = max(-1.0, min(1.0, steer / 0.7))
        speed_error = self.target_speed_mps - current_speed_mps
        throttle = max(0.0, min(0.7, 0.15 * speed_error))
        brake = max(0.0, min(0.8, -0.2 * speed_error))
        return ControlCommand(throttle=throttle, brake=brake, steer=steer)

    def _lookahead_point(self, path: Sequence[Point2D]) -> Point2D:
        for point in path[1:]:
            if math.hypot(point[0], point[1]) >= self.lookahead:
                return point
        return path[-1]


def _distance(a: Point2D, b: Point2D) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _smooth_path(path: Sequence[Point2D]) -> List[Point2D]:
    if len(path) < 3:
        return list(path)
    smoothed = [path[0]]
    for left, center, right in zip(path, path[1:], path[2:]):
        smoothed.append(((left[0] + 2 * center[0] + right[0]) / 4, (left[1] + 2 * center[1] + right[1]) / 4))
    smoothed.append(path[-1])
    return smoothed

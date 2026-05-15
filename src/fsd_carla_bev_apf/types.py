from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Sequence, Tuple

Point2D = Tuple[float, float]


@dataclass(frozen=True)
class CameraFrame:
    """A synchronized RGB camera frame from CARLA or another source."""

    camera_id: str
    width: int
    height: int
    timestamp: float
    data: Any
    intrinsics: Optional[Sequence[Sequence[float]]] = None
    extrinsics: Optional[Sequence[Sequence[float]]] = None


@dataclass
class BevGrid:
    """2D bird's-eye occupancy grid in ego coordinates.

    Coordinates use meters: x is forward, y is left. The grid origin is at
    ``origin_x, origin_y`` in metric space and each cell stores 0.0 to 1.0.
    """

    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    cells: List[List[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.cells:
            self.cells = [[0.0 for _ in range(self.width)] for _ in range(self.height)]

    def metric_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        col = int((y - self.origin_y) / self.resolution)
        row = int((x - self.origin_x) / self.resolution)
        return row, col

    def cell_to_metric(self, row: int, col: int) -> Point2D:
        x = self.origin_x + (row + 0.5) * self.resolution
        y = self.origin_y + (col + 0.5) * self.resolution
        return x, y

    def set_occupied(self, x: float, y: float, value: float = 1.0) -> None:
        row, col = self.metric_to_cell(x, y)
        if 0 <= row < self.height and 0 <= col < self.width:
            self.cells[row][col] = max(self.cells[row][col], max(0.0, min(1.0, value)))

    def occupied_points(self, threshold: float = 0.5) -> List[Point2D]:
        points: List[Point2D] = []
        for row, line in enumerate(self.cells):
            for col, value in enumerate(line):
                if value >= threshold:
                    points.append(self.cell_to_metric(row, col))
        return points

    @classmethod
    def from_points(
        cls,
        points: Iterable[Point2D],
        width: int,
        height: int,
        resolution: float,
        origin_x: float,
        origin_y: float,
    ) -> "BevGrid":
        grid = cls(width=width, height=height, resolution=resolution, origin_x=origin_x, origin_y=origin_y)
        for x, y in points:
            grid.set_occupied(x, y)
        return grid


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    radius: float = 1.0
    vx: float = 0.0
    vy: float = 0.0


@dataclass(frozen=True)
class MotionState:
    obstacle: Obstacle
    confidence: float
    horizon_seconds: float


@dataclass(frozen=True)
class ControlCommand:
    throttle: float
    brake: float
    steer: float


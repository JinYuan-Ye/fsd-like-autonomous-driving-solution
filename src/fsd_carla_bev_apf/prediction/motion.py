from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Sequence, Tuple

from fsd_carla_bev_apf.types import BevGrid, MotionState, Obstacle


class ConvLSTMAdapter:
    """Optional Torch model adapter for learned BEV sequence prediction."""

    def __init__(self, checkpoint: str, device: Optional[str] = None) -> None:
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install torch to run a ConvLSTM checkpoint.") from exc
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(checkpoint, map_location=self.device).eval()

    def predict(self, bev_sequence: Sequence[BevGrid]) -> object:
        tensor = self.torch.tensor([[grid.cells for grid in bev_sequence]], dtype=self.torch.float32, device=self.device)
        with self.torch.no_grad():
            return self.model(tensor)


class TemporalOccupancyPredictor:
    """ConvLSTM-shaped temporal module with a deterministic fallback.

    If no learned model is provided, this estimates obstacle velocity from the
    centroid shift across recent BEV grids. This keeps the CARLA loop usable
    while leaving a clean slot for a trained ConvLSTM model.
    """

    def __init__(self, history: int = 10, dt: float = 0.05, model: Optional[ConvLSTMAdapter] = None) -> None:
        self.history: Deque[BevGrid] = deque(maxlen=max(2, history))
        self.dt = dt
        self.model = model

    def update(self, grid: BevGrid) -> List[MotionState]:
        self.history.append(grid)
        if self.model is not None and len(self.history) == self.history.maxlen:
            self.model.predict(list(self.history))
        return self._fallback_motion()

    def _fallback_motion(self) -> List[MotionState]:
        if not self.history:
            return []
        current = self.history[-1]
        points = current.occupied_points()
        if not points:
            return []
        cx, cy = _centroid(points)
        vx = vy = 0.0
        confidence = 0.45
        if len(self.history) >= 2:
            previous_points = self.history[-2].occupied_points()
            if previous_points:
                px, py = _centroid(previous_points)
                vx = (cx - px) / self.dt
                vy = (cy - py) / self.dt
                confidence = min(0.9, 0.5 + 0.05 * len(self.history))
        radius = _spread_radius(points, (cx, cy))
        return [MotionState(Obstacle(cx, cy, radius=max(0.8, radius), vx=vx, vy=vy), confidence, self.dt)]


class OpticalFlowMotionEstimator:
    """Estimate coarse 2D motion from consecutive image frames.

    Uses OpenCV Farneback flow when available. Without OpenCV it returns a
    simple zero-motion estimate so the project remains importable.
    """

    def __init__(self) -> None:
        try:
            import cv2  # type: ignore
        except ImportError:
            self.cv2 = None
        else:
            self.cv2 = cv2

    def estimate_average_flow(self, previous_gray: object, current_gray: object) -> Tuple[float, float]:
        if self.cv2 is None:
            return 0.0, 0.0
        flow = self.cv2.calcOpticalFlowFarneback(previous_gray, current_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        return float(flow[..., 0].mean()), float(flow[..., 1].mean())


def _centroid(points: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)


def _spread_radius(points: Sequence[Tuple[float, float]], center: Tuple[float, float]) -> float:
    if len(points) <= 1:
        return 0.8
    cx, cy = center
    return max(((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 for x, y in points)


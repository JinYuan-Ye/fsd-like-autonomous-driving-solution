from __future__ import annotations

import math
from typing import Any, Iterable, List, Optional, Sequence

from fsd_carla_bev_apf.types import BevGrid, CameraFrame


class MidasDepthEstimator:
    """Optional MiDaS wrapper.

    The project keeps this backend optional so the repository remains testable
    without downloading model weights. In production, install the ``midas``
    extra and pass real RGB images to ``estimate``.
    """

    def __init__(self, model_type: str = "DPT_Hybrid", device: Optional[str] = None) -> None:
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install the 'midas' extra to enable MiDaS depth estimation.") from exc
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        self.model = torch.hub.load("intel-isl/MiDaS", model_type).to(self.device).eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        self.transform = transforms.dpt_transform if "DPT" in model_type else transforms.small_transform

    def estimate(self, rgb_image: Any) -> Any:
        sample = self.transform(rgb_image).to(self.device)
        with self.torch.no_grad():
            prediction = self.model(sample)
            prediction = self.torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=rgb_image.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        return prediction.cpu().numpy()


class DepthToBevProjector:
    """Project depth samples into a static BEV occupancy grid."""

    def __init__(
        self,
        width: int = 120,
        height: int = 120,
        resolution: float = 0.5,
        origin_x: float = 0.0,
        origin_y: float = -30.0,
        max_depth: float = 60.0,
        sample_stride: int = 8,
        occupancy_threshold: float = 0.05,
    ) -> None:
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.max_depth = max_depth
        self.sample_stride = max(1, sample_stride)
        self.occupancy_threshold = occupancy_threshold

    def empty_grid(self) -> BevGrid:
        return BevGrid(self.width, self.height, self.resolution, self.origin_x, self.origin_y)

    def project_depth(self, depth: Sequence[Sequence[float]], intrinsics: Sequence[Sequence[float]]) -> BevGrid:
        grid = self.empty_grid()
        fy = float(intrinsics[1][1])
        fx = float(intrinsics[0][0])
        cx = float(intrinsics[0][2])
        cy = float(intrinsics[1][2])
        if fx == 0.0 or fy == 0.0:
            raise ValueError("Camera intrinsics must contain non-zero focal lengths.")

        for v in range(0, len(depth), self.sample_stride):
            row = depth[v]
            for u in range(0, len(row), self.sample_stride):
                z = float(row[u])
                if self.occupancy_threshold < z <= self.max_depth:
                    lateral = (u - cx) * z / fx
                    forward = z
                    grid.set_occupied(forward, -lateral)
        return grid

    def project_points(self, points: Iterable[tuple[float, float]]) -> BevGrid:
        return BevGrid.from_points(points, self.width, self.height, self.resolution, self.origin_x, self.origin_y)


class DualCameraBevBuilder:
    """Build a fused BEV grid from two camera streams.

    ``depth_estimator`` may be a MiDaS backend, a test double, or ``None``. If
    frames already carry depth-like 2D data, pass it as ``CameraFrame.data``.
    """

    def __init__(self, projector: DepthToBevProjector, depth_estimator: Optional[Any] = None) -> None:
        self.projector = projector
        self.depth_estimator = depth_estimator

    def build(self, frames: Sequence[CameraFrame]) -> BevGrid:
        if len(frames) != 2:
            raise ValueError("DualCameraBevBuilder expects exactly two synchronized frames.")
        fused = self.projector.empty_grid()
        for frame in frames:
            if frame.intrinsics is None:
                raise ValueError(f"Frame {frame.camera_id} is missing camera intrinsics.")
            depth = self._depth_from_frame(frame)
            grid = self.projector.project_depth(depth, frame.intrinsics)
            self._merge(fused, grid)
        return fused

    def _depth_from_frame(self, frame: CameraFrame) -> Sequence[Sequence[float]]:
        if self.depth_estimator is not None:
            return self.depth_estimator.estimate(frame.data)
        if self._looks_like_depth(frame.data):
            return frame.data
        raise RuntimeError("No depth estimator configured and frame data is not a 2D depth map.")

    @staticmethod
    def _looks_like_depth(data: Any) -> bool:
        return isinstance(data, Sequence) and bool(data) and isinstance(data[0], Sequence)

    @staticmethod
    def _merge(target: BevGrid, source: BevGrid) -> None:
        for row in range(target.height):
            for col in range(target.width):
                target.cells[row][col] = max(target.cells[row][col], source.cells[row][col])


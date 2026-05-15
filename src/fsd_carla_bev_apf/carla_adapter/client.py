from __future__ import annotations

import glob
import math
import os
import queue
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from fsd_carla_bev_apf.pipeline import FsdCarlaPipeline
from fsd_carla_bev_apf.types import CameraFrame, ControlCommand


def add_carla_python_api(carla_root: str) -> None:
    """Add a source checkout or release build of CARLA to ``sys.path``."""

    api = os.path.join(os.path.abspath(carla_root), "PythonAPI")
    candidates = [api, os.path.join(api, "carla")]
    candidates.extend(glob.glob(os.path.join(api, "carla", "dist", "carla-*.egg")))
    for path in candidates:
        if os.path.exists(path) and path not in sys.path:
            sys.path.insert(0, path)


@dataclass(frozen=True)
class CameraSpec:
    name: str
    x: float
    y: float
    z: float
    pitch: float
    yaw: float
    roll: float = 0.0
    width: int = 640
    height: int = 360
    fov: float = 90.0


class CarlaFsdRunner:
    """CARLA synchronous runner for the FSD-style pipeline."""

    def __init__(
        self,
        pipeline: FsdCarlaPipeline,
        host: str = "127.0.0.1",
        port: int = 2000,
        timeout: float = 5.0,
        fixed_delta_seconds: float = 0.05,
        carla_root: Optional[str] = None,
    ) -> None:
        if carla_root:
            add_carla_python_api(carla_root)
        try:
            import carla  # type: ignore
        except ImportError as exc:
            raise RuntimeError("CARLA PythonAPI is not importable. Pass --carla-root or install the carla package.") from exc
        self.carla = carla
        self.pipeline = pipeline
        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)
        self.world = self.client.get_world()
        self.fixed_delta_seconds = fixed_delta_seconds
        self.sensors: List[object] = []
        self.vehicle = None

    def run(self, max_ticks: int = 200) -> None:
        original_settings = self.world.get_settings()
        sensor_queue: "queue.Queue[tuple[str, object]]" = queue.Queue()
        try:
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = self.fixed_delta_seconds
            self.world.apply_settings(settings)
            self.vehicle = self._spawn_vehicle()
            self.sensors = self._spawn_dual_cameras(self.vehicle, sensor_queue)

            for _ in range(max_ticks):
                self.world.tick()
                frames = self._collect_frames(sensor_queue, len(self.sensors))
                if len(frames) != 2:
                    continue
                speed = _vehicle_speed_mps(self.vehicle)
                output = self.pipeline.step(frames, speed)
                self.vehicle.apply_control(_to_carla_control(self.carla, output.command))
        finally:
            for sensor in self.sensors:
                sensor.destroy()
            if self.vehicle is not None:
                self.vehicle.destroy()
            self.world.apply_settings(original_settings)

    def _spawn_vehicle(self) -> object:
        blueprints = self.world.get_blueprint_library().filter("vehicle.*")
        if not blueprints:
            raise RuntimeError("No vehicle blueprints available in the CARLA world.")
        spawn_points = self.world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError("No spawn points available in the CARLA map.")
        return self.world.try_spawn_actor(blueprints[0], spawn_points[0])

    def _spawn_dual_cameras(self, vehicle: object, sensor_queue: "queue.Queue[tuple[str, object]]") -> List[object]:
        specs = [
            CameraSpec("left", x=1.6, y=-0.35, z=1.6, pitch=-5.0, yaw=0.0),
            CameraSpec("right", x=1.6, y=0.35, z=1.6, pitch=-5.0, yaw=0.0),
        ]
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        sensors = []
        for spec in specs:
            bp.set_attribute("image_size_x", str(spec.width))
            bp.set_attribute("image_size_y", str(spec.height))
            bp.set_attribute("fov", str(spec.fov))
            transform = self.carla.Transform(
                self.carla.Location(x=spec.x, y=spec.y, z=spec.z),
                self.carla.Rotation(pitch=spec.pitch, yaw=spec.yaw, roll=spec.roll),
            )
            sensor = self.world.spawn_actor(bp, transform, attach_to=vehicle)
            sensor.listen(lambda data, name=spec.name: sensor_queue.put((name, data)))
            sensors.append(sensor)
        return sensors

    def _collect_frames(self, sensor_queue: "queue.Queue[tuple[str, object]]", expected: int) -> List[CameraFrame]:
        raw: Dict[str, object] = {}
        for _ in range(expected):
            try:
                name, data = sensor_queue.get(True, 1.0)
            except queue.Empty:
                break
            raw[name] = data
        frames = []
        for name, data in raw.items():
            width = int(getattr(data, "width"))
            height = int(getattr(data, "height"))
            frames.append(
                CameraFrame(
                    camera_id=name,
                    width=width,
                    height=height,
                    timestamp=float(getattr(data, "timestamp", 0.0)),
                    data=_carla_image_to_rgb(data),
                    intrinsics=_intrinsics(width, height, 90.0),
                )
            )
        return frames


def _intrinsics(width: int, height: int, fov_degrees: float) -> Sequence[Sequence[float]]:
    focal = width / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    return ((focal, 0.0, width / 2.0), (0.0, focal, height / 2.0), (0.0, 0.0, 1.0))


def _carla_image_to_rgb(image: object) -> object:
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install the 'vision' extra to convert CARLA camera images.") from exc
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))
    return array[:, :, :3][:, :, ::-1]


def _vehicle_speed_mps(vehicle: object) -> float:
    velocity = vehicle.get_velocity()
    return math.sqrt(velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z)


def _to_carla_control(carla: object, command: ControlCommand) -> object:
    return carla.VehicleControl(throttle=command.throttle, brake=command.brake, steer=command.steer)


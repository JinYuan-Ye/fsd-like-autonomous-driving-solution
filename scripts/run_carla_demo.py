from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fsd_carla_bev_apf.carla_adapter import CarlaFsdRunner
from fsd_carla_bev_apf.perception.bev import DepthToBevProjector, DualCameraBevBuilder, MidasDepthEstimator
from fsd_carla_bev_apf.pipeline import FsdCarlaPipeline
from fsd_carla_bev_apf.planning import APFPlanner, PurePursuitController
from fsd_carla_bev_apf.prediction.motion import ConvLSTMAdapter, TemporalOccupancyPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FSD-style BEV/APF prototype against a CARLA server.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    parser.add_argument("--carla-root", default=None, help="Path to a CARLA source checkout or release directory.")
    parser.add_argument("--max-ticks", type=int, default=None)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = _load_config(str(config_path))
    pipeline = _build_pipeline(config)
    carla_config = config["carla"]
    runner = CarlaFsdRunner(
        pipeline=pipeline,
        host=carla_config["host"],
        port=int(carla_config["port"]),
        timeout=float(carla_config["timeout"]),
        fixed_delta_seconds=float(carla_config["fixed_delta_seconds"]),
        carla_root=args.carla_root or _resolve_optional_path(carla_config.get("carla_root"), config_path.parent),
    )
    runner.run(max_ticks=args.max_ticks or int(carla_config["max_ticks"]))


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_optional_path(path: str | None, base_dir: Path) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return str(candidate.resolve())


def _build_pipeline(config: dict) -> FsdCarlaPipeline:
    bev_cfg = config["bev"]
    projector = DepthToBevProjector(**bev_cfg)
    depth_estimator = None
    if config.get("depth", {}).get("backend") == "midas":
        depth_estimator = MidasDepthEstimator(config["depth"].get("midas_model", "DPT_Hybrid"))
    bev_builder = DualCameraBevBuilder(projector=projector, depth_estimator=depth_estimator)

    pred_cfg = config["prediction"]
    model = None
    checkpoint = pred_cfg.get("convlstm_checkpoint")
    if checkpoint:
        model = ConvLSTMAdapter(os.path.abspath(checkpoint))
    predictor = TemporalOccupancyPredictor(history=int(pred_cfg["history"]), dt=float(pred_cfg["dt"]), model=model)

    plan_cfg = config["planning"]
    planner = APFPlanner(
        attractive_gain=float(plan_cfg["attractive_gain"]),
        repulsive_gain=float(plan_cfg["repulsive_gain"]),
        influence_radius=float(plan_cfg["influence_radius"]),
        step_size=float(plan_cfg["step_size"]),
        max_steps=int(plan_cfg["max_steps"]),
    )
    controller = PurePursuitController(
        lookahead=float(config["control"]["lookahead"]),
        target_speed_mps=float(config["control"]["target_speed_mps"]),
    )
    return FsdCarlaPipeline(
        bev_builder=bev_builder,
        predictor=predictor,
        planner=planner,
        controller=controller,
        local_goal=(float(plan_cfg["local_goal_x"]), float(plan_cfg["local_goal_y"])),
    )


if __name__ == "__main__":
    main()

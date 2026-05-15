# FSD-CARLA BEV APF Prototype

这是一个按“类 FSD 自动驾驶原型系统”实际验证路线整理的可复用项目，目标是在 CARLA 中接入双路视觉流，完成：

1. 基于 MiDaS 深度估计的 BEV 占用栅格生成与投影。
2. 基于 ConvLSTM 接口和光流/时序 fallback 的运动状态预测。
3. 基于人工势场法 APF 的实时避障轨迹规划。
4. 面向 CARLA PythonAPI 的同步仿真运行适配。

当前仓库不会内置 CARLA、MiDaS 权重或 ConvLSTM 权重。核心算法可以做轻量测试；真实仿真时再安装对应依赖并启动 CARLA 服务。

## Repository Layout

```text
fsd-carla-bev-apf/
  configs/default.json                    # CARLA、BEV、预测、规划参数
  scripts/run_carla_demo.py               # CARLA 运行入口
  src/fsd_carla_bev_apf/
    perception/bev.py                     # MiDaS 深度接口、深度到 BEV 投影、双摄融合
    prediction/motion.py                  # ConvLSTM 适配器、时序运动预测、光流估计
    planning/apf.py                       # APF 规划与 pure pursuit 控制
    carla_adapter/client.py               # CARLA PythonAPI 同步模式适配
    pipeline.py                           # 端到端流水线
  tests/                                  # 不依赖 CARLA 的轻量单元测试
```

## Setup

轻量测试只需要 Python 3.9+：

```bash
cd fsd-carla-bev-apf
python -m unittest discover -s tests
```

真实视觉和 CARLA 运行建议使用虚拟环境安装：

```bash
pip install -e ".[vision,midas,carla]"
```

如果使用本工作区中的 CARLA 源码目录，可通过 `--carla-root ../carla` 指定。注意 GitHub 源码目录本身通常不含已编译的 `carla` Python 扩展；真实运行需要先构建 PythonAPI，或使用 CARLA release/`pip install carla`。

## Run With CARLA

先启动 CARLA 服务端，然后运行：

```bash
python scripts/run_carla_demo.py --config configs/default.json --carla-root ../carla --max-ticks 200
```

运行器会：

1. 进入 synchronous mode。
2. 生成一辆 ego vehicle。
3. 在车体前方挂载左右两个 RGB 摄像头。
4. 对同步图像做 MiDaS 深度估计并投影到 BEV。
5. 用时序模块估计动态障碍物运动状态。
6. 用 APF 生成局部路径并转换为 throttle/brake/steer。
7. 退出时销毁车辆、传感器并恢复原始世界设置。

## ConvLSTM Checkpoint

`prediction.convlstm_checkpoint` 支持 TorchScript 模型路径。模型输入按 `[batch, time, height, width]` 的 BEV 占用序列传入。没有 checkpoint 时，系统会使用确定性 fallback：根据连续 BEV 栅格的占用质心变化估计速度，便于先完成闭环适配。

## Notes

- `DepthToBevProjector` 的坐标约定为 ego 坐标：`x` 向前、`y` 向左，单位米。
- 当前 CARLA 入口使用 RGB camera + MiDaS。若要直接使用 CARLA depth camera，可复用 `DualCameraBevBuilder`，把深度图作为 `CameraFrame.data` 传入即可。
- 这个项目按 GitHub 仓库结构组织，可以直接 `git init`、提交并推送到远程仓库。

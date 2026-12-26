# VisualNav 本机环境

本项目使用 **CARLA 0.9.16** 做仿真。后续任务默认沿用以下设置，无需再次向用户询问已记录的路径和环境名。

| 用途 | Conda 环境 | 工作位置 |
| --- | --- | --- |
| 仿真、CARLA Python API、传感器采集 | `carla` | `/home/czl/simulators/CARLA_0.9.16` |
| 模型训练、数据统计、校准、离线回放 | `nomad_train` | 仓库的 `train/` 目录 |

从仓库根目录运行以下命令即可检查环境。非交互式终端可直接用 `conda run`。

```bash
source config/carla.env
cat "$CARLA_ROOT/VERSION"
conda run -n "$CARLA_CONDA_ENV" python -c 'import carla; print(carla.__file__)'
(cd train && conda run -n nomad_train python train.py --help)
```

- 服务端入口为 `$CARLA_ROOT/CarlaUE4.sh`，Python 示例在 `$CARLA_ROOT/PythonAPI/examples/`。仅检查导入或离线回放时无需启动服务端。
- 记忆分支使用 [memory_train.py](train/vint_train/training/memory_train.py) 训练，CARLA 接入和离线回放见 [carla_memory.py](train/examples/carla_memory.py)。
- 通用训练逻辑与仿真平台解耦。CARLA 数据导出格式尚未确定，涉及格式、坐标转换或其他未明确的需求时先向用户确认。

# SR-NoMaD 第五章 · 目标引导的多尺度时空特征记忆

入口都在 `visualnav/train` 下执行。已有 SR-NoMaD 提供候选分数、选中的 256 维条件和扩散网络。记忆分支只修正选中目标的动作条件，单独保存权重。原模型、校准文件、选择器和控制器可以继续使用。

| 要做的事 | 入口 |
|---|---|
| 用现有轨迹训练 | [memory_train.py](vint_train/training/memory_train.py) 的命令行或 `train_memory` |
| 从一组四帧观测读取记忆 | [memory_policy.py](vint_train/models/memory_policy.py) 的 `encode_window` 和 `apply_memory` |
| 接入在线循环 | [route_memory.py](vint_train/inference/route_memory.py) 的 `observe` 和 `refine` |
| 对指定目标回放八个航点 | [carla_memory.py](examples/carla_memory.py) |
| 核对网络与消融定义 | [spatiotemporal_memory.py](vint_train/models/nomad/spatiotemporal_memory.py) |

## 1. 先检查环境

沿用本地 NoMaD 的 PyTorch、torchvision、EfficientNet 和 `diffusion_policy`。无需启动仿真器。仓库内的 `diffusion_policy` 是 Git 子模块引用，空目录无法导入 U-Net。若该包还没有安装，将对应源码仓库的根目录加入 `PYTHONPATH`。本次 CPU 验证使用 Python 3.10、torch 2.5.1、torchvision 0.20.1、efficientnet-pytorch 0.7.1、diffusers 0.11.1、huggingface-hub 0.25.2 和仓库指向的 diffusion_policy 提交 `5ba07ac6661db573af695b419a7947ecb704690f`。训练和回放还用到 numpy、Pillow、PyYAML、einops、tqdm 和 lmdb。

```bash
cd visualnav/train
python -c 'from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D'
python -m vint_train.training.memory_train --help
```

## 2. 加载第四章模型

优先使用包含 `inference_config` 和 EMA 的完整检查点。也可传 `--config /path/to/resolved_config.yaml` 配合纯模型权重。完整检查点默认加载 EMA，使用原始训练权重时给训练和回放都加 `--raw`。只读取可信来源的检查点和轨迹 pickle。

- 模型需要 `nomad_vint`、EfficientNet-B0、三帧历史、256 维条件、6×64 的查询式空间瓶颈和目标关系头。请使用训练时保存的空间离散化参数及目标关系标签定义。
- 使用原模型的 `action_stats`、`action_scale_m`、`action_time_step_s`、`observation_stride`。不要用未填充训练统计量的模板配置。权重文件缺训练参数时，命令行支持 `--min-action-distance`、`--max-action-distance`、`--max-goal-distance` 和 `--goal-mask-prob`。
- 记忆权重绑定基线张量 SHA-256 和模型配置。选错基线或尺度会报错。M0 直接省略记忆权重。

## 3. 独立训练

下面的路径为示例。每条轨迹是一个文件夹，内含从 0 连续编号的 RGB JPG 和 `traj_data.pkl`。后者含平面米制坐标 `position[T,2]` 及逆时针弧度 `yaw[T]`，局部 x 向前、y 向左。CARLA 导出时应完成坐标转换。训练和验证的 `traj_names.txt` 每行写一条相对数据根目录的轨迹路径。两个清单须按路线分开，测试城镇不参与选轮次。每个清单目录要能写入原数据加载器的索引及图像缓存。

```bash
python -m vint_train.training.memory_train \
  --base /data/sr_nomad/checkpoint_latest.pth \
  --data-root /data/carla/trajectories \
  --train-split /data/carla/splits/train \
  --val-split /data/carla/splits/validation \
  --output logs/memory/M7_seed0 \
  --variant M7 --device cuda --epochs 1 --seed 0 \
  --lr 1e-4 --batch-size 4 --accumulation-steps 4
```

建议先跑一轮检查梯度。每次使用新输出目录。`metrics.jsonl` 记录有效样本数、跳过窗口数、动作损失、空槽平均权重、修正量与原条件的范数比、每轮前两次有效更新的梯度范数。`latest.pt` 保存最近一次有更新的分支，有有效验证样本时再按最低验证动作损失保存 `best.pt`。两个文件都是分支权重，不包含优化器续训状态。

第一轮冻结全部原模型并保持 eval 模式。有效正例满足原动作距离严格上下界、目标未掩蔽、至少一个历史槽有效。训练时目标来自同一示范轨迹，在线时由第四章选择器决定。设累积窗口内共 B 个样本，其中 m 个有效。每个有效样本先对八步二维噪声预测误差取均值，窗口内求和后除以 `m + 0.01 B`。m 为 0 跳过更新。第一步只有零初始化输出映射收到有效梯度，之后应检查 `readout` 和 `score` 梯度。不要在 U-Net 前向外层加 `torch.no_grad()`。

若服务器已有 DataLoader，可直接传给训练函数，省去目录转换。

```python
import torch
from vint_train.models.memory_policy import load_baseline
from vint_train.models.nomad.spatiotemporal_memory import SpatioTemporalMemory
from vint_train.training.memory_train import train_memory

base = load_baseline(checkpoint_path, device="cuda")
torch.manual_seed(0)
memory = SpatioTemporalMemory("M7")
reports = train_memory(base, memory, train_loader, validation_loader=val_loader,
                       output_dir="logs/memory/server_M7", epochs=1, accumulation_steps=4)
```

每个 CPU batch 沿用 `(obs, goal, actions, distance, goal_pos, dataset_id, action_mask)`。用 `action_mask` 标识示范方向一致、满足原距离条件的正例。obs 为从旧到新的 `[B,12,H,W]`，goal 为 `[B,3,H,W]`，均为已裁剪缩放至训练尺寸、取值 [0,1] 的 RGB。actions 为 `[B,8,2]` 的局部航点坐标，已经除以 `action_scale_m`。训练函数内部负责 ImageNet 归一化、差分和增量归一化。

可追加第八项 `valid_past[B,3]`，按 `[t-3,t-2,t-1]` 标记真实历史，填充帧设为 False。原全局分支继续用原先的有限值填充。第九项 `goal_mask[B]` 中 1 表示掩蔽，显式提供会覆盖随机掩蔽。默认使用完整历史，验证默认保留目标。

## 4. CARLA 选点后接入

每条路线各建一次缓存。相机只在第四章实际取帧的时刻调用一次 `observe`，即使该次拒绝选点也要记录观测。传入的 `frame_id` 默认使用抽帧前的导出序号。若使用 CARLA 原始 tick 编号，将 `frame_id_step` 显式设为相邻两次模型输入之间的 tick 数。此参数只检测断点，不负责抽帧。一个输入间隔应与检查点的实际采样时间一致。

```python
from vint_train.inference.route_memory import RouteMemory
from vint_train.inference.rgb_policy import sample_conditioned_actions
from vint_train.models.memory_policy import load_baseline, load_memory

base = load_baseline(checkpoint_path, device="cuda")
memory = load_memory(memory_path, base)  # M0 传 None
stream = RouteMemory(base, memory, frame_id_step=ticks_per_input)

# 每收到一帧已按原规则抽取的 RGB，调用一次。重复、倒序帧返回 False。
fresh = stream.observe(rgb, episode_id=episode_id, frame_id=frame_id)

# 继续原来的定位、候选筛选、到达判断和拒绝处理。
# 只有同一帧已经选中目标且需要生成动作时，才使用下面的分支。
if fresh and choice["status"] == "selected" and not reached:
    i = nodes.index(choice["selected_subgoal"])
    update = stream.refine(scores["condition"][i:i+1], goal_image=goals[i:i+1])
    actions_m = sample_conditioned_actions(
        base, update["condition"], base._model_config, num_samples=num_samples
    )[0]
    waypoint = actions_m[0, waypoint_index]
```

以上代码中的 `scores`、`nodes`、`choice`、`reached` 由原决策循环产生。保留原本的轨迹条数、采用哪条轨迹和控制航点索引。RGB 为 `[1,3,H,W]`，goals 按 nodes 排列。若已有当前帧与选中目标的联合编码，可以把 `goal_image` 换为 `goal_token` 直接传 `[1,256]`。无目标模式直接使用原有掩蔽策略，停车、拒绝或到达时跳过采样。

要复用同一份视觉特征，可在 `stream.ready` 后用 `stream.score(goals, temperature)` 计算原始分数和目标 token。温度沿用原校准值。额外候选直接再次调用 score，不能再次 observe。将各组返回值按候选顺序拼接后传给示例的 `after_selection`。在同一决策周期内完成打分与修正，再接收下一帧。批量大小改变可能造成浮点末位差异，需逐位复用服务器原分数时沿用上面的接法。

每个缓存只保留四帧的全局 token 和目标无关的局部网格，以及当前 RGB 和空间查询。切换子目标不清缓存。更换 episode 或检测到跳帧会自动清空，传送、同编号重置和录制断点要在新帧到来前调用 `stream.reset()`。拒绝时的停车与异常处理仍交给原控制流程。

## 5. 配对回放与对照

```bash
python -m examples.carla_memory \
  --base /data/sr_nomad/checkpoint_latest.pth \
  --memory logs/memory/M7_seed0/best.pt \
  --frames t_minus_3.jpg t_minus_2.jpg t_minus_1.jpg t.jpg \
  --goal selected.jpg --num-samples 1 --seed 7
```

输入为实际抽样的四帧和同一个已选目标。命令打印第一条采样的米制航点。配对回放保持采样条数和种子一致，初始噪声及每次 DDPM 更新均使用同一随机流。

| 组别 | 使用方式 | 改变的部分 |
|---|---|---|
| M0 | 回放时省略 `--memory` | 第四章完整基线 |
| M1 | 训练时 `--variant M1` | 仅新增分支用当前帧替代三帧历史 |
| M2 | `--variant M2` | 仅粗层，双投影 |
| M3 | `--variant M3` | 仅细层，双投影 |
| M4 | `--variant M4` | 新分支查询只用当前空间特征 |
| M5 | `--variant M5` | 打分的当前参照与差异均置零 |
| M6 | `--variant M6` | 保持空槽权重，剩余权重在有效来源间均分 |
| M7 | `--variant M7` | 完整双尺度历史、目标查询、当前参照和自适应选择 |

训练各组时固定基线、种子、数据划分和训练预算。也可在同一个 M7 检查点上加回放参数 `--remove-age 1` 删除最近历史，`--remove-age 1 2 3` 关闭全部历史，`--ages 1 2 3` 反转帧龄分配，`--uniform` 等权读取，或 `--repeat-current` 重复当前帧。这些操作用于干预已训练模型，与分别训练的消融组分开记录。

离线 Python 接口还可固定全局条件和当前空间查询，调用 `apply_memory(memory, encoded, history=donor)` 仅替换历史网格，或传 `query_goal_token=other["goal_token"]` 仅修改记忆查询。encoded、donor、other 均来自 `encode_window`。返回的 `weights[B,6,7]` 依次为不更新、最近帧细与粗、次近帧细与粗、最远帧细与粗。训练和推理都按帧、按尺度单独做四头注意力，再对七个来源归一化。96×96 输入下，B0 的 reduction_4 为 112×6×6，reduction_6 为 1280×3×3。M7 新增 173,161 个可训练参数。

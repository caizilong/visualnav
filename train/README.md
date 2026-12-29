# 模型训练

按[安装说明](../README.md#安装)配置环境后，在 `train/` 目录执行以下命令。YAML 中的相对路径也从这里解析。启用 `use_wandb` 时使用本机登录的 W&B 账号，可通过 `WANDB_ENTITY` 选择团队。

## 轨迹和划分

原生轨迹按目录存放，每条轨迹包含从 `0.jpg` 开始连续编号的 RGB 图像和 `traj_data.pkl`。其中 `position` 和 `yaw` 分别为每帧的平面位置和朝向。配置的 `data_folder` 指向数据集根目录，`train` 和 `test` 分别指向含有 `traj_names.txt` 的划分目录，每行一个轨迹目录名。航点间距由 [data_config.yaml](vint_train/data/data_config.yaml) 中的 `metric_waypoint_spacing` 指定。

## 用原生 go_stanford 轨迹训练

在 `train/` 下执行。两条命令分别训练 NoMaD 基线和带空间瓶颈的 NoMaD，均使用 [nomad.yaml](config/nomad.yaml) 中 `go_stanford` 的完整划分和顶层训练参数。

```bash
python train.py -c config/nomad.yaml --dataset go_stanford --spatial-bottleneck-mode off
python train.py -c config/nomad.yaml --dataset go_stanford --spatial-bottleneck-mode bottleneck
```

`--dataset` 只加载指定数据集。空间分支按该数据集的航点间距还原米制坐标，仅用训练轨迹拟合径向分箱和访问分布先验。运行目录保存 `resolved_config.yaml`、`metrics.jsonl` 和 `checkpoint_latest.pth`，开启空间分支后还会保存 `trajectory_region_statistics.json`。验证使用原有的 `test` 划分，空间指标对应随机目标掩码。

## 用导出的仿真轨迹训练

使用[鱼眼 v2 配置](config/sr_nomad_fisheye_v2.yaml)训练 SR-NoMaD。数据集需单独准备，默认位置为 `../datasets/simulation/sr_nomad_fisheye_v2/`。每条原始轨迹在 `trajectories/` 下，包含逐帧 JPG、`traj_data.pkl` 和 `metadata.json`。训练使用 `manifest.json` 中的连续段和数据划分，动作和空间统计分别读取 `action_stats.json` 与 `trajectory_region_statistics.json`。

如果数据放在其他位置，请同步修改配置中 `simulation` 下的路径。v2 默认开启转向采样，需要清单目录下与训练关系数据匹配的 `relations/train_turns.npz`。没有该索引时可将 `training_turn_sampling.enabled` 设为 `false`，沿用正负样本分层采样。

```bash
python train.py -c config/sr_nomad_fisheye_v2.yaml
```

在 [鱼眼 v2 配置](config/sr_nomad_fisheye_v2.yaml) 中，`len_traj_pred` 维持 8 步（2 秒），`spatial_bottleneck.visitation_horizon_steps` 单独指定 16 步（4 秒）。空间标签用同一分区连续段内、相对当前后轴的米制位置计算，只参与损失和离线统计。推理仍用历史和当前观测与允许的目标图。记忆分支沿用原来的动作索引和 7 项数据接口。

4 秒监督要求动作有效、未来 16 步完整且至少有一个非静止点。目标可见时还要求目标偏移至少为 16 步，遮蔽目标时无需这一条件。片段尾部只有 8～15 步的观测仍可用于动作训练。空间损失按实际有效样本计数归一化。统计文件的 `visitation_prior` 给出随机抽取目标和遮蔽后的每轮期望样本数，完整轨迹窗口总数见 `eligible_windows`。

仅在训练区拟合空间统计。新格式为 schema 3，检查空间时长、动作时长、目标采样范围和遮蔽概率。省略新键时使用原有动作标签和 schema 2 统计。仿真评价的 `eval_sampling_batches` 设为 `-1` 可对每批中的全部动作有效样本计算 ADE、FDE 和横向误差，设为 `1` 只抽查首批。空间指标中的 `cross_entropy_gain_over_train_prior` 为相同样本上训练先验交叉熵减去模型交叉熵。

新鱼眼数据由清单顶层的 `image_preprocessing: fisheye_letterbox_v1` 启用[等比缩放](vint_train/data/image_preprocessing.py)。640×480 原图按 180° 等距投影的有效圆重新置黑四角，整幅缩至 96×72，再上下各补 12 行黑色像素。动作观测、R/D 目标图、记忆历史帧和部署端均使用同一处理方式，保留三个 RGB 通道。没有该字段的旧清单和旧权重沿用原始裁剪及缩放方式。

预处理版本写入模型配置、数据指纹与 FP32 图像缓存。R/D 训练会复用同一划分的动作图像缓存。后续训练记忆分支时，若 `--data-root` 与原训练所用图像目录相同，且 `--train-split`、`--val-split` 分别指向同一次仿真训练生成的缓存划分目录，也可复用缓存。各划分目录包含 `traj_names.txt`，默认位于清单所在目录的 `.nomad_cache/<数据指纹>/<划分名>/`。

## 仿真训练中断后继续

`simulation_scratch` 支持在一个 epoch 内续训。鱼眼 v2 配置的 `recovery_every: 4000` 表示每完成 4,000 个梯度累积窗口，原子替换当前运行目录里的 `recovery_window.pt`。每个 epoch 重新计数。默认一个窗口包含 4 个动作微批，联合训练时同步读取 4 个 R/D 微批。最后不足 4 个微批时也算一个窗口。AMP 跳过更新和无监督窗口照常计数。设为 `0` 可只保留原有的整轮检查点。

在 `train/` 下使用与原训练相同的配置和消融选项，将示例路径换成实际运行目录。两条命令按需要选择一条。

```bash
# 从已保存窗口的下一个微批继续
python train.py -c config/sr_nomad_fisheye_v2.yaml --resume logs/RUN/recovery_window.pt
# 从完整 epoch 的下一轮开始
python train.py -c config/sr_nomad_fisheye_v2.yaml --resume logs/RUN/checkpoint_latest.pth
```

如果两种文件都存在，选择进度较新的文件。整轮保存后，之前的窗口文件仍会保留。恢复会创建新的运行目录，旧日志保持原样。新目录的 `steps.jsonl` 只记录恢复后执行的窗口，`metrics.jsonl` 汇总整轮。最后一个窗口之后中断时，恢复会完成学习率调度和验证。

快照包含模型、EMA、优化器、学习率调度、AMP、随机数状态和本轮累计指标。恢复时根据原始种子重建动作与 R/D 采样顺序，已保存的窗口不会再次反向传播。保持数据、模型、训练计划、批大小、累积步数、加载进程数、软硬件环境和 GPU 排列一致。保存间隔可调整。只加载可信来源的检查点。不同硬件或非确定性算子可能造成数值差异。

### 第一阶段专用入口

[第一阶段脚本](vint_train/training/v2_stage1.py)仅用于固定版本的鱼眼 v2 数据。A0、A4、B3 使用 10 轮的学习率计划，预热 1 轮，第 3 轮验证结束即停止。每轮验证 Town04 固定的 512 个动作窗口，B3 还验证 256 个完整决策组。第 3 轮增加全部 42,620 个动作窗口和 B3 的 134,856 对 R/D 候选。

新环境需要将同版本数据放在默认目录，包含 `reports/export_audit.json`、两份训练统计和转向采样索引。以下命令只准备验证索引和图像缓存。已有匹配的本机缓存和索引时可跳过。

```bash
python -m vint_train.training.v2_prep validate
python -m vint_train.training.v2_prep cache
python -m vint_train.training.v2_fixed_eval
```

恢复时需要 CUDA 和 `nvidia-smi`。保留已中断运行的完整目录，包括 `steps.jsonl`、已完成轮次的编号检查点、指标和验证文件。一次只选一个模型，并将示例路径换成该模型最近的完整快照。轮内使用 `recovery_window.pt`，整轮使用 `checkpoint_latest.pth` 或同轮的编号文件。

```bash
python -m vint_train.training.v2_stage1 --models A4 --resume logs/RUN/A4/recovery_window.pt
```

每个窗口含一个批次，默认每 4,000 个窗口保存一次。可用 `--recovery-every` 改变间隔。恢复会把截至快照的日志和验证历史复制到新目录 `logs/v2_stage1/resumed/<时间戳>/A4/`，也可用 `--resume-root` 指定新的父目录。用 `python -m vint_train.training.v2_stage1_audit --root <恢复父目录> --models A4` 审计恢复结果。

若新版整轮快照已保存但验证未完成，脚本先补验证。第 3 轮只补验证，已完成的第一阶段会拒绝重启。旧版快照缺少训练统计且验证中断时，需选择此前的轮内快照或已完成验证的整轮快照。

在 `train/` 下可用 `CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -p 'test_*resume.py'` 运行通用恢复测试，用 `CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -p 'test_v2_stage1.py'` 运行第一阶段测试。两组测试均无需正式数据或权重。

## 训练选项与校准

目标关系训练需要可达性标签，启用距离监督还需要经过验证的最短路径。原生 `go_stanford` 缺少这些信息。记忆分支依赖已经训练好的空间瓶颈和目标关系联合模型。

在 [nomad.yaml](config/nomad.yaml) 中设置两个独立的开关。

```yaml
spatial_bottleneck:
  enabled: false
goal_relation:
  enabled: false
```

默认两个模块都关闭，使用原 NoMaD 训练数据和参数。未指定 `--dataset` 时，打开任一模块或传入消融选项会应用 `simulation_training` 参数，读取同一份鱼眼 v2 清单。16 步空间监督和转向采样配置只对仿真训练生效。传入 `--ablation baseline --spatial-bottleneck-mode off` 可用同一份轨迹训练 NoMaD 对照组。

`--spatial-bottleneck-mode` 和 `--ablation` 分别覆盖对应模块的 YAML 选择。可用 `python train.py --help` 查看消融选项。数据准备和校准命令的参数可在 `train/` 下查看。

```bash
python -m vint_train.data.prepare_sim_data --help
python -m vint_train.data.prepare_trajectory_regions --help
python -m vint_train.training.calibrate_goal_relation --help
```

已有扩展 checkpoint 的配置、训练状态和校准文件含旧模块名。使用新入口前需迁移元数据，并用对应模型重新校准。若要精确续训旧实验，请使用保存该 checkpoint 时的代码版本。外部 ROS 2 节点若订阅停止或状态信号，请同步更新话题名，见[部署说明](../deployment/README.md)。

## 动作适配、联合微调与记忆训练

[动作适配](vint_train/training/adapt_actions.py)使用新轨迹更新扩散 U-Net。[联合微调](vint_train/training/finetune_joint.py)从适配后的权重继续训练，并复用原始目标关系数据。[记忆训练](vint_train/training/memory_train.py)需要完整的 SR-NoMaD 权重，训练期间冻结基础模型。

联合微调时用 `--base` 指定动作适配检查点，用 `--output` 指定新运行目录。动作轨迹默认从原联合训练清单的数据根目录读取，也可用 `--data-root` 指定。加载时会校验源数据指纹和训练划分，避免把其他数据集的标签用于当前实验。

```bash
python -m vint_train.training.adapt_actions --help
python -m vint_train.training.finetune_joint --help
python -m vint_train.training.memory_train --help
```

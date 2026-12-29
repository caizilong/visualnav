# VisualNav

VisualNav 基于 [GNM、ViNT 和 NoMaD](https://github.com/robodhruv/visualnav-transformer)，提供视觉导航模型的训练、推理和 ROS 2 部署代码。SR-NoMaD 在 NoMaD 上增加空间瓶颈、目标可达性与路径距离预测，并支持单独训练时空记忆分支。

| 目录 | 用途 |
| --- | --- |
| [train/config](train/config) | 模型和训练参数 |
| [train/vint_train/data](train/vint_train/data) | 轨迹读取、图像预处理、采样与训练集统计 |
| [train/vint_train/models](train/vint_train/models) | GNM、ViNT、NoMaD 和扩展模块 |
| [train/vint_train/training](train/vint_train/training) | 训练、微调、断点恢复与目标关系校准 |
| [train/vint_train/inference](train/vint_train/inference) | RGB 推理、子目标选择与路线记忆 |
| [deployment](deployment) | ROS 2 导航、探索和控制节点 |

## 安装

在仓库根目录执行。NoMaD 使用外部 [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 的一维 U-Net。首次使用时下载对应版本。

```bash
git clone https://github.com/real-stanford/diffusion_policy.git
git -C diffusion_policy checkout 5ba07ac6661db573af695b419a7947ecb704690f
conda env create -f train/train_environment.yml
conda activate nomad_train
python -m pip install --no-deps -e train/
```

每次打开新的终端后，在仓库根目录激活训练环境并加入外部依赖路径。

```bash
conda activate nomad_train
export PYTHONPATH="$PWD/diffusion_policy${PYTHONPATH:+:$PYTHONPATH}"
cd train
python train.py --help
```

## 训练与部署

- [训练说明](train/README.md)介绍如何配置本地轨迹、训练 NoMaD 和 SR-NoMaD，以及使用已有权重微调和校准。
- [部署说明](deployment/README.md)介绍 ROS 2 Humble 环境、模型加载、话题与控制器。

数据集、划分清单、模型权重和日志均在本地管理。[断点恢复测试](train/tests/)可以在没有正式数据和权重的环境中执行。运行训练前请核对配置中的数据路径。部署时需单独提供匹配的模型权重和地图。

## 来源与许可

原项目由 Berkeley AI Research 的 Dhruv Shah、Ajay Sridhar、Nitish Dashora、Catherine Glossop、Kyle Stachowicz、Arjun Bhorkar、Kevin Black、Noriaki Hirose 和 Sergey Levine 等贡献。原始论文和引用信息见[项目主页](https://general-navigation-models.github.io)和[上游引用说明](https://github.com/robodhruv/visualnav-transformer#citing)。代码沿用 [MIT 许可证](LICENSE)。

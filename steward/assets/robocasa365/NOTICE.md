# RoboCasa365 场景资产

Steward 从 [RoboCasa365](https://github.com/robocasa/robocasa/tree/8471065f52d088a0070d310c0d6ed599d099089e) 冻结了四个厨房回合。RoboCasa 的发布说明标注其资产与数据集采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。场景包含 RoboCasa 团队提供的场景部件与 Objaverse 物件，以及 NVIDIA 和 LightWheel 发布的厨房设备与物件。[`sources.json`](sources.json) 将每份资源映射回原发布包路径。[NVIDIA Kitchen MJCF 发布与许可](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF)

机器人本体网格来自 [robosuite](https://github.com/ARISE-Initiative/robosuite/tree/5ce6643f3092639d08f7b0f90ed1c6a84f50552c) 的资产目录。原仓库的许可证随包提供。

Steward 展开并转换了 MJCF 引用，保存初态、控制参数和传感器绑定，并按内容哈希重命名与去重网格和贴图。资源文件保留原字节。验证用录像、推理权重和原版安装目录单独保管。

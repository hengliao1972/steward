# 1214 机器人资产准备与复核

本目录只含离线安装器、校验清单和测试代码。已有 Ascend NPU 工作区访问权限时，直接从该工作区校验或复制资产即可。离线环境也可使用私有资产包。清单锁定 Ascend NPU 本轮编译器引用的两个入口及其依赖。安装器不访问网络，不改服务、环境变量或已有模型。

## 在 Ascend NPU 原地核验或复制到独立目录

在补丁所在仓库的根目录操作，使用装有 MuJoCo 的 Python 环境。本次核验版本为 Python 3.11 和 MuJoCo 4.1.0。将 `SOURCE_WORKSPACE` 设为本轮部署目录，将 `R2S_WORKSPACE` 设为新的服务工作区。下列示例把新工作区放在用户目录。

```bash
ROBOTS=real2sim_npu/stage1_builder/robots
SOURCE_WORKSPACE=/path/to/real2scene_npu/workspace
export R2S_WORKSPACE="$HOME/real2sim_1214/workspace"
python "$ROBOTS/prepare.py" --check --workspace "$SOURCE_WORKSPACE"
python "$ROBOTS/prepare.py" --source-workspace "$SOURCE_WORKSPACE" --workspace "$R2S_WORKSPACE"
python "$ROBOTS/prepare.py" --check --workspace "$R2S_WORKSPACE"
```

如直接复用原工作区，仅执行第一条 `--check` 命令。源目录选包含 `agentic_real2sim/` 和 `assets/` 的 `workspace`。本轮部署的 `cleanroom/robots/` 仅含指向它的链接。清单中的 71 个文件均在实际目录下。复制只读清单中的源文件，目标必须在源目录之外。

## 离线使用私有包

```bash
export R2S_WORKSPACE="$HOME/real2sim_1214/workspace"
ROBOTS=real2sim_npu/stage1_builder/robots
BUNDLE="$HOME/real2sim_1214/private_robots"
(
    umask 077
    mkdir -p "$HOME/real2sim_1214"
    unzip -n /path/to/1214-robots-private.zip -d "$HOME/real2sim_1214"
)
(cd "$BUNDLE" && sha256sum --check SHA256SUMS)
python "$ROBOTS/prepare.py" --source "$BUNDLE" --workspace "$R2S_WORKSPACE"
python "$ROBOTS/prepare.py" --check --workspace "$R2S_WORKSPACE"
```

- 省略 `--workspace` 时使用 `R2S_WORKSPACE`。`--source` 指向含有 `workspace/` 的私有包目录。脚本在复制之前检查来源及已有目标的 71 份文件，遇到哈希冲突、路径中包含软链接或非普通文件时退出。不会覆盖已有模型。新文件仅当前用户可读写。既有无关文件不作清理。
- `--check` 只检查已有工作区。缺少 MuJoCo 时可另加 `--hash-only` 校验文件完整性，该模式跳过模型加载及物理步进。
- 完整安装输出中的 `verified` 应为 71，空工作区的 `installed` 为 71，重复安装为 0。默认还会加载两个模型，检查下表中的结构，执行一次前向计算和一步模拟。该检查不评估本体识别、场景生成或操控表现。
- 独立测试可运行 `python "$ROBOTS/smoke.py" --source-workspace "$SOURCE_WORKSPACE"` 或 `python "$ROBOTS/smoke.py" --source "$BUNDLE"`。它在临时目录验证空目录只读检查、全量安装、重复安装、哈希异常、冲突保留、缺失文件修复和路径软链接拦截。

## 资产范围

| 相对 `R2S_WORKSPACE` 的入口 | 关节 | 执行器 | 几何体 | 网格 |
| --- | ---: | ---: | ---: | ---: |
| `agentic_real2sim/assets/robot/franka_emika_panda/panda.xml` | 9 | 8 | 81 | 67 |
| `assets/robots/agilex_piper/piper.xml` | 8 | 8 | 20 | 0 |

双 Piper 在编译阶段两次装配同一份单臂 XML。包中只含一个 Piper 入口。该资产集合不包含 G1。

Panda 的 67 份网格和 LICENSE 与本机 MuJoCo Menagerie 提交 `c78175e250ba36b0c131b8886bdce64eb77bb22a` 对应文件逐字节一致。部署用的 Panda XML 和 README 与该提交有差别。更换为上游默认 XML 会导致校验失败。私有快照保留部署版 XML、README 和 Apache-2.0 LICENSE。Piper 部署目录内没有独立的许可声明，私有资产包未随代码补丁分发。资产来源与逐文件散列见私有包的 `PROVENANCE.json`。

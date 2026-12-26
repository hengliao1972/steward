# 装配参考夹具

[English](README.md) | 中文

[合入 #73 后的 Steward 默认值](https://github.com/hengliao1972/steward/pull/73)和 [Doro 本体控制](https://github.com/hengliao1972/steward/pull/71)共同确定 `upstream-defaults.json` 的参考数据。该文件记录两种机器人模型、运行时与紧固默认值、餐边柜几何、螺钉驱动调用轨迹、默认分支 AST 指纹，以及 Harness 工具和相机。视觉资源路径以 `steward/assets` 为基准。跨 CPU 架构比较 Cobot 胶囊体四元数时，允许的绝对误差为一个机器精度单位。

其中三项默认分支指纹采用 V0 参考提交 `f574966895ca24dd1ff0c43309281e5f427a4639`。在 `steward/src/steward/` 下，`ego/providers/geometric_masks.py` 和 `ego/runtime.py` 支持固定底座机器人的桌面感知，运行时与 `net.py` 共同设置机器人指令超时时间。复现快照时，仅这三项使用该提交中的文件。

将 `STEWARD_REFERENCE_REF` 设为已确认的上游 Git 引用。从仓库根目录执行以下命令，需要 Python 3.11、NumPy、pytest 和 Node.js。

```sh
mkdir -p steward/var/upstream-reference
git archive "${STEWARD_REFERENCE_REF:?choose an upstream Git ref}" steward/src \
  steward/dsh/packages/dsh-tool-ego/src steward/dsh/packages/dsh-ego-runtime-client/src \
  | tar -x -C steward/var/upstream-reference
PYTHONPATH=steward/src python steward/tests/fixtures/generate_upstream_defaults.py \
  steward/var/upstream-reference
```

只有上述手动生成步骤需要上游历史，测试不会调用它。重新生成的期望值必须独立审查，不能靠更新参考让实现回归通过。生成器从导出的上游树读取参考实现，执行其构造函数和驱动例程，并使用与测试相同的观察过程及 AST 投影。AST 指纹使用 Python 的 AST 表示，并忽略 Python 3.12 引入的空类型参数列表。本参考由 Python 3.11 生成和验证。

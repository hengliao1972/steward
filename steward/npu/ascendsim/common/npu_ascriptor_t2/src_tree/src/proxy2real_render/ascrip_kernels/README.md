# 白模渲染阶段

`stage01_*` 至 `stage09_*` 按计算顺序排列。每个目录的 `dsl.py` 定义当前合批链路的阶段代码，`reference.py` 提供用于数值回归的 PyTorch 实现。根目录的 `reference.py` 串联参考流程，`layout.py` 保存 DSL 与调用端共用的缓冲布局。几何和材质常量在合批视图间共用，设备结果按视图分区。

| 阶段 | 目录 | PyTorch reference | 设备结果 |
|---|---|---|---|
| ① 顶点变换 | [stage01_vertex_transform](stage01_vertex_transform/) | `transform_vertices` | 按原顶点编号排列的 FP32 相机坐标 |
| ② Chunk 剔除 | [stage02_chunk_cull](stage02_chunk_cull/) | `cull_chunks` | 压紧后的可见 chunk 列表和范围 |
| ③ 裁剪投影 | [stage03_clip_project](stage03_clip_project/) | `clip_project` | 屏幕坐标、Z、面积、包围盒及原面 ID |
| ④ 行跨度 | [stage04_row_spans](stage04_row_spans/) | `build_entries` | 每条 entry 的 slot、首行和最多四行的跨度 |
| ⑤ 图块分桶 | [stage05_tile_binning](stage05_tile_binning/) | `bin_tiles`、`pack_packets` | 按图块行的 entry 索引、8×8 图块的 packet 区间及几何与跨度 |
| ⑥ 图块光栅 | [stage06_tile_raster](stage06_tile_raster/) | `raster_tiles` | 逐行排列的深度位和原三角形编号 |
| ⑦ 着色属性 | [stage07_shade_prepare](stage07_shade_prepare/) | `prepare_shading` | 基色、光照、三点 UV、纹理元数据与检查状态 |
| ⑧ LOD | [stage08_texture_lod](stage08_texture_lod/) | `texture_lod` | 相邻 mip 描述、插值系数及 wrap/clamp 后的 UV |
| ⑨ 纹理采样 | [stage09_texture_sample](stage09_texture_sample/) | `sample_mode1` | MODE1 RGB8 和采样检查状态 |

①保留实体到世界、世界到相机两次 FP32 点积舍入。②按 64 面的包围球测试近平面和侧面，跨实体的 chunk 保留。③按 chunk 连续搬入面索引到 UB，再读取相机坐标裁近平面并三角化。一个三角形可生成两个保留同一原面 ID 的 slot。④按像素中心生成四行一组的保守跨度。

⑤的建索引、计数、扫描和打包在同一个 DSL 文件中。建索引按图块行组织 entry。计数和打包共用该索引，经扫描分配连续 packet 区间。每个 packet 包含一块 8×8 图块的八条行跨度。打包用每图块一个游标定位包号和包内 lane，在 UB 暂存同一图块的最多四个连续 packet 后成批写回。用图块局部 Y 判断行归属，先过滤空跨度，再计算 X 区间并写入包内字段。⑥采用透视深度 `1 / (w0/z0 + w1/z1 + w2/z2)`。每条跨度用 8 位掩码筛出覆盖区间内的像素，图块内用一个 64 位键按深度位、三角形编号的顺序取最小值。背景深度位为 `0x7f800000`，背景编号为 `0x7fffffff`。

⑦用像素中心、右邻和下邻射线准备 MODE1 着色属性，并检查射线分母。Cubemap 的三个方向共用中心射线选出的面。⑧提供 LOD 设备函数，由⑨的 `robocasa_batch_lod_sample` 融合算子调用。两阶段共用一个 64 像素块，通过 UB 传递两级 mip 的采样参数。双线性采样后先量化 albedo，再乘光照并量化成 RGB8。

SAPIEN 的 T2 路径共用①–⑥。`SapienBatchShade` 融合⑦–⑨，从⑥的设备缓冲读取原三角形编号和 FP32 深度位。SAPIEN 2.2 通过 UV 密度和深度选 mip，对四个子像素做三线性采样并加入自发光。SAPIEN 3 通过三角形平面上的 UV 有限差分选 mip，按像素中心采样。贴图输入在线性 RGB 中存储，采样完成后由融合 kernel 做显示伽马、面法线光照和 RGB8 量化。

融合算子按 64 像素批量读入三角形编号和深度。同一三角形覆盖整块且只使用材质色时，块内广播面法线和线性颜色。SAPIEN 2 在整块同一三角形、基准 mip 和纹素窗口能装入 UB 时，批量搬入窗口并做四点向量双线性采样。其余像素使用通用采样，安全范围内的贴图地址使用 32 位索引。RGB 量化和交错写回按块执行。

RoboTwin 2.0 的 RTfast 路径复用②–⑥。①使用同一套实体顶点变换，在设备上保留世界坐标，并按 RTfast 的舍入顺序计算相机坐标。③按相机启用逐面背面剔除豁免。⑥复用图块遍历和深度归约，按 RTfast 的 FP32 次序先取顶点深度的倒数，再乘重心权重。⑦–⑨由 `RoboTwinBatchShade` 融合执行，在世界坐标重建像素位置和面法线，以深度和 UV 密度选择最近的 mip。按归档方向重复寻址，四点双线性采样后做显示伽马和光照，按 2×2 样本的浮点颜色平均，最后写 RGB8。⑥的原始深度和三角形编号仍按完整采样分辨率保存。

RoboTwin 顶点变换在 UB 内向量生成位姿地址，按坐标平面合批计算 FP32 点积残差。每个向量核把一个顶点块变换到世界坐标一次，再写各相机的坐标平面。图块光栅成批搬运四个 packet。八条跨度按图块行排列时，向量比较深度并更新获胜的像素，深度相同时按三角形编号处理。重叠行按跨度归约。深度位按原始整数写回。

RoboTwin 着色把每路相机的块分配给全部向量核。整块同一无贴图三角形或背景时，复用该视图已量化的 RGB。常规路径复用相邻同三角形的法线、材质和投影参数，小 mip 缓存在 UB。三通道一起执行显示伽马和光照，四个样本按原顺序累加后量化。

CALVIN 的 T2 路径复用①–⑥。`CalvinBatchShade` 根据逐相机远平面过滤⑥的深度和三角形编号，同时完成⑦–⑨。着色通过相机平面的中心、右邻和下邻射线计算 UV 差分，按纹理尺寸选 mip，沿 V 方向翻转后使用重复寻址三线性采样。逐帧实体颜色随相机输入一同上传。连续像素命中同一三角形时复用几何、UV 和实体颜色，重复访问同一级 mip 时复用尺寸及偏移。算子用面法线光照计算最终 RGB8，并写出裁剪后的深度和三角形编号。

## MuJoCo T4 的可选 GL8 覆盖规则

阶段③在 Ascriptor 导出时通过 [coverage.py](stage03_clip_project/coverage.py) 和 [viewport.inc](stage03_clip_project/viewport.inc) 加入 AscendC 视口裁剪。基础 DSL 仍生成原来的投影与搬运逻辑。扩展校验编译器输出的 SHA-256，避免统一缓冲区地址或变量布局变化后错误写入。更换编译器或调整投影 DSL 时先复核布局再更新校验值。仅运行 Ascriptor 的单个 kernel 编译命令不会带上此扩展，需使用下方工程导出命令。

`exempt_views` 低三位仍为相机剔除豁免，第 8 位启用 GL8，第 9 位请求小分组。GL8 将越界三角形裁到视口四边，按逆深度平面修正顶点量化误差，保留原三角形编号。普通分组含 16 个 chunk，每组最多 2048 个 slot。`counts[group, 1]` 为 1 表示启用，0 表示未启用，−1 表示超限。超限时调用端丢弃本次输出，重新检查显存预算，以每组 3 个 chunk 重试一次。该上限按每个 chunk 64 个面、近平面裁剪最多 2 个三角形、每个三角形经视口裁剪最多拆成 5 个计算，共 1920 个 slot。用已分配的空闲设备和编译好的 vendor 设置 `STEWARD_GL8_TEST_VENDOR`，可运行 `steward/npu/tests/test_gl8_projection.py` 的投影溢出用例。

## 从固定快照重建

在 `steward/npu/ascendsim/common/npu_ascriptor_t2/src_tree` 目录执行。Python 3.11 标准库即可重建基础工程，不要求 Git 历史、Ascriptor 或 NPU。已安装 `proxy2real-render` 时可以省略 PYTHONPATH 设置。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python3.11 -m proxy2real_render.ascrip_kernels.project --check
work=$(mktemp -d)
python3.11 -m proxy2real_render.ascrip_kernels.project --output "$work/project"
diff -qr src/proxy2real_render/custom_op/project "$work/project"
```

`--check` 核对 DSL、生成器、原始投影头文件、GL8 模板及工程文件清单，还要求仓库中的 GL8 头文件与重新生成的内容逐字节一致。`--output` 从 [未加 GL8 的阶段③头文件](stage03_clip_project/base_vec.h) 生成投影代码，使用锁定的其他阶段导出和手写 PBR 源码，完成校验后才发布到新目录。快照来自 Ascriptor 0.6.0.dev0 的 8222cd1 版本，SHA-256 由 [coverage.py](stage03_clip_project/coverage.py) 校验。其他阶段使用已导出的 AscendC，不会重新编译 Python DSL。

只修改 GL8 的 `coverage.py`、`viewport.inc` 或 `custom_op/project` 里的四份手写 `sapien_batch_pbr_shade*` 源文件时，给 `--output` 增加 `--refresh-extensions`。该选项只放行这些输入及投影头文件的变化。审查差异后更新仓库工程中的投影头文件和 `ascriptor_export.json`，再执行 `--check`。其他 DSL 或编译器变更需要走完整导出。

## 从 DSL 重新导出

使用安装了 Ascriptor 0.6.0.dev0、修订号 `8222cd1` 的开发环境，在同一目录执行。导出器检查版本号、命令行修订号、可用的安装来源提交以及原始投影头文件。缺少安装来源记录时，修订号由调用者提供。

```bash
export PYTHONPATH="$PWD/src:$PWD/.runtime/ascriptor-8222cd1/site"
export_dir=$(mktemp -d)
python3.11 -m proxy2real_render.ascrip_kernels.export_ascendc \
  --ascriptor-revision 8222cd1 --output "$export_dir/project"
diff -qr src/proxy2real_render/custom_op/project "$export_dir/project"
```

完整导出编译 21 个 DSL 算子，加入 GL8 扩展，并从仓库工程复制手写 PBR 的注册、分块、入口和向量核四份源文件。缺文件、名称冲突或阶段③布局变化会中止导出。更新时将已审查的工程和 DSL 一起提交。[AscendC 工程与验证](../custom_op/README.md)记录 CANN 编译和结果检查方法。

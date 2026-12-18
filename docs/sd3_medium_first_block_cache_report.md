# SD3 Medium 免训练推理加速实验报告

北京大学《生成模型基础》课程大作业。本报告覆盖两条提示词的兼容性探针、12 条 Smoke 筛选和 120 条 MJHQ 验证。500 条留出测试尚未开始。

## 1. 研究问题与结论

此前 SD3 Medium FP8 跨进程实验约有 1.083× 加速。本轮冻结 SD3 Medium 权重，全程使用 FP16，检验减少 Transformer 内部重复计算能否在相近的端到端延迟下改善直减采样步数的画质。

- **20 步分块 FirstBlockCache，阈值 0.06**，是唯一通过本轮预设配对判据的配置。平均 0.783 秒，相对 1.388 秒历史基线为 1.773×。相比同批 14 步直减，平均耗时少 14.9 ms，HPSv2.1 高 0.00461，CLIPScore 高 0.300。HPS 优势的置信区间下界接近零，仍需留出测试确认。
- **阈值 0.08** 达到 0.701 秒、1.980×。相对 28 步的 HPSv2.1 下降 4.85%，相比 12 步直减的 HPS 优势未通过配对判据。
- **阈值 0.04** 的 HPS 降幅为 2.12%，但平均耗时为 0.874 秒。0.60–0.70 秒且 HPS 降幅不超过 2.5% 的主力目标，以及 0.50–0.58 秒的极速画质目标均未达到。

## 2. 方法

### 分块编译与缓存更新

SD3 Medium 的 Transformer 有 24 个 joint block。将张量计算拆成首块图和后续块图。首块图包含嵌入和第一个 joint block，后续块图包含其余 23 个 block。两个图均以 `torch.compile(mode="default", fullgraph=True, dynamic=False)` 编译。Python 外层负责缓存判定和状态更新。

令 $x_t$ 为首块输入的图像隐藏状态，$h_t$ 为首块输出，$r_t = h_t-x_t$ 为首块残差。令 $j$ 为最近一次完整运行后续块的步骤。用归一化 L1 差值估计两次首块计算的变化。

$$
e_t = \frac{\operatorname{mean}(|r_t-r_j|)}{\max(\operatorname{mean}(|r_j|),10^{-8})}
$$

已有缓存且 $e_t \leq \tau$ 时，直接用 $h_t + (z_j-h_j)$ 近似当前的后续块输出，其中 $z_j$ 是步骤 $j$ 的真实后续块输出。缓存未命中时执行完整后续块，并保存新的首块残差和后续块残差。每个步骤仍执行输出归一化、投影及调度器更新。

缓存命中时实际跳过 23 个 block。首步和 CFG 批形状变化后的首步执行完整计算。每张图从空缓存开始。Eager 对照采用 Diffusers 的 FirstBlockCache 判据和 SD3 尾块适配。分块实现没有修改核心 Pipeline、Scheduler 或模型权重。 [分块实现](../examples/research_projects/sd3_accel/fbc_rescue.py) · [Eager 适配](../examples/research_projects/sd3_accel/sd3_fbc.py)

### CFG 与调度对照

直接减步组采用同一个 `FlowMatchEulerDiscreteScheduler`，同时保留已筛出的 shift 值。组合组实验用 `SD3CFGCutoffCallback` 在指定步骤后关闭 CFG，Transformer 实际批大小从 2 降到 1。此前 CFG 引导方向复用的近似为 $v_c+6\lambda (v_c^{\text{cache}}-v_u^{\text{cache}})$，只执行当前条件分支。单独 CFG 筛选中，18 步后段复用为 0.854 秒、HPS 下降 1.07%，18 步 50% 截断为 0.793 秒、HPS 下降 3.57%。本轮 120 条验证入选的三个 FBC 配置均保留完整 CFG。 [CFG Smoke 榜单](../examples/research_projects/sd3_accel/outputs/accel_search_20261204_any/SMOKE_LEADERBOARD.md)

## 3. 实验协议

| 项目 | 配置 |
|---|---|
| 模型 | `stabilityai/stable-diffusion-3-medium-diffusers`，revision `ea42f8cef0f178587cf766dc8129abd379c90671` |
| 硬件与环境 | 单张 H100 80GB HBM3，物理 GPU 4。PyTorch `2.9.1+cu126`，Diffusers `0.42.0.dev0` |
| 生成设置 | FP16，1024×1024，单图 batch size 1，完整 CFG 为 7.0，固定 seed 42 |
| 数据 | 12 条 MJHQ Smoke 与 120 条独立 MJHQ Validation。验证每个配置每条提示词生成一次 |
| 测速 | 每个配置预热 3 次，含 CFG 切换者覆盖 BS=2 与 BS=1。随机打乱同一提示词内的方法顺序，以 CUDA 同步界定端到端时间 |
| 计时范围 | 从文本编码到返回生成图片，包含去噪和 VAE 解码。模型载入、编译、预热、文件保存和评分在计时区间外 |
| 质量 | CLIPScore、HPSv2.1、相同 120 张 MJHQ 参考图的 Subset FID，以及相对同提示词、同种子 28 步图像的 LPIPS |

Speedup 固定以历史 28 步 FP16 Compiled 的 1388.119 ms 为分母。画质变化使用 GPU 4 同批 28 步参考。独占检测在生成前后核对 GPU 进程。完成的 1,320 次验证计时均无新增编译，全部纳入统计，最慢为 1415.79 ms。验证进程占用 GPU 的墙钟时间为 28 分 17 秒，包含加载、预热、生成和评分。 [运行环境](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/environment.json) · [完整性核验](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/integrity.json)

## 4. 两条探针与 12 条筛选

整模型编译叠加官方缓存钩子的早期探针触及 Dynamo 重编译上限。Eager 适配和分块编译均在 GPU 4 重新完成两条配对探针。以同阈值 0.06、20 步为例，两种实现的平均缓存命中均为 7 次，平均延迟分别为 940.91 ms 和 780.12 ms。静态版本加入 CFG 截断时，20 个步骤中有 12 次执行无条件分支，平均耗时 657.08 ms。分块探针的有效计时均无新增编译。 [探针数据及计算量](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/RESCUE_PROBE.md)

Smoke 对 28 步和 20 步分别扫描阈值 0.04、0.06、0.08、0.10，另测试了 20 步 FBC 和两档 CFG 截断的组合。静态 FBC 共测 22 个配置，Eager 共测 18 个配置，均使用相同 12 条提示词。静态版最快组合为 595.42 ms，HPS 下降 9.43%。Eager 最快组合为 734.98 ms，HPS 下降 10.14%。两种后端的这些快速组合均未进入验证。

验证从静态版中选中 20 步、shift 4 的三个阈值。0.04 通过画质保持筛选，0.06 和 0.08 通过近似耗时探索筛选。两类筛选均要求确有缓存命中且同采样步数至少节省 3% 平均延迟。探索候选还须在 Smoke 上相对最近直减对照取得至少 0.004 的 HPS 增益，并满足 CLIPScore 下限。 [静态 Smoke](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/smoke/smoke_summary.csv) · [Eager Smoke](../examples/research_projects/sd3_accel/outputs/fbc_rescue_20261204/smoke/smoke_summary.csv) · [验证入选配置与筛选规则](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation_plan/selection.json)

## 5. 120 条验证结果

延迟单位为毫秒。FBC 均为分块编译、20 步、shift 4、完整 CFG。

| 方法 | 步数 | Shift | Mean ↓ | Median ↓ | P95 ↓ | Speedup ↑ | HPSv2.1 ↑ | HPS 变化 | CLIPScore ↑ | Subset FID ↓ | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 直减 | 8 | 5 | 548.63 | 546.64 | 560.16 | 2.530× | 0.26329 | −9.14% | 27.751 | 179.83 | 0.5531 |
| 直减 | 10 | 4 | 632.41 | 631.10 | 642.97 | 2.195× | 0.26990 | −6.86% | 27.940 | 178.81 | 0.5239 |
| FBC 0.08 | 20 | 4 | 701.10 | 705.31 | 748.75 | 1.980× | 0.27572 | −4.85% | 27.673 | 177.65 | 0.4017 |
| 直减 | 12 | 3 | 715.07 | 713.65 | 725.13 | 1.941× | 0.27371 | −5.54% | 27.775 | 175.96 | 0.5261 |
| **FBC 0.06** | **20** | **4** | **783.11** | **782.82** | **835.04** | **1.773×** | **0.28132** | **−2.92%** | **28.197** | **177.30** | **0.2839** |
| 直减 | 14 | 3 | 798.04 | 795.74 | 810.87 | 1.739× | 0.27671 | −4.51% | 27.897 | 178.14 | 0.4845 |
| FBC 0.04 | 20 | 4 | 873.97 | 866.38 | 914.00 | 1.588× | 0.28363 | −2.12% | 28.003 | 178.35 | 0.2304 |
| 直减 | 16 | 3 | 880.81 | 878.60 | 896.17 | 1.576× | 0.28269 | −2.45% | 27.894 | 175.36 | 0.4379 |
| 直减 | 18 | 3 | 965.29 | 964.74 | 978.23 | 1.438× | 0.28464 | −1.77% | 28.006 | 177.83 | 0.3947 |
| 直减 | 20 | 4 | 1049.37 | 1047.75 | 1060.68 | 1.323× | 0.28743 | −0.81% | 28.212 | 177.31 | 0.1944 |
| Compiled 基线 | 28 | 3 | 1396.19 | 1394.59 | 1409.93 | 0.994× | 0.28978 | 参照 | 28.248 | 175.14 | 0.0000 |

0.06 平均每图命中 7.11 次，相比 20 步直减将实际 block 执行从 480 次降至 316.51 次，减少约 34.1%。Transformer 入口仍调用 20 次。单次生成的峰值分配显存由 19,236.63 MiB 变为 19,284.63 MiB。0.08 平均命中 9.19 次，把 block 执行进一步降至 268.59 次。 [完整指标 CSV](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/validation_summary.csv) · [逐条计时日志](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/validation120/calls.jsonl)

### 相近延迟的配对比较

按提示词重采样 3,000 次。以平均延迟相差不超过 55 ms、HPS 增益的 95% 区间下界大于零、CLIPScore 差值的区间下界大于 −0.3 为本轮胜出判据。

| FBC 阈值 | 直减对照 | 平均延迟差 | HPS 差及配对 95% 区间 | CLIPScore 差 | 胜出判据 |
|---|---|---:|---|---:|---|
| 0.08 | 12 步 | −14.0 ms | +0.00200 `[−0.00199, +0.00659]` | −0.102 | 未通过 |
| **0.06** | **14 步** | **−14.9 ms** | **+0.00461 `[+0.000009, +0.00933]`** | **+0.300** | **通过** |
| 0.04 | 16 步 | −6.8 ms | +0.00094 `[−0.00261, +0.00446]` | +0.110 | 未通过 |

0.06 的平均延迟有优势，P95 比 14 步直减高约 24 ms。它的 Subset FID 低 0.84，实验没有估计 FID 差值的不确定性。LPIPS 衡量与参考图的感知距离。 [配对统计 JSON](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/matched_controls.json)

### 同提示词图像

按验证清单顺序取第一条提示词 `a few blueberries`，seed 42。完整生成图保存在验证目录。

| 28 步参考 | 14 步直减 | FBC 0.06 | 12 步直减 | FBC 0.08 |
|---|---|---|---|---|
| [原图](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/validation120/images/compiled_s28_shift3/ca8ce07d73abeded57ba3a1c62178d8f3d7d1f53.png) | [原图](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/validation120/images/stock_s14_shift3/ca8ce07d73abeded57ba3a1c62178d8f3d7d1f53.png) | [原图](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/validation120/images/static_fbc_s20_t0.06/ca8ce07d73abeded57ba3a1c62178d8f3d7d1f53.png) | [原图](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/validation120/images/stock_s12_shift3/ca8ce07d73abeded57ba3a1c62178d8f3d7d1f53.png) | [原图](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/validation120/images/static_fbc_s20_t0.08/ca8ce07d73abeded57ba3a1c62178d8f3d7d1f53.png) |

## 6. 复现与留出测试

在 Diffusers 仓库根目录执行。`run.sh` 复用项目虚拟环境和本地模型缓存。下例使用 GPU 4，运行前可将索引改成一张空闲 H100。每次复现请指定新的输出目录。 [环境与运行说明](../examples/research_projects/sd3_accel/README.md)

```bash
cd examples/research_projects/sd3_accel
export SD3_ACCEL_ANY_GPU=1
export SD3_ACCEL_GPU="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)"

bash run.sh fbc --phase probe --backend static_fbc \
  --output outputs/report_static_probe_replay --budget 300
bash run.sh fbc --phase smoke --backend static_fbc \
  --output outputs/report_static_smoke_replay --budget 720
bash run.sh fbc --phase validation --backend static_fbc \
  --source outputs/fbc_rescue_gpu4_static/validation_plan \
  --output outputs/report_static_validation_replay --budget 2700
```

留出测试建议冻结 **0.06 主方案和 0.08 速度探索方案**，分别保留 14 步和 12 步直减，以及 28 步 Compiled 作为对照。120 条验证只使用 seed 42 和一张 H100。特别需要在留出评估中复核 0.06 的小幅 HPS 优势及较高的 P95。 [建议冻结配置](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/validation/proposed_heldout_configs.json)
